"""Render a captured Minecraft world from a free camera.

The world an episode ran in is a voxel grid of block ids (see :mod:`minecraft_datagen.world`),
so this is a DDA ray-march: one ray per pixel, stepped voxel by voxel until it hits something
solid, then textured from the block's face texture and shaded by which face was hit.

Ray-marching rather than rasterising because the geometry is already voxels -- there is no
mesh to build, occlusion is exact, and the march hands back a depth buffer for free, which is
what lets trajectory lines and camera frusta be composited with correct occlusion.

Runs on the GPU through torch, which the package already depends on.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple, Optional, Tuple

import numpy as np
import torch

from .atlas import (
    FACES,
    SHAPE_CROSS,
    SHAPE_CUBE,
    SHAPE_FLAT,
    TILE,
    block_atlas,
    tint_table,
)

log = logging.getLogger(__name__)

# The free camera's field of view: a framing choice, unrelated to what the agent saw.
DEFAULT_FOVY_DEG = 70.0

# The agent camera's vertical field of view (options.txt `fov:1.5` -> 1.5 * 40 + 70). Read it
# at runtime with `render.camera.fov_vertical_deg()` when exactness matters; this constant is
# for drawing where no options.txt is in reach.
AGENT_FOVY_DEG = 130.0

# How much darker each face is drawn, straight from Minecraft's own ambient face shading
# (BlockModelRenderer): up full, down half, north/south 0.8, east/west 0.6.
FACE_SHADE = {"west": 0.60, "east": 0.60, "down": 0.50, "up": 1.00, "north": 0.80, "south": 0.80}

# Daylight sky over swampland, sampled from recorded frames.
SKY_RGB = (0.47, 0.65, 1.00)

_FRAMING_MARGIN = 1.15

# Near plane for overlays, in blocks, so a trail running through the eye (camera placed on a
# recorded frame) is not drawn as a bar across the image. Clears an agent standing on its own
# trail and is far inside any orbit distance.
OVERLAY_NEAR = 2.0

# Check for finished rays only every N steps: each check drains the CUDA queue, which costs
# more than a few extra all-masked steps.
_EXIT_CHECK_EVERY = 8


class OrbitPose(NamedTuple):
    """A free camera in orbit terms.

    ``azimuth`` and ``elevation`` are degrees; elevation is negative when looking down, so
    the default view of a world is a negative elevation. ``distance`` is how far the eye
    sits back from ``lookat`` along that direction.

    Note:
        The field types are ``Tuple``/``float`` from :mod:`typing`, not builtin generics:
        ``NamedTuple`` evaluates its annotations at class creation and this package targets
        Python 3.9.
    """

    lookat: Tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    fovy: float = DEFAULT_FOVY_DEG


# Colours cycled through as cameras are pinned, in order: greedy farthest-point picks on the
# minimum CIEDE2000 across normal and colour-blind vision, away from the scene's colours, so
# every prefix is a well-separated set of its own size.
CAMERA_COLORS = (
    (0.00, 0.93, 1.00, 1.0),  #  0 cyan
    (0.75, 0.33, 0.00, 1.0),  #  1 dark orange
    (1.00, 1.00, 0.00, 1.0),  #  2 yellow
    (0.25, 0.40, 1.00, 1.0),  #  3 blue
    (0.06, 0.62, 0.53, 1.0),  #  4 dark teal
    (0.52, 0.94, 0.76, 1.0),  #  5 light teal
    (1.00, 0.55, 0.25, 1.0),  #  6 orange
    (0.21, 0.65, 0.86, 1.0),  #  7 cyan
    (1.00, 0.25, 0.47, 1.0),  #  8 red
    (0.75, 0.30, 0.61, 1.0),  #  9 dark magenta
    (0.19, 0.75, 0.73, 1.0),  # 10 dark teal
    (0.94, 0.52, 0.66, 1.0),  # 11 light red
    (0.00, 1.00, 0.57, 1.0),  # 12 teal
    (0.75, 0.30, 0.33, 1.0),  # 13 dark red
    (0.40, 1.00, 0.94, 1.0),  # 14 teal
    (0.86, 0.43, 0.00, 1.0),  # 15 orange
    (0.41, 0.48, 0.75, 1.0),  # 16 light blue
    (0.00, 0.80, 1.00, 1.0),  # 17 cyan
    (0.09, 0.86, 0.76, 1.0),  # 18 teal
    (0.10, 0.55, 1.00, 1.0),  # 19 blue
)
CURRENT_CAMERA_COLOR = (1.0, 1.0, 1.0, 1.0)

# One colour per trajectory leg. White reads against swampland's greens and browns, so the
# forward leg, the one always present, takes it.
LEG_COLORS = {
    "fwd": (1.00, 1.00, 1.00, 1.0),
    "turn": (0.00, 0.85, 1.00, 1.0),
    # #ecb300. These round-trip exactly through `color_hex`, so the swatch in the browser
    # and the line in the render are the same value and not two roundings of it.
    "bwd": (0.925, 0.702, 0.00, 1.0),
    # The two halves of a walk split at a frame (mc-render-views). The context is white like
    # the forward leg -- the near-black it has on the top-down map would sink into the
    # terrain here -- and the continuation is #e03131, matching the map exactly.
    "context": (1.00, 1.00, 1.00, 1.0),
    "continuation": (0.878, 0.192, 0.192, 1.0),
}

# Sideways offset per leg in blocks, perpendicular to travel, so the return leg (which retraces
# the forward one) is drawn as a parallel track instead of on top of it. Figure-only; mirrored
# by `visualization.topdown_svg._LEG_OFFSET`.
LEG_OFFSET = {"bwd": 0.6}


# Dash pattern per leg as ``(on, off)`` in world blocks. Empty because `LEG_OFFSET` already
# separates the legs; the top-down figure keeps its own (`topdown_svg._LEG_DASH`).
LEG_DASH = {}


def leg_color(leg: str):
    """Return the colour for one trajectory leg; white for anything unrecognised."""
    return LEG_COLORS.get(leg, CURRENT_CAMERA_COLOR)


def leg_dash(leg: str):
    """Return the ``(on, off)`` dash pattern for one leg in blocks, or None if drawn solid."""
    return LEG_DASH.get(leg)


def leg_offset(leg: str) -> float:
    """Return how far one leg is drawn to the right of its own path, in blocks."""
    return LEG_OFFSET.get(leg, 0.0)


def camera_color(index: int):
    """Return the colour for the ``index``-th pinned camera, cycling when they run out."""
    return CAMERA_COLORS[index % len(CAMERA_COLORS)]


def color_hex(rgba) -> str:
    """Return ``#rrggbb`` for an rgba tuple, so a chip or an SVG border can match a camera."""
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in rgba[:3])


def fit_distance(extent: float, fovy_deg: float = DEFAULT_FOVY_DEG, margin=_FRAMING_MARGIN):
    """Return the camera distance that frames a box of the given extent."""
    return margin * (0.5 * extent) / math.tan(math.radians(fovy_deg) / 2.0)


def default_pose(lo, hi, fovy_deg: float = DEFAULT_FOVY_DEG) -> OrbitPose:
    """Return an elevated three-quarter view framing the whole box.

    Framed on the horizontal extent, not the 3-D diagonal, since a world box is wide and
    shallow.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    span = hi - lo
    center = (lo + hi) / 2.0
    extent = float(np.hypot(span[0], span[2]))
    return OrbitPose(
        lookat=tuple(float(c) for c in center),
        distance=fit_distance(extent, fovy_deg),
        azimuth=45.0,
        elevation=-35.0,
        fovy=fovy_deg,
    )


def random_pose(lo, hi, rng, elevation_range=(-70.0, -20.0), distance_jitter=0.25) -> OrbitPose:
    """Return a random elevated viewpoint, always looking down at the box."""
    base = default_pose(lo, hi)
    return base._replace(
        azimuth=float(rng.uniform(0.0, 360.0)),
        elevation=float(rng.uniform(*elevation_range)),
        distance=float(base.distance * rng.uniform(1.0 - distance_jitter, 1.0 + distance_jitter)),
    )


def pose_from_agent(pose_raw, distance: float = 0.0, fovy: float = AGENT_FOVY_DEG) -> OrbitPose:
    """Return the free-camera pose matching one recorded agent pose.

    Minecraft yaw is 0 facing ``+z`` and decreases turning left, while orbit azimuth is the
    usual counter-clockwise angle in the xz plane; the two differ by a quarter turn. Pitch is
    positive looking down and elevation is negative looking down, so it simply negates.

    Args:
        pose_raw: One ``(x, y_feet, z, yaw_deg, pitch_deg)`` row.
        distance: How far to pull the eye back. Zero puts the camera exactly on the agent's
            eye, which is what comparing an orbit render against a recorded frame needs.
        fovy: Vertical field of view. Defaults to the agent's, so the pose reproduces a
            recorded frame.

    Returns:
        An :class:`OrbitPose` whose eye is the agent's optical centre, 0.05 blocks forward of
        the eye position (``orientCamera``), where stored frames and depth are drawn from.
    """
    from .camera import EYE_HEIGHT, FORWARD_OFFSET

    x, y, z, yaw, pitch = (float(v) for v in pose_raw[:5])
    azimuth = yaw + 90.0
    elevation = -pitch
    eye = np.array([x, y + EYE_HEIGHT, z], dtype=np.float64)
    eye = eye + FORWARD_OFFSET * _forward(azimuth, elevation)
    forward = _forward(azimuth, elevation)
    return OrbitPose(
        lookat=tuple(float(c) for c in (eye + max(distance, 1e-3) * forward)),
        distance=max(distance, 1e-3),
        azimuth=azimuth,
        elevation=elevation,
        fovy=fovy,
    )


def _forward(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit view direction for an orbit azimuth and elevation."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array(
        [math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)], dtype=np.float64
    )


def camera_basis(pose: OrbitPose):
    """Return ``(eye, forward, right, up)`` for an orbit pose, in world coordinates."""
    forward = _forward(pose.azimuth, pose.elevation)
    eye = np.asarray(pose.lookat, dtype=np.float64) - pose.distance * forward
    # World up is +y. At elevation -90 the cross product degenerates, which is why callers
    # clamp elevation short of straight down.
    right = np.cross(forward, [0.0, 1.0, 0.0])
    norm = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if norm < 1e-8 else right / norm
    return eye, forward, right, np.cross(right, forward)


class VoxelWorld:
    """A block volume uploaded to the GPU, with the texture atlas it draws from.

    Attributes:
        lo: World coordinate of voxel ``[0, 0, 0]``.
        dims: ``(nx, ny, nz)``.
        device: Where the tensors live.
    """

    def __init__(self, ids, meta=None, lo=(0, 0, 0), device=None):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        self.dims = tuple(int(n) for n in ids.shape)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.ids = torch.as_tensor(ids, device=self.device)
        meta = np.zeros(ids.shape, np.int64) if meta is None else np.asarray(meta, np.int64)
        self.meta = torch.as_tensor(np.ascontiguousarray(meta & 0x0F), device=self.device)

        blocks = block_atlas()
        self.atlas = torch.as_tensor(
            blocks.tiles[..., :3].astype(np.float32) / 255.0, device=self.device
        )
        self.alpha = torch.as_tensor(
            blocks.tiles[..., 3].astype(np.float32) / 255.0, device=self.device
        )
        faces = blocks.faces
        self.faces = torch.as_tensor(faces.astype(np.int64), device=self.device)
        self.tinted = torch.as_tensor(blocks.tinted.astype(np.int64), device=self.device)
        self.shapes = torch.as_tensor(blocks.shapes.astype(np.int64), device=self.device)
        self.flat_y = torch.as_tensor(blocks.flat_y.astype(np.float32), device=self.device)
        self.tints = torch.as_tensor(tint_table(), device=self.device)
        self.shade = torch.as_tensor(
            np.array([FACE_SHADE[f] for f in FACES], np.float32), device=self.device
        )

        # A block is opaque if any of its faces resolved to a tile whose texture is not
        # fully transparent. Blocks that resolved to nothing (chests, signs) are treated as
        # air rather than drawn as a coloured cube, which would be more wrong than a hole.
        self.opaque = (self.faces[:, :, 0] >= 0).to(torch.bool)

        # Whether this world contains any non-cube block at all, decided once here rather
        # than per step: a world of nothing but terrain skips the sub-voxel geometry outright.
        present = np.unique(ids[ids > 0]) if (ids > 0).any() else np.zeros(0, np.int64)
        self.has_special = bool(
            (blocks.shapes[np.clip(present, 0, 255)] != 0).any() if present.size else False
        )

    @property
    def hi(self):
        """World coordinate of the last voxel."""
        return self.lo + np.asarray(self.dims) - 1

    def solid(self, block, meta):
        """Whether each ``(block, meta)`` pair should stop a ray."""
        return (block > 0) & self.opaque[block.clamp(0, 255), meta.clamp(0, 15)]


def _ray_box(origin, direction, dims):
    """Slab test: ``(t_enter, t_exit, hit)`` for the volume in local coordinates."""
    lo = torch.zeros(3, device=direction.device, dtype=direction.dtype)
    hi = torch.as_tensor(dims, device=direction.device, dtype=direction.dtype)
    safe = torch.where(direction.abs() < 1e-9, torch.full_like(direction, 1e-9), direction)
    t0 = (lo - origin) / safe
    t1 = (hi - origin) / safe
    t_near = torch.minimum(t0, t1).max(dim=-1).values.clamp(min=0.0)
    t_far = torch.maximum(t0, t1).min(dim=-1).values
    return t_near, t_far, t_far > t_near


def _face_uv(local, axis, direction):
    """Texture coordinates on the face a ray entered through."""
    u = torch.where(axis == 0, local[:, 2], local[:, 0])
    v = torch.where(axis == 1, local[:, 2], 1.0 - local[:, 1])
    # Mirror the two faces whose outward normal points the other way, so a texture is not
    # laterally flipped when the camera swings past it.
    flip = ((axis == 0) & (direction[:, 0] < 0)) | ((axis == 2) & (direction[:, 2] > 0))
    u = torch.where(flip, 1.0 - u, u)
    return u.clamp(0.0, 1.0 - 1e-6), v.clamp(0.0, 1.0 - 1e-6)


def ray_directions(pose: OrbitPose, height: int, width: int, device):
    """Unit view directions for every pixel of one camera, flattened to ``(H*W, 3)``."""
    _, forward, right, up = camera_basis(pose)
    rows = torch.arange(height, device=device, dtype=torch.float32)
    cols = torch.arange(width, device=device, dtype=torch.float32)
    tan = math.tan(math.radians(pose.fovy) / 2.0)
    ndc_y = 1.0 - 2.0 * (rows + 0.5) / height
    ndc_x = 2.0 * (cols + 0.5) / width - 1.0
    fwd_t = torch.as_tensor(forward, device=device, dtype=torch.float32)
    right_t = torch.as_tensor(right, device=device, dtype=torch.float32)
    up_t = torch.as_tensor(up, device=device, dtype=torch.float32)

    d = (
        fwd_t
        + (ndc_x * tan * (width / height))[None, :, None] * right_t
        + (ndc_y * tan)[:, None, None] * up_t
    )
    return (d / d.norm(dim=-1, keepdim=True)).reshape(-1, 3)


def march(world: VoxelWorld, origin, d, vegetation: bool = True, max_steps: Optional[int] = None):
    """DDA-march a flat bag of rays through the volume.

    Rays carry a per-ray origin rather than one shared eye, so a batch spanning many camera
    poses marches in a single pass; the march is bound by kernel launches, not arithmetic,
    so many cameras' worth of rays cost about what one camera's do.

    Args:
        world: The block volume to march.
        origin: ``(N, 3)`` ray origins, in the volume's local frame (world minus ``world.lo``).
        d: ``(N, 3)`` unit ray directions.
        vegetation: Intersect the real cross and flat quads of non-cube blocks.
        max_steps: Step cap; defaults to the volume's longest diagonal.

    Returns:
        ``(hit_t, hit_id, hit_meta, hit_face, hit_shape)``, each ``(N,)``. ``hit_t`` is the
        range from the ray origin in blocks and is ``inf`` where the ray escaped.
    """
    device = world.device
    n = d.shape[0]
    t_near, t_far, inside = _ray_box(origin, d, world.dims)

    # Start each ray at the volume boundary; marching from the eye would spend most steps in
    # empty space when the camera is pulled back to frame the whole world.
    t = t_near + 1e-4
    p = origin + t[:, None] * d
    dims_t = torch.as_tensor(world.dims, device=device, dtype=torch.long)
    voxel = torch.floor(p).to(torch.long).clamp(torch.zeros_like(dims_t), dims_t - 1)

    step = torch.sign(d).to(torch.long)
    parallel = d.abs() < 1e-9
    safe = torch.where(parallel, torch.full_like(d, 1e-9), d)
    nxt = voxel.to(d.dtype) + (step > 0).to(d.dtype)
    # A ray exactly parallel to an axis never crosses a plane on it. Both bounds must be
    # +inf: leaving t_max at (nxt - origin) / 1e-9 makes it hugely negative whenever the
    # ray starts past that plane, and argmin would then step that axis forever.
    inf = torch.full_like(d, float("inf"))
    t_delta = torch.where(parallel, inf, (1.0 / safe).abs())
    t_max = torch.where(parallel, inf, (nxt - origin) / safe)

    hit_id = torch.zeros(n, dtype=torch.long, device=device)
    hit_meta = torch.zeros(n, dtype=torch.long, device=device)
    hit_t = torch.full((n,), float("inf"), device=device)
    hit_face = torch.zeros(n, dtype=torch.long, device=device)
    hit_shape = torch.zeros(n, dtype=torch.long, device=device)
    inf_t = torch.full((n,), float("inf"), device=device)
    # The face a ray enters the volume through, for the case where the first voxel is solid.
    axis = torch.argmin(t_max, dim=-1)
    t_entry = t.clone()
    active = inside.clone()

    if max_steps is None:
        max_steps = int(sum(world.dims)) + 3

    for step_index in range(max_steps):
        if step_index % _EXIT_CHECK_EVERY == 0 and not bool(active.any()):
            break

        # Clamp the gather index, not the marcher: a ray that has left the volume keeps a
        # stale out-of-range voxel until `active` catches up, and the gather runs for every
        # ray regardless of the mask.
        safe_voxel = torch.minimum(voxel.clamp(min=0), dims_t - 1)
        block = world.ids[safe_voxel[:, 0], safe_voxel[:, 1], safe_voxel[:, 2]]
        meta = world.meta[safe_voxel[:, 0], safe_voxel[:, 1], safe_voxel[:, 2]]
        renderable = active & world.solid(block, meta)

        # Intersect the real cross and flat quads of flowers, grass and lily pads; rays
        # through the gaps keep marching. Written one axis at a time, since each plane needs
        # only two local coordinates and (N, 3) temporaries are costly.
        shape = world.shapes[block.clamp(0, 255), meta.clamp(0, 15)]
        is_cross = shape == SHAPE_CROSS
        is_flat = shape == SHAPE_FLAT
        special = renderable & (is_cross | is_flat)

        detailed = world.has_special and vegetation
        if not detailed:
            # A world of nothing but cubes never pays for any of this.
            #
            # `special_hit` must be empty here rather than `special`: a true entry paired
            # with an infinite `t_special` would consume the ray and record no hit, punching
            # a hole through whatever stood behind it.
            special_hit = torch.zeros_like(special)
            t_special = inf_t
        else:
            ox = origin[:, 0] - voxel[:, 0].to(d.dtype)
            oy = origin[:, 1] - voxel[:, 1].to(d.dtype)
            oz = origin[:, 2] - voxel[:, 2].to(d.dtype)
            dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
            near = t_entry - 1e-4

            def in01(value):
                return (value > -1e-4) & (value < 1.0 + 1e-4)

            # Cross quad A, the diagonal x == z; its z equals its x, so only x and y matter.
            den_a = dx - dz
            t_a = torch.where(den_a.abs() > 1e-9, (oz - ox) / den_a, inf_t)
            ax = ox + t_a * dx
            ay = oy + t_a * dy
            ok_a = is_cross & (t_a >= near) & in01(ax) & in01(ay)

            # Cross quad B, the diagonal x + z == 1.
            den_b = dx + dz
            t_b = torch.where(den_b.abs() > 1e-9, (1.0 - ox - oz) / den_b, inf_t)
            bx = ox + t_b * dx
            by = oy + t_b * dy
            ok_b = is_cross & (t_b >= near) & in01(bx) & in01(by)

            # Flat quad, one horizontal plane at the model's own height.
            y_plane = world.flat_y[block.clamp(0, 255), meta.clamp(0, 15)]
            t_f = torch.where(dy.abs() > 1e-9, (y_plane - oy) / dy, inf_t)
            fx = ox + t_f * dx
            fz = oz + t_f * dz
            ok_f = is_flat & (t_f >= near) & in01(fx) & in01(fz)

            cand_a = torch.where(ok_a, t_a, inf_t)
            cand_b = torch.where(ok_b, t_b, inf_t)
            cand_f = torch.where(ok_f, t_f, inf_t)
            t_special = torch.minimum(torch.minimum(cand_a, cand_b), cand_f)

            use_b = cand_b < cand_a
            u_s = torch.where(is_flat, fx, torch.where(use_b, bx, ax)).clamp(0.0, 1.0 - 1e-6)
            v_s = torch.where(is_flat, fz, 1.0 - torch.where(use_b, by, ay)).clamp(0.0, 1.0 - 1e-6)

            # Alpha cutout for cross and flat quads.
            tile_s = world.faces[block.clamp(0, 255), meta.clamp(0, 15), 0].clamp(min=0)
            alpha = world.alpha[
                tile_s,
                (v_s * TILE).to(torch.long).clamp(0, TILE - 1),
                (u_s * TILE).to(torch.long).clamp(0, TILE - 1),
            ]
            special_hit = special & torch.isfinite(t_special) & (alpha >= 0.5)

        # Cubes stop the ray at the face it entered through. With the detailed path off,
        # every block counts as a cube.
        cube_hit = renderable if not detailed else renderable & ~is_cross & ~is_flat
        # No `if struck.any()` guard: these masked writes are cheaper than the stall that
        # deciding whether to skip them would cost.
        struck = cube_hit | special_hit
        hit_id = torch.where(struck, block, hit_id)
        hit_meta = torch.where(struck, meta, hit_meta)
        hit_shape = torch.where(struck, shape, hit_shape)
        hit_t = torch.where(struck, torch.where(special_hit, t_special, t_entry), hit_t)
        sign_neg = torch.gather(d, 1, axis[:, None]).squeeze(1) < 0
        face = 2 * axis + sign_neg.to(torch.long)
        # A cross or flat quad has no cube face; index 3 ("up") gives it full brightness,
        # which is how Minecraft draws them -- they take no directional shading.
        hit_face = torch.where(
            struck, torch.where(special_hit, torch.full_like(face, 3), face), hit_face
        )
        active = active & ~struck

        axis = torch.argmin(t_max, dim=-1)
        t_entry = torch.gather(t_max, 1, axis[:, None]).squeeze(1)
        voxel = voxel.scatter_add(1, axis[:, None], torch.gather(step, 1, axis[:, None]))
        t_max = t_max.scatter_add(1, axis[:, None], torch.gather(t_delta, 1, axis[:, None]))
        active = (
            active & (t_entry <= t_far) & (voxel >= 0).all(dim=-1) & (voxel < dims_t).all(dim=-1)
        )

    return hit_t, hit_id, hit_meta, hit_face, hit_shape


def render(
    world: VoxelWorld,
    pose: OrbitPose,
    height: int,
    width: int,
    overlays=None,
    sky=SKY_RGB,
    max_steps: Optional[int] = None,
    vegetation: bool = True,
):
    """Ray-march the world from a free camera.

    Args:
        world: The block volume to draw.
        pose: Where to look from.
        height: Image height in pixels.
        width: Image width in pixels.
        overlays: Optional list of :class:`Overlay` to composite with depth testing.
        sky: Either an ``(r, g, b)`` background colour for rays that hit nothing, or a
            :class:`minecraft_datagen.render.sky.Sky` -- the game's own sky, which also
            paints sun, moon and clouds and fades hit surfaces into the haze with distance.
        max_steps: DDA step cap; defaults to the volume's longest diagonal, which is the
            most steps any ray can take.
        vegetation: Draw flowers, grass and lily pads with their real cross and flat
            geometry. Roughly doubles the render time.

    Returns:
        ``(rgb, depth)`` where ``rgb`` is ``(H, W, 3)`` uint8 and ``depth`` is ``(H, W)``
        float32 distance from the eye in blocks, ``inf`` where the ray escaped.
    """
    device = world.device
    eye, _, _, _ = camera_basis(pose)
    d = ray_directions(pose, height, width, device)
    n = d.shape[0]
    origin = torch.as_tensor(eye - world.lo, device=device, dtype=torch.float32).expand(n, 3)
    hit_t, hit_id, hit_meta, hit_face, hit_shape = march(world, origin, d, vegetation, max_steps)

    from .sky import Sky, apply_fog, background

    if isinstance(sky, Sky):
        rgb, fog_target = background(sky, d, eye, device)
        rgb = rgb.clone()
    else:
        rgb = torch.as_tensor(sky, device=device, dtype=torch.float32).expand(n, 3).clone()
        fog_target = None

    struck = torch.isfinite(hit_t)
    if bool(struck.any()):
        idx = struck.nonzero(as_tuple=True)[0]
        p = origin[idx] + hit_t[idx, None] * d[idx]
        local = (p - torch.floor(p)).clamp(0.0, 1.0)
        u, v = _face_uv(local, hit_face[idx] // 2, d[idx])
        # Cross and flat quads are textured in their own frame, not the cube face's.
        shape = hit_shape[idx]
        u = torch.where(shape == SHAPE_CUBE, u, local[:, 0])
        v = torch.where(
            shape == SHAPE_CUBE, v, torch.where(shape == SHAPE_FLAT, local[:, 2], 1.0 - local[:, 1])
        )
        block_idx = hit_id[idx].clamp(0, 255)
        tile = world.faces[block_idx, hit_meta[idx], hit_face[idx]]
        # A block can resolve some faces and not others; fall back to the face that made it
        # count as opaque in the first place rather than drawing atlas tile 0.
        tile = torch.where(tile < 0, world.faces[block_idx, hit_meta[idx], 0], tile)
        tx = (u * TILE).to(torch.long).clamp(0, TILE - 1)
        ty = (v * TILE).to(torch.long).clamp(0, TILE - 1)
        texel = world.atlas[tile.clamp(min=0), ty, tx]
        tint = world.tints[world.tinted[block_idx, hit_meta[idx]]]
        shade = world.shade[hit_face[idx]][:, None]
        rgb[idx] = (texel * tint * shade).clamp(0.0, 1.0)

    if fog_target is not None:
        # After texturing and before the overlays: fog belongs to the world, and a trajectory
        # line drawn over it is an annotation on top of the picture, not part of the scene.
        rgb = apply_fog(rgb, hit_t, fog_target, sky)

    depth = hit_t.reshape(height, width)
    image = rgb.reshape(height, width, 3)
    if overlays:
        image, depth = _composite(image, depth, overlays, pose, height, width, device)

    return (image.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(), depth.cpu().numpy()


class Overlay(NamedTuple):
    """World-space line segments drawn over a render, depth-tested against the terrain.

    Trajectory legs and pinned camera frusta are both line segments. The colour is written
    with no lighting term, so an overlay renders at exactly the colour given and matches the
    SVG border of its exported view.
    """

    segments: np.ndarray
    color: Tuple[float, float, float, float]
    width: float = 2.0


def offset_polyline(points, amount: float):
    """Push a path sideways, perpendicular to its own direction of travel.

    The offset lies in the horizontal plane and leaves height alone, so the shifted track
    still follows the terrain -- and, being defined by the path rather than by the viewer, it
    does not swim as the camera orbits the way a screen-space offset would.

    Args:
        points: ``(T, 3)`` polyline vertices.
        amount: Blocks to shift, positive to the right of travel.

    Returns:
        ``(T, 3)`` shifted vertices.
    """
    p = np.asarray(points, dtype=np.float64)
    if amount == 0.0 or len(p) < 2:
        return p

    step = np.zeros_like(p)
    step[1:] = p[1:] - p[:-1]
    step[0] = step[1]

    # A tick where the agent stood still has no direction of its own. Carrying the previous
    # one forward keeps the offset path parallel across a stop; deriving it from a zero step
    # would pinch that stretch back onto the original line.
    planar = step[:, [0, 2]]
    moving = np.linalg.norm(planar, axis=1) > 1e-9
    source = np.where(moving, np.arange(len(p)), 0)
    np.maximum.accumulate(source, out=source)
    planar = planar[source]

    norm = np.linalg.norm(planar, axis=1, keepdims=True)
    unit = np.divide(planar, norm, out=np.zeros_like(planar), where=norm > 1e-9)
    out = p.copy()
    # Right of travel in the xz plane: rotate (ux, uz) a quarter turn to (uz, -ux).
    out[:, 0] += amount * unit[:, 1]
    out[:, 2] -= amount * unit[:, 0]
    return out


def dash_polyline(points, on: float, off: float):
    """Cut a polyline into dashes measured along the path, in world units.

    Args:
        points: ``(T, 3)`` polyline vertices.
        on: Length of a drawn dash, in blocks.
        off: Length of the gap after it, in blocks.

    Returns:
        ``(M, 2, 3)`` segments covering only the drawn parts, or an empty array.
    """
    period = float(on) + float(off)
    if period <= 0.0:
        raise ValueError("dash period must be positive, got on={} off={}".format(on, off))

    out = []
    travelled = 0.0
    for a, b in zip(points[:-1], points[1:]):
        span = b - a
        length = float(np.linalg.norm(span))
        if length < 1e-9:
            continue

        direction = span / length
        at = 0.0
        while at < length - 1e-9:
            phase = (travelled + at) % period
            # A run of exactly zero would spin here forever; the floor is far below one
            # pixel at any camera distance, so it only ever nudges past a boundary.
            if phase < on:
                run = max(min(on - phase, length - at), 1e-6)
                out.append(np.stack([a + direction * at, a + direction * (at + run)]))
            else:
                run = max(min(period - phase, length - at), 1e-6)

            at += run

        travelled += length

    return np.stack(out) if out else np.zeros((0, 2, 3))


def trajectory_overlay(
    positions, color, width: float = 2.0, eye_height: float = 0.0, dash=None, offset: float = 0.0
):
    """Build one leg of a walk as a connected polyline overlay.

    Args:
        positions: ``(T, 3)`` world positions, or ``(T, 5)`` poses (extra columns ignored).
        color: rgba to draw in.
        width: Line width in pixels.
        eye_height: Lifted above the stored position by this much, so a trail drawn at the
            agent's feet is not buried in the ground it walked on.
        dash: Optional ``(on, off)`` pattern in blocks; see :data:`LEG_DASH`. Applied here
            rather than in the compositor so it stays one flat batch of segments -- a dashed
            line is just a line with pieces missing.
        offset: Blocks to draw the leg to the right of its own path; see :data:`LEG_OFFSET`.

    Returns:
        An :class:`Overlay`, or None if there is nothing to draw.
    """
    p = np.asarray(positions, dtype=np.float64)[:, :3]
    if len(p) < 2:
        return None

    # Copied before anything is written into it: `positions` is very often the caller's own
    # pose track, and the slice above is a view onto it, so lifting by eye_height in place
    # would raise the stored trajectory a metre every time it was drawn.
    p = offset_polyline(p, offset) if offset else p.copy()
    p[:, 1] += eye_height
    # Drop repeats: the agent holds still for stop and spin frames, and a zero-length
    # segment projects to a single point that the width dilation then smears.
    keep = np.ones(len(p), bool)
    keep[1:] = np.abs(np.diff(p, axis=0)).sum(1) > 1e-6
    p = p[keep]
    if len(p) < 2:
        return None

    if dash is None:
        return Overlay(np.stack([p[:-1], p[1:]], axis=1), color, width)

    segments = dash_polyline(p, *dash)
    return Overlay(segments, color, width) if len(segments) else None


def frustum_overlay(
    pose_raw, color, size: float = 1.6, fov_deg: float = AGENT_FOVY_DEG, width: float = 2.0
):
    """Build a wireframe camera frustum overlay at one recorded agent pose.

    Args:
        pose_raw: One ``(x, y_feet, z, yaw_deg, pitch_deg)`` row.
        color: rgba to draw in.
        size: Distance from the apex to the rim, in blocks.
        fov_deg: The agent camera's field of view; see :data:`AGENT_FOVY_DEG`.
        width: Line width in pixels.

    Returns:
        An :class:`Overlay` of the four apex-to-corner edges plus the rim rectangle.
    """
    from .camera import EYE_HEIGHT
    from .camera import camera_basis as agent_basis

    pose = np.asarray(pose_raw, dtype=np.float64).reshape(1, -1)
    fwd, right, down = (v[0] for v in agent_basis(pose[:, 3], pose[:, 4]))
    apex = np.array([pose[0, 0], pose[0, 1] + EYE_HEIGHT, pose[0, 2]])

    half = math.tan(math.radians(fov_deg) / 2.0) * size
    corners = np.stack(
        [
            apex + size * fwd + sx * half * right + sy * half * down
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )
    segments = [np.stack([apex, c]) for c in corners]
    segments += [np.stack([corners[i], corners[(i + 1) % 4]]) for i in range(4)]
    return Overlay(np.stack(segments), color, width)


def _project(points, pose: OrbitPose, height: int, width: int, device):
    """Project world points to ``(screen_x, screen_y, distance, in_front)``."""
    eye, forward, right, up = camera_basis(pose)
    eye_t = torch.as_tensor(eye, device=device, dtype=torch.float32)
    v = points - eye_t
    z = v @ torch.as_tensor(forward, device=device, dtype=torch.float32)
    x = v @ torch.as_tensor(right, device=device, dtype=torch.float32)
    y = v @ torch.as_tensor(up, device=device, dtype=torch.float32)
    tan = math.tan(math.radians(pose.fovy) / 2.0)
    safe_z = z.clamp(min=1e-4)
    sx = (x / (safe_z * tan * (width / height)) + 1.0) * 0.5 * width
    sy = (1.0 - y / (safe_z * tan)) * 0.5 * height
    return sx, sy, v.norm(dim=-1), z > 1e-3


def _composite(image, depth, overlays, pose: OrbitPose, height, width, device):
    """Draw overlays into the framebuffer, hidden where the terrain is nearer.

    All overlays are batched into one segment set to avoid per-overlay GPU syncs.
    """
    segments, colors, widths = [], [], []
    for overlay in overlays:
        if overlay is None or len(overlay.segments) == 0:
            continue

        seg = np.asarray(overlay.segments, dtype=np.float32)
        segments.append(seg)
        colors.append(np.repeat(np.asarray(overlay.color[:3], np.float32)[None], len(seg), 0))
        widths.append(np.full(len(seg), float(overlay.width), np.float32))

    if not segments:
        return image, depth

    seg = torch.as_tensor(np.concatenate(segments), device=device)
    color = torch.as_tensor(np.concatenate(colors), device=device)
    width_np = np.concatenate(widths)

    a, b = seg[:, 0], seg[:, 1]
    ax, ay, _, _ = _project(a, pose, height, width, device)
    bx, by, _, _ = _project(b, pose, height, width, device)

    # Sample densely enough that the longest segment on screen has no gaps, and use that one
    # rate for every segment so this stays a single batched scatter.
    longest = float(torch.maximum((bx - ax).abs(), (by - ay).abs()).max())
    n_samples = int(min(max(longest / 0.4, 2.0), 512.0)) + 1

    s = torch.linspace(0.0, 1.0, n_samples, device=device)[None, :, None]
    pts = (a[:, None, :] * (1.0 - s) + b[:, None, :] * s).reshape(-1, 3)
    rgb = color[:, None, :].expand(-1, n_samples, -1).reshape(-1, 3)
    radius = torch.as_tensor(width_np / 2.0, device=device)[:, None]
    radius = radius.expand(-1, n_samples).reshape(-1)

    sx, sy, dist, front = _project(pts, pose, height, width, device)
    flat_image = image.reshape(-1, 3)
    flat_depth = depth.reshape(-1)
    max_radius = int(round(float(width_np.max()) / 2.0))

    for dy in range(-max_radius, max_radius + 1):
        for dx in range(-max_radius, max_radius + 1):
            px = (sx + dx).to(torch.long)
            py = (sy + dy).to(torch.long)
            inside = front & (px >= 0) & (px < width) & (py >= 0) & (py < height)
            flat = py.clamp(0, height - 1) * width + px.clamp(0, width - 1)
            # Round cap, per-segment width; and a small depth bias so a line lying on a
            # surface reads as drawn on it rather than z-fighting into it.
            ok = inside & (float(dx * dx + dy * dy) <= radius * radius + 1.0)
            ok = ok & (dist < flat_depth[flat] - 0.05) & (dist > OVERLAY_NEAR)
            # index_put_ rather than mask-indexing: a boolean mask has to know its own
            # result size, which is another stall per offset.
            flat_image.index_put_((flat,), torch.where(ok[:, None], rgb, flat_image[flat]))

    return image, depth

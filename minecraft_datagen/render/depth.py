"""Depth maps for recorded frames, ray-marched from the episode's own world save.

An offline alternative to live Malmo depth (``env.include_depth``, patched jar): from the
episode's ``world.tar`` and pose track, the orbit viewer's ray-marcher reproduces each frame's
depth at the recorded camera (:mod:`minecraft_datagen.render.camera`).

Two differences from Malmo depth, both recorded in the metadata:

- ``inf`` also covers rays that left the loaded volume, not only those that reached the sky;
  load enough ``margin`` around the walk and the two coincide.
- Entities are not in the world save, so mobs are depth-mapped as whatever is behind them.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from .camera import fov_vertical_deg, pixel_offsets
from .voxel import OrbitPose, VoxelWorld, march, pose_from_agent, ray_directions

# Aliased: `voxel.camera_basis` takes an OrbitPose and `camera.camera_basis` takes
# (yaw, pitch). Both are used below, a few lines apart.
from .voxel import camera_basis as orbit_basis

log = logging.getLogger(__name__)

# Rays marched per batch. The march is kernel-launch bound, so larger batches are faster;
# the vegetation pass allocates a dozen (N,) temporaries per step, which bounds memory.
RAYS_PER_MARCH = 1 << 20


def frame_pose(pose_raw, fov_deg: float) -> OrbitPose:
    """Return the free-camera pose that reproduces one recorded frame's camera.

    Alias of :func:`minecraft_datagen.render.voxel.pose_from_agent` at zero distance, so depth
    and the orbit viewer's agent view share one camera.

    Args:
        pose_raw: One ``(x, y_feet, z, yaw_deg, pitch_deg)`` row.
        fov_deg: Vertical field of view in degrees.

    Returns:
        An :class:`~minecraft_datagen.render.voxel.OrbitPose` at the frame's optical centre.
    """
    return pose_from_agent(pose_raw, distance=0.0, fovy=float(fov_deg))


def z_scale(height: int, width: int, fov_deg: float) -> np.ndarray:
    """Return the per-pixel factor turning ray range into perspective z, shaped ``(H, W)``.

    The marcher hands back range along a unit ray; the stored convention is z along the view
    axis. For a ray written as ``forward + x * right + y * down`` -- whose forward component
    is 1 by construction -- the two differ by exactly its length, and nothing else enters.
    """
    x, y = pixel_offsets(height, width, fov_deg)
    return 1.0 / np.sqrt(1.0 + x**2 + y**2)


def render_depth(
    world: VoxelWorld,
    poses,
    height: int,
    width: int,
    fov_deg=None,
    vegetation: bool = True,
    rays_per_march: int = RAYS_PER_MARCH,
):
    """Ray-march a depth map for every pose in a track.

    Args:
        world: The episode's world save, as a voxel volume.
        poses: ``(T, 5)`` recorded ``(x, y_feet, z, yaw, pitch)`` track -- ``episode["pose"]``
            or the shard's ``pose_raw``, which are already the render poses.
        height: Frame height in pixels; must match the recorded frames.
        width: Frame width in pixels.
        fov_deg: Vertical field of view. ``None`` reads the client's own setting.
        vegetation: Intersect the real geometry of flowers, grass and lily pads. Matches what
            the game writes into its depth buffer; costs roughly three times the march.
        rays_per_march: Rays batched into one march. See :data:`RAYS_PER_MARCH`.

    Returns:
        ``(T, H, W)`` float32 perspective z in blocks, ``inf`` where the ray found no
        geometry inside the volume.

    Raises:
        ValueError: If ``poses`` is empty or not a ``(T, 5)`` track.
    """
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] < 5 or poses.shape[0] == 0:
        raise ValueError("poses must be a non-empty (T, 5) track, got {}".format(poses.shape))

    fov = fov_vertical_deg() if fov_deg is None else float(fov_deg)
    device = world.device
    per_frame = height * width
    # At least one frame per march even if a single frame exceeds the ray budget: a batch of
    # zero would spin forever.
    batch = max(1, int(rays_per_march) // per_frame)
    scale = torch.as_tensor(z_scale(height, width, fov).reshape(-1), device=device).float()

    out = np.empty((len(poses), height, width), dtype=np.float32)
    for start in range(0, len(poses), batch):
        chunk = poses[start : start + batch]
        origins, dirs = [], []
        for row in chunk:
            pose = frame_pose(row, fov)
            eye, _, _, _ = orbit_basis(pose)
            d = ray_directions(pose, height, width, device)
            origins.append(
                torch.as_tensor(eye - world.lo, device=device, dtype=torch.float32).expand(
                    per_frame, 3
                )
            )
            dirs.append(d)

        origin = torch.cat(origins)
        d = torch.cat(dirs)
        hit_t, _, _, _, _ = march(world, origin, d, vegetation=vegetation)
        z = (hit_t * scale.repeat(len(chunk))).reshape(len(chunk), height, width)
        out[start : start + len(chunk)] = z.cpu().numpy()
        log.debug("depth: %d/%d frames", min(start + batch, len(poses)), len(poses))

    return out


def depth_meta(world: VoxelWorld, fov_deg: float, vegetation: bool) -> dict:
    """Return the metadata of a ray-marched depth track, for the shard's ``json.depth``.

    There is no far plane here the way Malmo has one -- the reach is however far the loaded
    volume extends -- so the box is recorded instead, and ``inf`` is documented as covering
    a ray that left it as well as one that reached the sky.
    """
    return {
        "source": "voxel_render",
        "fov_vertical_deg": round(float(fov_deg), 4),
        "vegetation": bool(vegetation),
        "volume_lo": [int(v) for v in world.lo],
        "volume_hi": [int(v) for v in world.hi],
        "inf_means": "no geometry along the ray inside volume_lo..volume_hi (sky, or the "
        "ray left the loaded box)",
        "entities": "absent: the world save stores blocks only, so mobs are seen through",
    }

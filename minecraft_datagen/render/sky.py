"""Minecraft's sky, reconstructed for the offline renderer.

Adds a sky gradient, fog, sun and moon, and clouds to voxel renders:

- Celestial angle, sky, fog and sunrise colours are exact ports of the game's functions.
- Sun, moon and cloud textures are read from the client jar.
- ``DayTime`` comes from the episode's ``level.dat`` (inside ``world.tar``); time does not
  pass during an episode, so one angle covers it.

The horizon gradient and sunrise glow are approximate blends fitted to recorded frames, since
the game draws them with OpenGL fog over sky geometry.
"""

from __future__ import annotations

import colorsys
import io
import logging
import math
import zipfile
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import numpy as np
import torch

log = logging.getLogger(__name__)

ENVIRONMENT_DIR = "assets/minecraft/textures/environment/"

# Swampland. `Biome.getSkyColorByTemp` is a function of temperature alone, and every episode
# in this repo is collected in biome 6.
SWAMPLAND_TEMPERATURE = 0.8

# WorldProvider.getCloudHeight, and the cloud texture's scale in blocks per texel.
CLOUD_HEIGHT = 128.0
CLOUD_TEXEL_BLOCKS = 12.0

# Horizontal reach and fade-out of the cloud layer in blocks, fitted to recorded frames. The
# game's cloud mesh is finite; an unbounded layer would cover the whole sky.
CLOUD_REACH = 220.0
CLOUD_FADE = 90.0

# GlStateManager.color(..., 0.8F) in renderCloudsFancy: the layer is not opaque.
CLOUD_ALPHA = 0.8

# RenderGlobal.renderSky: the sun quad is 60 units across at distance 100, the moon 40.
CELESTIAL_DISTANCE = 100.0
SUN_HALF_EXTENT = 30.0
MOON_HALF_EXTENT = 20.0

# Fraction of the far plane at which linear fog begins (EntityRenderer.setupFog).
FOG_START_FRACTION = 0.75

# How the gradient runs: sky colour overhead fading to fog colour at the horizon over this
# much of the vertical unit range. Chosen against recorded frames; see the module note.
HORIZON_BLEND = 0.32

# Extent and focus of the sunrise glow (height above the horizon, tightness around the sun's
# bearing), fitted to recorded frames.
GLOW_HEIGHT = 1.0
GLOW_FOCUS = 1.0


def celestial_angle(day_time) -> float:
    """Return the sky's rotation as a fraction of a full turn (``World.getCelestialAngle``).

    0 is noon with the sun overhead, 0.25 sunset, 0.5 midnight, 0.75 sunrise. The game eases
    the angle so dawn and dusk pass quickly, so it is not ``day_time / 24000``.
    """
    fraction = (int(day_time) % 24000) / 24000.0 - 0.25
    if fraction < 0.0:
        fraction += 1.0

    eased = 1.0 - (math.cos(fraction * math.pi) + 1.0) / 2.0
    return fraction + (eased - fraction) / 3.0


def sun_direction(angle: float) -> np.ndarray:
    """Return the unit vector from the world to the sun, for a celestial angle.

    ``renderSky`` rotates -90 degrees about Y and then ``angle * 360`` about X before placing
    the sun on +Y, which puts its whole path in the xy plane: it rises due east (+x), passes
    overhead at noon and sets due west, never straying north or south.
    """
    a = angle * 2.0 * math.pi
    return np.array([-math.sin(a), math.cos(a), 0.0], dtype=np.float64)


def sky_color_by_temp(temperature: float) -> Tuple[float, float, float]:
    """``Biome.getSkyColorByTemp`` -- the biome's own blue, before the time of day."""
    t = max(-1.0, min(1.0, temperature / 3.0))
    return colorsys.hsv_to_rgb(0.62222224 - t * 0.05, 0.5 + t * 0.1, 1.0)


def _day_factor(angle: float) -> float:
    """How lit the sky is, shared by the sky and fog colours in the game."""
    return max(0.0, min(1.0, math.cos(angle * 2.0 * math.pi) * 2.0 + 0.5))


def sky_color(angle: float, temperature: float = SWAMPLAND_TEMPERATURE) -> tuple:
    """``World.getSkyColor``: the biome's blue, dimmed toward black through the night."""
    factor = _day_factor(angle)
    return tuple(c * factor for c in sky_color_by_temp(temperature))


def fog_color(angle: float) -> tuple:
    """``WorldProvider.getFogColor``: the pale haze the horizon washes out to."""
    factor = _day_factor(angle)
    return (
        0.7529412 * (factor * 0.94 + 0.06),
        0.84705883 * (factor * 0.94 + 0.06),
        1.0 * (factor * 0.91 + 0.09),
    )


def sunrise_colors(angle: float):
    """``World.calcSunriseSunsetColors``: the warm band, or None away from dawn and dusk.

    Returns ``(r, g, b, a)``. The game only produces it while the sun is within 0.4 of the
    horizon in cosine terms, which is exactly when it is worth drawing.
    """
    c = math.cos(angle * 2.0 * math.pi)
    if not -0.4 <= c <= 0.4:
        return None

    t = c / 0.4 * 0.5 + 0.5
    alpha = 1.0 - (1.0 - math.sin(t * math.pi)) * 0.99
    return (t * 0.3 + 0.7, t * t * 0.7 + 0.2, 0.2, alpha * alpha)


@lru_cache(maxsize=1)
def environment_textures(search_root=None):
    """Read ``(sun, moon_phases, clouds)`` from the client jar as float arrays in 0..1.

    Raises:
        FileNotFoundError: If the jar has no ``textures/environment`` entries, which means
            the MineRL install is not the one this repo expects.
    """
    from PIL import Image

    from .atlas import jar_path

    out = {}
    with zipfile.ZipFile(jar_path(search_root)) as z:
        names = set(z.namelist())
        for name in ("sun", "moon_phases", "clouds"):
            entry = ENVIRONMENT_DIR + name + ".png"
            if entry not in names:
                raise FileNotFoundError("{} missing from {}".format(entry, jar_path(search_root)))

            img = Image.open(io.BytesIO(z.read(entry))).convert("RGBA")
            out[name] = np.asarray(img, dtype=np.float32) / 255.0

    return out["sun"], out["moon_phases"], out["clouds"]


def moon_phase(day_time) -> int:
    """``World.getMoonPhase`` -- which of the 8 cells of ``moon_phases.png`` is showing."""
    return int(int(day_time) // 24000 % 8)


class Sky(NamedTuple):
    """Everything the renderer needs to paint a sky and fade terrain into it.

    Attributes:
        sky_rgb: Base colour overhead.
        fog_rgb: Colour the horizon and distant terrain wash out to.
        sunrise_rgba: Warm band near dawn and dusk, or None.
        sun_dir: Unit vector toward the sun; the moon is opposite it.
        sun: ``(32, 32, 3)`` sun texture, drawn additively as the game does.
        moon: ``(32, 32, 3)`` the current phase, likewise.
        clouds: ``(256, 256)`` cloud alpha at 12 blocks per texel.
        cloud_rgb: Cloud colour, which is white scaled by the daylight.
        fog_start: Distance in blocks at which terrain begins to fade.
        fog_end: Distance at which it is entirely fog.
        day_time: The ``DayTime`` this was built from, for provenance.
    """

    sky_rgb: Tuple[float, float, float]
    fog_rgb: Tuple[float, float, float]
    sunrise_rgba: Optional[Tuple[float, float, float, float]]
    sun_dir: Tuple[float, float, float]
    sun: np.ndarray
    moon: np.ndarray
    clouds: np.ndarray
    cloud_rgb: Tuple[float, float, float]
    fog_start: float
    fog_end: float
    day_time: int


def make_sky(
    day_time,
    render_distance_chunks: int = 4,
    temperature: float = SWAMPLAND_TEMPERATURE,
    search_root=None,
) -> Sky:
    """Build the sky for one moment of one world.

    Args:
        day_time: ``level.dat``'s ``DayTime``, in ticks.
        render_distance_chunks: The client's render distance, which sets where fog ends.
        temperature: Biome temperature; swampland by default.
        search_root: Where to find the client jar; defaults to the installed ``minerl``.

    Returns:
        A :class:`Sky`.
    """
    angle = celestial_angle(day_time)
    sun_tex, moon_tex, clouds = environment_textures(search_root)
    phase = moon_phase(day_time)
    row, col = phase // 4, phase % 4
    cell = moon_tex[row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32, :3]
    far = float(render_distance_chunks) * 16.0
    factor = _day_factor(angle)
    return Sky(
        sky_rgb=sky_color(angle, temperature),
        fog_rgb=fog_color(angle),
        sunrise_rgba=sunrise_colors(angle),
        sun_dir=tuple(float(v) for v in sun_direction(angle)),
        sun=np.ascontiguousarray(sun_tex[..., :3]),
        moon=np.ascontiguousarray(cell),
        clouds=np.ascontiguousarray(clouds[..., 3]),
        cloud_rgb=(factor, factor, factor),
        fog_start=far * FOG_START_FRACTION,
        fog_end=far,
        day_time=int(day_time),
    )


def sky_from_world(world_dir, render_distance_chunks: int = 4, **kwargs) -> Sky:
    """Build the sky of a captured world, taking ``DayTime`` from its ``level.dat``."""
    from pathlib import Path

    from ..world.nbt import parse_compressed

    root = parse_compressed(Path(world_dir, "level.dat").read_bytes())
    # parse_compressed hands back the root as a (name, payload) pair.
    data = (root[1] if isinstance(root, tuple) else root)["Data"]
    return make_sky(int(data.get("DayTime", 0)), render_distance_chunks, **kwargs)


def _quad_axes(sun_dir: np.ndarray):
    """The two in-plane axes of the celestial quads, matching ``renderSky``'s rotations.

    The sun and moon are square billboards on a plane normal to ``sun_dir``; these are the
    axes their corners span, so a ray's offset in the plane maps straight to texture space.
    """
    # Local +X survives the rotations as world +z; local +Z becomes the horizontal-ish axis.
    a = math.atan2(-float(sun_dir[0]), float(sun_dir[1]))
    u = np.array([0.0, 0.0, 1.0])
    v = np.array([-math.cos(a), -math.sin(a), 0.0])
    return u, v


def _billboard(d, direction, u, v, half, texture, device):
    """Additive contribution of one celestial quad, as ``(N, 3)``."""
    dir_t = torch.as_tensor(direction, device=device, dtype=torch.float32)
    cos = d @ dir_t
    # A quad only ever faces the camera from in front of it; behind, `t` would be negative
    # and the offsets would fold the texture back over the opposite horizon.
    ahead = cos > 1e-3
    t = torch.where(ahead, CELESTIAL_DISTANCE / cos.clamp(min=1e-3), torch.zeros_like(cos))
    offset = t[:, None] * d - CELESTIAL_DISTANCE * dir_t
    su = (offset @ torch.as_tensor(u, device=device, dtype=torch.float32)) / half
    sv = (offset @ torch.as_tensor(v, device=device, dtype=torch.float32)) / half
    inside = ahead & (su.abs() <= 1.0) & (sv.abs() <= 1.0)

    tex = torch.as_tensor(texture, device=device, dtype=torch.float32)
    n = tex.shape[0]
    ix = (((su + 1.0) * 0.5) * n).to(torch.long).clamp(0, n - 1)
    iy = (((sv + 1.0) * 0.5) * n).to(torch.long).clamp(0, n - 1)
    return torch.where(inside[:, None], tex[iy, ix], torch.zeros(1, 3, device=device))


def background(sky: Sky, d, eye, device):
    """Colour every ray direction as sky, and say what terrain along it should fade to.

    Args:
        sky: The :class:`Sky` to paint.
        d: ``(N, 3)`` unit ray directions.
        eye: World position the rays start from.
        device: Torch device.

    Returns:
        ``(sky_rgb, fog_rgb)``, both ``(N, 3)``. The first is what an escaped ray shows; the
        second is what a ray that hit something fades into with distance, and deliberately
        carries no sun and no clouds -- terrain melting into the haze should not melt into a
        picture of the sun behind it.
    """
    base = torch.as_tensor(sky.sky_rgb, device=device, dtype=torch.float32)
    haze = torch.as_tensor(sky.fog_rgb, device=device, dtype=torch.float32)

    # Gradient: haze at the horizon easing up into the sky's own blue.
    up = d[:, 1]
    blend = (up.clamp(min=0.0) / HORIZON_BLEND).clamp(0.0, 1.0)
    col = haze[None] + (base - haze)[None] * blend[:, None]

    sun_dir = np.asarray(sky.sun_dir, dtype=np.float64)
    if sky.sunrise_rgba is not None:
        # A warm band around the sun's own bearing, strongest at the horizon; the falloff
        # exponents approximate the game's fan geometry.
        glow = torch.as_tensor(sky.sunrise_rgba[:3], device=device, dtype=torch.float32)
        toward = (d @ torch.as_tensor(sun_dir, device=device, dtype=torch.float32)).clamp(min=0.0)
        near_horizon = (1.0 - (up.abs() / GLOW_HEIGHT).clamp(0.0, 1.0)) ** 2
        weight = float(sky.sunrise_rgba[3]) * (toward**GLOW_FOCUS) * near_horizon
        col = col + (glow[None] - col) * weight[:, None]

    fog_target = col.clone()

    u, v = _quad_axes(sun_dir)
    col = col + _billboard(d, sun_dir, u, v, SUN_HALF_EXTENT, sky.sun, device)
    col = col + _billboard(d, -sun_dir, u, v, MOON_HALF_EXTENT, sky.moon, device)

    col = _clouds_over(sky, col, d, eye, device)
    return col.clamp(0.0, 1.0), fog_target.clamp(0.0, 1.0)


def _clouds_over(sky: Sky, col, d, eye, device):
    """Blend the cloud layer over a sky, where a ray reaches it."""
    eye_y = float(eye[1])
    dy = d[:, 1]
    # Rays running along the layer never reach it; the far ones are handled by the horizon
    # fade below rather than by tiling the texture out to the vanishing point.
    reaches = dy.abs() > 1e-3
    t = torch.where(reaches, (CLOUD_HEIGHT - eye_y) / torch.where(reaches, dy, dy + 1.0), -1.0)
    hit = reaches & (t > 0.0)
    if not bool(hit.any()):
        return col

    wx = float(eye[0]) + t * d[:, 0]
    wz = float(eye[2]) + t * d[:, 2]
    tex = torch.as_tensor(sky.clouds, device=device, dtype=torch.float32)
    n = tex.shape[0]
    ix = torch.remainder((wx / CLOUD_TEXEL_BLOCKS).floor().to(torch.long), n)
    iy = torch.remainder((wz / CLOUD_TEXEL_BLOCKS).floor().to(torch.long), n)
    alpha = torch.where(hit, tex[iy, ix], torch.zeros_like(t)) * CLOUD_ALPHA

    # Fade the layer out at its own edge rather than stopping dead, so the boundary reads as
    # distance and not as a rim. Measured horizontally, so shallow rays that reach the layer
    # far away carry no cloud.
    reach = ((wx - float(eye[0])) ** 2 + (wz - float(eye[2])) ** 2).sqrt()
    alpha = alpha * (1.0 - ((reach - (CLOUD_REACH - CLOUD_FADE)) / CLOUD_FADE)).clamp(0.0, 1.0)
    cloud = torch.as_tensor(sky.cloud_rgb, device=device, dtype=torch.float32)
    return col + (cloud[None] - col) * alpha[:, None]


def apply_fog(rgb, distance, fog_target, sky: Sky):
    """Fade hit surfaces into the haze, linearly between ``fog_start`` and ``fog_end``.

    Minecraft's ``GL_LINEAR`` fog over the render distance, which is why the far side of a
    valley is a flat pale wash in a recorded frame and crisp terrain in a bare voxel render.
    """
    span = max(sky.fog_end - sky.fog_start, 1e-6)
    f = ((distance - sky.fog_start) / span).clamp(0.0, 1.0)
    finite = torch.isfinite(distance)
    f = torch.where(finite, f, torch.zeros_like(f))
    return rgb + (fog_target - rgb) * f[:, None]

"""The camera model the Minecraft frames were rendered with.

- Field of view: ``options.txt`` expands as ``value * 40 + 70``, i.e. 130 deg for ``fov:1.5``;
  frames are square, so the vertical FoV is also the horizontal one.
- ``orientCamera`` moves the optical centre 0.05 blocks forward of the eye (``zNear``).
- Frames are rendered at ``partialTicks = 0``, so a physics-driven frame's camera is the
  previous tick's position with this tick's rotation (:func:`render_pose`). Teleported legs
  snap ``prevPos`` and have no lag, so :func:`render_pose` applies to the forward and turn
  legs only.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# Standing eye offset above the entity (feet) position that pose_raw stores.
EYE_HEIGHT = 1.62

# orientCamera pushes the optical centre this far along the view axis, after rotating.
FORWARD_OFFSET = 0.05

# Recorded in each episode's json to document the pose/frame alignment.
POSE_FRAME_ALIGNMENT = "render pose: position from the previous tick, rotation from this one"


def fov_vertical_deg() -> float:
    """Read the client's vertical field of view, in degrees.

    A client setting like the depth far plane, so it is read at runtime and recorded per
    episode: change it and every stored frame silently changes meaning.

    Raises:
        RuntimeError: If ``options.txt`` carries no ``fov`` line.
    """
    import minerl

    opts = Path(minerl.__file__).parent / "Malmo" / "Minecraft" / "run" / "options.txt"
    for line in opts.read_text().splitlines():
        if line.startswith("fov:"):
            return float(line.split(":", 1)[1]) * 40.0 + 70.0

    raise RuntimeError("fov not found in {}".format(opts))


def render_pose(prev_pose, pose):
    """Return a physics-driven frame's camera pose: ``prev_pose``'s position, ``pose``'s rotation."""
    out = np.array(pose, dtype=np.float64)
    out[:3] = np.asarray(prev_pose, dtype=np.float64)[:3]
    return out


def camera_basis(yaw_deg, pitch_deg):
    """Return the unit ``(forward, right, down)`` axes per pose, each ``(N,3)``.

    Minecraft yaw 0 faces ``+z`` and a left turn decreases it; pitch is positive looking
    down.
    """
    y = np.radians(np.asarray(yaw_deg, dtype=np.float64))
    p = np.radians(np.asarray(pitch_deg, dtype=np.float64))
    forward = np.stack([-np.sin(y) * np.cos(p), -np.sin(p), np.cos(y) * np.cos(p)], axis=-1)
    right = np.stack([-np.cos(y), np.zeros_like(y), -np.sin(y)], axis=-1)
    return forward, right, -np.cross(right, forward)


def camera_origins(pose):
    """Return the optical centres ``(N,3)`` for a ``(N,5)`` pose track, whose y is the feet."""
    pose = np.asarray(pose, dtype=np.float64)
    forward, _, _ = camera_basis(pose[:, 3], pose[:, 4])
    origins = pose[:, :3].copy()
    origins[:, 1] += EYE_HEIGHT
    return origins + FORWARD_OFFSET * forward


def pixel_offsets(height: int, width: int, fov_deg: float):
    """Per-pixel ``(right, down)`` offsets for rays whose forward component is 1.

    Scaled this way, ``origin + depth * (forward + x*right + y*down)`` is the surface point:
    the stored depth is perspective z along the view axis, so no normalization enters.
    """
    tan = math.tan(math.radians(fov_deg) / 2.0)
    rows, cols = np.mgrid[0:height, 0:width]
    return ((cols + 0.5) / width * 2.0 - 1.0) * tan, ((rows + 0.5) / height * 2.0 - 1.0) * tan

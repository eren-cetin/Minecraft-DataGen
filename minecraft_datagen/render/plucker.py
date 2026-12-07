"""Plucker-ray utilities: pose -> c2w/K -> per-pixel rays -> flow-style visualization.

Used to verify camera/video alignment; the ray math follows the SMART model's Plucker
conditioning.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from matplotlib import cm


def build_intrinsics(
    num_frames: int, height: int, width: int, fov_vertical_deg: float
) -> torch.Tensor:
    """Build ``(T, 3, 3)`` normalized intrinsics shared across frames from the vertical FoV.

    Returns ``fx/W, fy/H, cx/W, cy/H`` -- the convention ``compute_plucker_maps``
    consumes (its UV grid lives in [0, 1]). For square images
    ``fx_norm = fy_norm = 0.5 / tan(fov_vert / 2)``.
    """
    fov_rad = math.radians(fov_vertical_deg)
    fy_pixel = (height / 2.0) / math.tan(fov_rad / 2.0)
    fx_pixel = fy_pixel  # square pixels: vertical FoV determines both
    K = torch.tensor(
        [
            [fx_pixel / width, 0.0, 0.5],
            [0.0, fy_pixel / height, 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return K.unsqueeze(0).expand(num_frames, 3, 3).contiguous()


def agent_pose_to_c2w(
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    eye_height: float,
    height: np.ndarray | None = None,
) -> torch.Tensor:
    """Build (T, 4, 4) c2w from planar agent state (``pos (T,2)``, unit ``dir (T,2)``).

    Maps ``(x, y) -> (x, eye_height, -y)`` into a y-up world; the y flip preserves rotation
    handedness. Basis columns are ``right = forward x up``, ``down = forward x right``,
    ``forward = heading``, and frame 0 is normalized to the identity. A per-frame height
    delta comes from ``agent_pos[:, 2]`` or from ``height``, which wins if both are given.
    """
    T = agent_pos.shape[0]
    agent_pos = np.asarray(agent_pos)
    if height is None and agent_pos.shape[1] >= 3:
        height = agent_pos[:, 2]

    eye = torch.zeros(T, 3, dtype=torch.float32)
    eye[:, 0] = torch.from_numpy(np.asarray(agent_pos[:, 0])).float()
    eye[:, 1] = float(eye_height)
    if height is not None:
        eye[:, 1] += torch.from_numpy(np.asarray(height)).float()
    eye[:, 2] = -torch.from_numpy(np.asarray(agent_pos[:, 1])).float()

    forward = torch.zeros(T, 3, dtype=torch.float32)
    forward[:, 0] = torch.from_numpy(np.asarray(agent_dir[:, 0])).float()
    forward[:, 2] = -torch.from_numpy(np.asarray(agent_dir[:, 1])).float()
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    up = torch.tensor([0.0, 1.0, 0.0]).expand(T, 3)
    right = torch.cross(forward, up, dim=-1)
    right = right / right.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    down = torch.cross(forward, right, dim=-1)  # = -up for a level camera

    R_c2w = torch.stack([right, down, forward], dim=-1)  # (T, 3, 3)
    c2w = torch.zeros(T, 4, 4, dtype=torch.float32)
    c2w[:, :3, :3] = R_c2w
    c2w[:, :3, 3] = eye
    c2w[:, 3, 3] = 1.0

    # Normalize so frame 0 is identity. (1, 4, 4) @ (T, 4, 4) -> (T, 4, 4).
    return torch.linalg.inv(c2w[0:1]) @ c2w


def compute_plucker_maps(
    intrinsics: torch.Tensor, c2w: torch.Tensor, h: int, w: int
) -> torch.Tensor:
    """Compute per-pixel Plucker embeddings ``(T, 6, h, w)`` = ``[moment (o x d); direction]``.

    Uses a normalized UV grid at pixel centers and unit ray directions rotated by c2w.

    Args:
        intrinsics: ``(T, 3, 3)`` normalized intrinsics (see :func:`build_intrinsics`).
        c2w: ``(T, 4, 4)`` camera-to-world extrinsics.
        h: Ray-grid height (image height for full-resolution rays).
        w: Ray-grid width.
    """
    T = c2w.shape[0]
    dtype = intrinsics.dtype

    jj, ii = torch.meshgrid(
        torch.linspace(0.5 / h, 1 - 0.5 / h, h, dtype=dtype),
        torch.linspace(0.5 / w, 1 - 0.5 / w, w, dtype=dtype),
        indexing="ij",
    )
    i = ii.reshape(1, -1)  # (1, N) broadcasting over T
    j = jj.reshape(1, -1)

    fx, fy = intrinsics[:, 0, 0:1], intrinsics[:, 1, 1:2]  # (T, 1)
    cx, cy = intrinsics[:, 0, 2:3], intrinsics[:, 1, 2:3]

    xs = (i - cx) / fx  # (T, N)
    ys = (j - cy) / fy
    zs = torch.ones_like(xs)
    directions = torch.stack([xs, ys, zs], dim=-1)  # (T, N, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    rays_d = directions @ c2w[:, :3, :3].transpose(-1, -2)
    rays_o = c2w[:, :3, 3][:, None, :].expand(-1, h * w, -1)
    plucker = torch.cat([torch.cross(rays_o, rays_d, dim=-1), rays_d], dim=-1)  # (T, N, 6)
    return plucker.reshape(T, h, w, 6).permute(0, 3, 1, 2).contiguous()


def plucker_to_flow_vis(plucker_tensor) -> tuple[np.ndarray, np.ndarray]:
    """Visualize one frame's ``(6, H, W)`` Plucker map.

    Moment magnitude maps to a viridis heatmap (distance of the ray line from the
    origin); direction maps to an HSV hue over the rays' x-y sweep. Returns
    ``(moment_rgb, direction_rgb)`` float arrays in [0, 1] of shape (H, W, 3).
    """
    m = np.asarray(plucker_tensor[:3])
    d = np.asarray(plucker_tensor[3:])

    rad = np.arctan2(d[1], d[0])
    d_vis = (rad + np.pi) / (2 * np.pi)
    vis_direction = cm.get_cmap("hsv")(d_vis)[:, :, :3]

    m_mag = np.linalg.norm(m, axis=0)
    v_max = np.percentile(m_mag, 95) if np.any(m_mag > 0) else 1
    m_norm = np.clip(m_mag / (v_max + 1e-8), 0, 1)
    vis_moment = cm.get_cmap("viridis")(m_norm)[:, :, :3]

    return vis_moment, vis_direction

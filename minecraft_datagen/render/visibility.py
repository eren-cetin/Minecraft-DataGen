"""Per-pixel "did the forward leg already see this?" masks.

A pixel is seen iff, for at least one forward-leg frame, its surface point is in front of
that camera, inside its image, and not hidden by nearer geometry:

1. Unproject ``P = origin_t + depth[t, v, u] * dir_t(v, u)`` (:mod:`render.camera`).
2. Project into reference camera ``s`` and test the frustum.
3. Occlude by a z-buffer test against ``ref_depth[s]`` at the pixel ``P`` lands on, with a
   tolerance (:data:`ABS_TOL`, :data:`REL_TOL`).

Codes: :data:`UNSEEN`, :data:`SEEN`, :data:`NO_GEOMETRY` (sky). Clouds are in the depth
buffer and count as geometry; filter on unprojected height to drop them (see the README).
"""

from __future__ import annotations

import numpy as np
import torch

from .camera import camera_basis, camera_origins, pixel_offsets

# Mask codes. Plain ints so they survive the round trip through a uint8 .npy; the encoding
# is also recorded in each sample's json.
UNSEEN = 0
SEEN = 1
NO_GEOMETRY = 2

# Occlusion slack: a point counts as visible when its depth from the reference camera is no
# more than this beyond what that camera recorded. The absolute term is in blocks; the
# relative term covers float16 depth quantisation, which grows with range.
ABS_TOL = 0.10
REL_TOL = 0.02

# Reference (frame, point) pairs per batch, which is what bounds peak memory.
CHUNK_ELEMS = 16_000_000

# A point must be at least this far in front of a reference camera to project into it.
_Z_EPS = 0.05


def resolve_device(device=None) -> torch.device:
    """Return the device the mask is computed on; ``None`` picks cuda when it is available."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(device)


def has_geometry(depth, far: float) -> np.ndarray:
    """Return True where a pixel shows a real surface rather than sky."""
    depth = np.asarray(depth)
    return np.isfinite(depth) & (depth < 0.999 * far)


@torch.no_grad()
def seen_mask_against(
    query_depth,
    query_pose,
    ref_depth,
    ref_pose,
    fov_deg: float,
    far: float,
    abs_tol: float = ABS_TOL,
    rel_tol: float = REL_TOL,
    chunk_elems: int = CHUNK_ELEMS,
    device=None,
) -> np.ndarray:
    """Mask the query frames against an arbitrary set of reference frames.

    Occlusion is settled by the reference frames' own depth buffers (``ref_depth``).

    Args:
        query_depth: ``(Nq,H,W)`` z-depth in blocks for the frames to mask, ``inf`` = sky.
        query_pose: ``(Nq,5)`` render poses for those frames.
        ref_depth: ``(Nr,H,W)`` z-depth for the observing frames.
        ref_pose: ``(Nr,5)`` render poses for those frames.
        fov_deg: Vertical field of view.
        far: Depth far plane in blocks; at or beyond it a pixel is sky.
        abs_tol: Occlusion slack in blocks.
        rel_tol: Occlusion slack as a fraction of range.
        chunk_elems: Reference (frame, point) pairs per batch.
        device: Torch device; ``None`` picks cuda when available.

    Returns:
        ``(Nq,H,W)`` uint8 of :data:`UNSEEN` / :data:`SEEN` / :data:`NO_GEOMETRY`.
    """
    dev = resolve_device(device)
    q_np = np.asarray(query_depth, dtype=np.float32)
    r_depth = torch.as_tensor(np.asarray(ref_depth, dtype=np.float32), device=dev)
    n_query, height, width = q_np.shape
    n_ref = r_depth.shape[0]

    geometry = has_geometry(q_np, far)
    out = np.where(geometry, UNSEEN, NO_GEOMETRY).astype(np.uint8)
    if n_ref == 0 or n_query == 0:
        return out

    q_pose = np.asarray(query_pose, dtype=np.float64)
    r_pose = np.asarray(ref_pose, dtype=np.float64)
    q_fwd, q_right, q_down = camera_basis(q_pose[:, 3], q_pose[:, 4])
    q_orig = camera_origins(q_pose)
    xs, ys = pixel_offsets(height, width, fov_deg)

    t = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=dev)  # noqa: E731
    r_fwd, r_right, r_down = (t(v) for v in camera_basis(r_pose[:, 3], r_pose[:, 4]))
    r_orig = t(camera_origins(r_pose))
    r_flat = r_depth.reshape(n_ref, -1)
    tan = float(np.tan(np.radians(fov_deg) / 2.0))

    # Per query frame: its pixels are independent, and keeping the batch to one frame lets
    # every reference fit in a single chunk, which is where the speed comes from.
    for i in range(n_query):
        vis = geometry[i]
        if not vis.any():
            continue

        ray = q_fwd[i] + xs[..., None] * q_right[i] + ys[..., None] * q_down[i]
        pts = q_orig[i] + q_np[i][..., None].astype(np.float64) * ray
        points = t(pts[vis])

        seen = torch.zeros(len(points), dtype=torch.bool, device=dev)
        start = 0
        while start < n_ref:
            # Resolved points drop out, so later reference frames get cheaper and the batch
            # recomputes each round rather than being fixed at the first pending count.
            pending = (~seen).nonzero(as_tuple=True)[0]
            if not len(pending):
                break

            stop = min(start + max(1, chunk_elems // max(1, len(pending))), n_ref)
            w = points[pending].unsqueeze(0) - r_orig[start:stop].unsqueeze(1)
            z = (w * r_fwd[start:stop].unsqueeze(1)).sum(-1)
            z_div = z.clamp(min=_Z_EPS)
            u = (w * r_right[start:stop].unsqueeze(1)).sum(-1) / z_div / tan
            v = (w * r_down[start:stop].unsqueeze(1)).sum(-1) / z_div / tan
            col = ((u + 1.0) / 2.0 * width - 0.5).round().long()
            row = ((v + 1.0) / 2.0 * height - 0.5).round().long()
            framed = (z > _Z_EPS) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
            flat = row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
            ref = r_flat[start:stop].gather(1, flat)
            # A sky reference pixel cannot witness a surface: had the point been there and
            # visible, that pixel would carry its depth rather than nothing.
            witnessed = framed & torch.isfinite(ref) & (z <= ref + abs_tol + rel_tol * z)
            seen[pending[witnessed.any(0)]] = True
            start = stop

        out[i][vis] = seen.cpu().numpy().astype(np.uint8)

    return out


def forward_leg_seen_masks(
    depth,
    pose,
    n_forward: int,
    fov_deg: float,
    far: float,
    abs_tol: float = ABS_TOL,
    rel_tol: float = REL_TOL,
    chunk_elems: int = CHUNK_ELEMS,
    device=None,
) -> np.ndarray:
    """Mask a whole episode against its own forward leg.

    Frames ``[0, n_forward)`` are the reference set and every frame gets a mask, so the
    result slices by leg exactly like ``rgb`` and ``depth`` do. The forward leg's own frames
    are filled in directly rather than reprojected: a reference frame is a member of the
    reference set, so whatever it shows was by definition observed on the way out.

    Args:
        depth: ``(T,H,W)`` z-depth in blocks for the whole episode.
        pose: ``(T,5)`` render poses for the whole episode.
        n_forward: Number of leading frames making up the forward leg.
        fov_deg: Vertical field of view.
        far: Depth far plane in blocks.
        abs_tol: Occlusion slack in blocks.
        rel_tol: Occlusion slack as a fraction of range.
        chunk_elems: Reference (frame, point) pairs per batch.
        device: Torch device; ``None`` picks cuda when available.

    Returns:
        ``(T,H,W)`` uint8 of :data:`UNSEEN` / :data:`SEEN` / :data:`NO_GEOMETRY`.
    """
    depth = np.asarray(depth, dtype=np.float32)
    pose = np.asarray(pose, dtype=np.float64)
    n_forward = int(n_forward)

    mask = np.empty(depth.shape, dtype=np.uint8)
    mask[:n_forward] = np.where(has_geometry(depth[:n_forward], far), SEEN, NO_GEOMETRY)

    if n_forward < depth.shape[0]:
        rest = slice(n_forward, None)
        mask[rest] = seen_mask_against(
            depth[rest],
            pose[rest],
            depth[:n_forward],
            pose[:n_forward],
            fov_deg,
            far,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            chunk_elems=chunk_elems,
            device=device,
        )

    return mask

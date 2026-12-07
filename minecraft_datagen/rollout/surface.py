"""Fuse an episode's per-tick terrain windows into world-coordinate rasters.

Two things make this more than a paste. The windows are stale: Malmo builds them
server-side, so the one arriving with tick ``t`` is centred on the agent's position at
``t - lag`` while ``location_stats`` is synchronous. Pairing them naively smears the map,
so :func:`choose_lag` measures the offset from the data. And the window top follows the
agent, so a column taller than the agent is scanned from part-way down; when samples
disagree, the one taken from greater height wins, since it can only reveal more.

Pure numpy: testable without Minecraft.
"""

from __future__ import annotations

import numpy as np

from ..env.blocks import UNOBSERVED

# Lags to consider. The async hop is a client tick out and a client tick back, so the
# true value is 1 or 2; 0 and 3 are scanned as controls -- if either wins, the assumption
# behind this module is wrong and the probe should say so loudly.
LAG_CANDIDATES = (0, 1, 2, 3)

# Measured directly by teleporting the agent and counting ticks until the grid changes
# (probe_env phase E). Used when the correlation scan cannot separate candidates, which it
# often cannot: on a real walk lags 0 and 2 score identically.
DEFAULT_LAG = 2

# How far the winner must beat the runner-up before it is believed over DEFAULT_LAG.
LAG_MARGIN = 0.02


def _centers(poses):
    """Agent block position per tick as ``(bx, by, bz)`` int arrays.

    Floor, never truncate: Malmo centres the window on ``new BlockPos(double)``, which
    floors toward negative infinity, and these worlds straddle x/z = 0.
    """
    p = np.asarray(poses, dtype=np.float64)
    return (
        np.floor(p[:, 0]).astype(np.int64),
        np.floor(p[:, 1]).astype(np.int64),
        np.floor(p[:, 2]).astype(np.int64),
    )


def _overlap(g_prev, g_next, dx, dz):
    """Agreement between two windows over the world cells both cover.

    Window ``next`` sits ``(dx, dz)`` blocks from ``prev``, so ``next[r, c]`` and
    ``prev[r + dz, c + dx]`` are the same world column. Returns ``(matches, cells)``.
    """
    n = g_prev.shape[0]
    r0, r1 = max(0, -dz), min(n, n - dz)
    c0, c1 = max(0, -dx), min(n, n - dx)
    if r0 >= r1 or c0 >= c1:
        return 0, 0

    a = g_next[r0:r1, c0:c1]
    b = g_prev[r0 + dz : r1 + dz, c0 + dx : c1 + dx]
    both = (a != UNOBSERVED) & (b != UNOBSERVED)
    return int(((a == b) & both).sum()), int(both.sum())


def choose_lag(grids, poses, candidates=LAG_CANDIDATES, default=DEFAULT_LAG, margin=LAG_MARGIN):
    """Pick the tick offset between a window and the pose it is centred on.

    For the true lag, consecutive windows agree where they overlap; for a wrong one they
    disagree wherever the agent moved. Pairs whose window top changed are skipped, so a
    mismatch means misregistration rather than one window seeing further down a column.

    Scores bunch together on a real walk, so the winner can be decided by noise; when the
    margin over the runner-up is under ``margin``, ``default`` is used instead.

    Returns:
        ``(lag, agreement, scores)``; ``scores`` maps every candidate to its agreement, so
        the decision stays auditable in the shard metadata. Agreement is 0.0 and the
        default is returned if the agent never moved enough to be informative.
    """
    g = np.asarray(grids)
    bx, by, bz = _centers(poses)
    scores = {}
    for lag in candidates:
        matches = cells = 0
        for t in range(lag + 1, len(g)):
            s, s_prev = t - lag, t - lag - 1
            if by[s] != by[s_prev]:
                continue  # the window top moved: a mismatch would not mean misalignment

            dx, dz = int(bx[s] - bx[s_prev]), int(bz[s] - bz[s_prev])
            if dx == 0 and dz == 0:
                # The agent stayed in the same block, so the two windows are identical
                # under every lag. Scoring these says nothing about registration, and
                # under the hop policy they are the majority -- left in, they drag every
                # candidate up to ~0.95 and bury the real signal.
                continue

            m, c = _overlap(g[t - 1], g[t], dx, dz)
            matches += m
            cells += c

        if cells:
            scores[lag] = matches / cells

    if not scores:
        return default, 0.0, {}

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    lag, agreement = ranked[0]
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin and default in scores:
        lag, agreement = default, scores[default]

    return lag, agreement, scores


def build_map(grids, poses, radius: int, lag: int, unobserved=UNOBSERVED, dtype=None):
    """Fuse agent-centred windows into one world raster.

    Args:
        grids: ``(T, side, side)`` uint8 windows, ``side = 2 * radius + 1``.
        poses: ``(T, 5)`` absolute poses; window ``t`` is centred on pose ``t - lag``.
        radius: The window radius in blocks.
        lag: Ticks a window trails its pose by, from :func:`choose_lag`.
        unobserved: Value marking a cell no window reported.
        dtype: Raster dtype; defaults to uint8, the block-id layers' type.

    Returns:
        ``(raster, (origin_x, origin_z), meta)``. ``raster[row, col]`` is the world
        column ``x = origin_x + col``, ``z = origin_z + row`` -- the join back to
        ``pose_raw`` -- and is ``0`` where nothing was ever observed. ``(None, None, {})``
        if no window carried anything.
    """
    g = np.asarray(grids)
    bx, by, bz = _centers(poses)
    side = 2 * int(radius) + 1

    # A window is usable if it lines up with a real pose and carries anything at all;
    # the handler substitutes an all-unobserved window for a missing or short payload.
    use = [t for t in range(lag, len(g)) if (g[t] != unobserved).any()]
    if not use:
        return None, None, {}

    src = [t - lag for t in use]
    x0 = int(bx[src].min()) - radius
    z0 = int(bz[src].min()) - radius
    width = int(bx[src].max()) + radius - x0 + 1
    height = int(bz[src].max()) + radius - z0 + 1

    raster = np.full((height, width), unobserved, dtype=dtype or np.uint8)
    # Height of the agent when each cell was last written, so a sample from higher ground
    # can overwrite one taken from lower down but not the other way round.
    best_y = np.full((height, width), np.iinfo(np.int32).min, dtype=np.int32)

    for t, s in zip(use, src):
        row, col = int(bz[s]) - radius - z0, int(bx[s]) - radius - x0
        win = g[t]
        dst = raster[row : row + side, col : col + side]
        seen = best_y[row : row + side, col : col + side]
        take = (win != unobserved) & (int(by[s]) > seen)
        np.copyto(dst, win, where=take)
        np.copyto(seen, np.int32(by[s]), where=take)

    meta = {
        "lag": int(lag),
        "n_ticks": len(use),
        "n_dropped": int(len(g) - len(use)),
        "coverage": round(float((raster != unobserved).mean()), 4),
    }
    return raster, (x0, z0), meta


def build_height_map(grids, poses, radius: int, lag: int, no_height: int = -32768):
    """Fuse per-tick top-of-column levels into one absolute world height raster.

    Levels arrive relative to the agent's feet, so each sample is shifted by that tick's
    block height. Samples merge by maximum: a window whose ceiling cut through a column
    under-reports it and never over-reports it.

    Returns ``(raster, (origin_x, origin_z), meta)`` like :func:`build_map`; ``no_height``
    marks a column never resolved.
    """
    g = np.asarray(grids, dtype=np.int32)
    bx, by, bz = _centers(poses)
    side = 2 * int(radius) + 1

    use = [t for t in range(lag, len(g)) if (g[t] != no_height).any()]
    if not use:
        return None, None, {}

    src = [t - lag for t in use]
    x0 = int(bx[src].min()) - radius
    z0 = int(bz[src].min()) - radius
    width = int(bx[src].max()) + radius - x0 + 1
    height = int(bz[src].max()) + radius - z0 + 1

    raster = np.full((height, width), no_height, dtype=np.int32)
    for t, s in zip(use, src):
        row, col = int(bz[s]) - radius - z0, int(bx[s]) - radius - x0
        win = g[t]
        absolute = np.where(win != no_height, win + int(by[s]), no_height)
        dst = raster[row : row + side, col : col + side]
        np.copyto(dst, np.maximum(dst, absolute), where=absolute != no_height)

    seen = raster != no_height
    meta = {
        "n_ticks": len(use),
        "coverage": round(float(seen.mean()), 4),
        "min": int(raster[seen].min()) if seen.any() else None,
        "max": int(raster[seen].max()) if seen.any() else None,
    }
    return raster.astype(np.int16), (x0, z0), meta


def aligned(raster, origin, target_shape, target_origin, fill=UNOBSERVED):
    """Re-window ``raster`` onto another raster's origin and shape.

    The layers are captured at different radii, so their bounding boxes differ. Forcing
    them onto the surface layer's window means a consumer has one origin to reason about
    and the rasters line up cell for cell; anything outside the overlap is ``fill``.
    """
    out = np.full(target_shape, fill, dtype=raster.dtype)
    dz = int(origin[1]) - int(target_origin[1])
    dx = int(origin[0]) - int(target_origin[0])
    r0, c0 = max(0, dz), max(0, dx)
    r1 = min(target_shape[0], dz + raster.shape[0])
    c1 = min(target_shape[1], dx + raster.shape[1])
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = raster[r0 - dz : r1 - dz, c0 - dx : c1 - dx]

    return out

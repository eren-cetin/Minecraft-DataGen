"""Probe the RetrievalExplore env: smoke rollout, pose/render alignment, retrace look.

Phases A-G in one run (D-G opt-in), artifacts under ``--out``:

A. Smoke -- ``--steps`` frames of the hop policy; ``forward.mp4`` + ``forward_poses.npy``.
B. Alignment -- teleport-replay the forward track reversed with ``yaw_offset=0``; the argmin
   offset of pose error / frame L1 is the ``frame_lag`` for ``build_retrieval.yaml``.
C. Retrace look -- the real return leg beside the reversed forward frames, ``replay_flip_sxs.mp4``.
D. Surface grid (``--grid-radius R``) -- validate the terrain-grid observation; ``surface_map.*``.
E. Grid lag (with D) -- measure the grid's staleness with a teleport.
F. Depth (``--depth``) -- depth against Malmo's line-of-sight ray; ``depth_series.npy``.
G. World save (``--world``) -- capture the world save and read it back with the Anvil reader.

Run (needs java 8 + a display)::

    xvfb-run -a .venv/bin/python -m minecraft_datagen.cli.probe_env --out outputs/probe
"""

import argparse
import logging
import time
from pathlib import Path

import imageio
import numpy as np

from ..control.policy import HopPolicy, env_action
from ..env.blocks import BLOCK_RGB, UNOBSERVED, block_names, palette_rgb
from ..rollout.episode import read_pose, teleport_action
from ..rollout.surface import DEFAULT_LAG, build_map, choose_lag

log = logging.getLogger(__name__)


def _replay(env, targets, yaw_offset):
    """Teleport through ``targets`` and return the observed (frames, poses)."""
    frames, poses = [], []
    for tgt in targets:
        obs, _, done, _ = env.step(teleport_action(tgt, yaw_offset=yaw_offset))
        assert not done, "episode ended during teleport replay"
        frames.append(obs["pov"])
        poses.append(read_pose(obs))

    return np.asarray(frames, dtype=np.uint8), np.asarray(poses)


def _l1(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _overlap_agreement(g0, p0, g1, p1, swap=False):
    """Agreement between two consecutive windows where they cover the same world cells.

    The windows are agent-centred, so a step of ``(dx, dz)`` blocks slides the world
    content by that much. Under the assumed layout -- rows are z, columns are x, both
    floored like Malmo's ``BlockPos`` -- cell ``[r, c]`` of the later window is the same
    world column as ``[r + dz, c + dx]`` of the earlier one. ``swap`` tests the
    transposed hypothesis instead, as a control: if that scores higher, the index
    formula is backwards.

    Returns ``(agreement, n_cells)``; ``None`` when the step left no overlap.
    """
    dx = int(np.floor(p1[0])) - int(np.floor(p0[0]))
    dz = int(np.floor(p1[2])) - int(np.floor(p0[2]))
    if swap:
        dx, dz = dz, dx

    n = g0.shape[0]
    # Rows of g1 in [r0, r1) line up with rows of g0 shifted by dz, and likewise columns.
    r0, r1 = max(0, -dz), min(n, n - dz)
    c0, c1 = max(0, -dx), min(n, n - dx)
    if r0 >= r1 or c0 >= c1:
        return None

    later = g1[r0:r1, c0:c1]
    earlier = g0[r0 + dz : r1 + dz, c0 + dx : c1 + dx]
    return float((later == earlier).mean()), int(later.size)


def _probe_surface(grids, poses, radius, out):
    """Phase D: validate the surface-grid observation and dump the accumulated map."""
    side = 2 * radius + 1
    missing = sum(1 for g in grids if g is None)
    got = [(g, p) for g, p in zip(grids, poses) if g is not None]
    log.info("[D] %d ticks, %d without the observation", len(grids), missing)
    if not got:
        log.error("[D] the terrain_grid observation never arrived -- capture is not working")
        return

    # The observation is a dict of layers; validate the surface layer and report what the
    # canopy layer adds.
    layers = sorted(got[0][0]) if isinstance(got[0][0], dict) else None
    log.info("[D] layers: %s", layers)
    if layers:
        for name in layers:
            stack = np.asarray([g[name] for g, _ in got])
            log.info(
                "[D]   %-8s shape %s, observed %.2f",
                name,
                stack.shape[1:],
                float((stack != (-32768 if name == "height" else 0)).mean()),
            )
        got = [(g["surface"], p) for g, p in got]

    shapes = {g.shape for g, _ in got}
    log.info("[D] shapes %s (want {(%d, %d)})", shapes, side, side)

    # The handler substitutes an all-unobserved tick when Malmo returns a short array,
    # which happens when a column is air through the whole y window. A real window always
    # hits something (bedrock at worst), so an all-zero tick means the invariant broke.
    blank = sum(1 for g, _ in got if not g.any())
    log.info(
        "[D] %d/%d ticks all-unobserved (want 0; >0 => short arrays, deepen Y_DOWN)",
        blank,
        len(got),
    )

    names = block_names()
    log.info("[D] %d distinct blocks: %s", len(names) - 1, ", ".join(names[1:]) or "-")
    unmapped = [n for n in names[1:] if n.split(":")[-1] not in BLOCK_RGB]
    if unmapped:
        log.warning(
            "[D] unmapped in env.blocks.BLOCK_RGB (render magenta): %s", ", ".join(unmapped)
        )

    grids = np.asarray([g for g, _ in got])
    centres = np.asarray([p for _, p in got])

    # Malmo builds the window asynchronously, so it trails the pose it is centred on.
    # Scan the candidates: the true lag is the one whose consecutive windows agree where
    # they overlap. Lag 0 winning would mean the observation is synchronous after all;
    # nothing agreeing means the index formula or the BlockPos floor is wrong.
    best_lag, best, scores = choose_lag(grids, centres)
    log.info(
        "[D] overlap agreement by lag: %s",
        "  ".join("{}={:.3f}".format(k, v) for k, v in sorted(scores.items())),
    )
    log.info(
        "[D] best lag %d at %.3f -- %s",
        best_lag,
        best,
        "layout and centring CONFIRMED"
        if best > 0.95
        else "LOW: check the reshape order, the BlockPos floor, and the y window",
    )

    # Transposed control: if rows were x rather than z, swapping the step components
    # would score better. It must not.
    swapped = []
    for (g0, p0), (g1, p1) in zip(got, got[1:]):
        s = _overlap_agreement(g0, p0, g1, p1, swap=True)
        if s and s[1] > 16:
            swapped.append(s[0])
    if swapped:
        log.info(
            "[D] transposed-layout control at lag 0: %.3f (must lose to the best above)",
            float(np.mean(swapped)),
        )

    raster, origin, meta = build_map(grids, centres, radius, best_lag)
    if raster is None:
        log.error("[D] nothing accumulated")
        return

    log.info(
        "[D] map %dx%d blocks at world origin (x=%d, z=%d); coverage %.2f, %d ticks used",
        raster.shape[1],
        raster.shape[0],
        origin[0],
        origin[1],
        meta["coverage"],
        meta["n_ticks"],
    )

    # Every visited column must be observed: this is the world-coordinate join the
    # figure depends on, and the check most likely to catch an off-by-one. floor, not
    # truncation -- these worlds straddle x/z = 0.
    rows = np.floor(poses[:, 2]).astype(np.int64) - origin[1]
    cols = np.floor(poses[:, 0]).astype(np.int64) - origin[0]
    inside = (rows >= 0) & (rows < raster.shape[0]) & (cols >= 0) & (cols < raster.shape[1])
    seen = inside.copy()
    seen[inside] = raster[rows[inside], cols[inside]] != UNOBSERVED
    log.info(
        "[D] trajectory cells inside the map %d/%d, observed %d/%d (want all)",
        int(inside.sum()),
        len(poses),
        int(seen.sum()),
        len(poses),
    )

    np.save(out / "surface_map.npy", raster)
    rgb = np.array(palette_rgb(names), dtype=np.uint8)[raster]
    imageio.imwrite(out / "surface_map.png", rgb)


def _probe_lag(env, radius, jump=40, hold=10):
    """Phase E: measure the grid's staleness directly, instead of inferring it.

    The correlation scan in ``rollout.surface`` cannot separate lag 0 from lag 2 on a real
    walk -- they score exactly equal, because under ``action_repeat=5`` the agent's per-tick
    block displacement is mostly a repeated unit step, so both hypotheses imply the same
    shift. A teleport breaks that degeneracy: hold the agent still so the grid is frozen,
    jump far enough that the new window shares no cells with the old, and count the ticks
    until the returned grid changes. That count is the lag.
    """
    here = read_pose(env.step(env_action("noop"))[0])

    # Hold still: the grid must stop changing, or nothing below means anything.
    held = []
    for _ in range(hold):
        obs = env.step(teleport_action(here, yaw_offset=0.0))[0]
        held.append(obs["terrain_grid"]["surface"].copy())

    frozen = [np.array_equal(held[i], held[i + 1]) for i in range(len(held) // 2, len(held) - 1)]
    log.info("[E] holding still: grid frozen on %d/%d consecutive pairs", sum(frozen), len(frozen))
    if not all(frozen):
        log.warning("[E] the grid changes while the agent is stationary -- lag is not measurable")
        return None

    # Jump clear of the current window (2*radius wide) but well inside render distance.
    far = here.copy()
    far[0] += jump
    far[2] += jump
    after = []
    for _ in range(hold):
        obs = env.step(teleport_action(far, yaw_offset=0.0))[0]
        after.append(obs["terrain_grid"]["surface"].copy())

    changed = [not np.array_equal(held[-1], g) for g in after]
    lag = changed.index(True) if any(changed) else None
    log.info(
        "[E] after a %d-block jump, grid changed at tick: %s",
        jump,
        changed.index(True) if any(changed) else "never",
    )
    if lag is None:
        log.error(
            "[E] the grid never changed after teleporting -- capture is not tracking the agent"
        )
    else:
        log.info(
            "[E] MEASURED LAG = %d tick(s); rollout.surface.DEFAULT_LAG is %d", lag, DEFAULT_LAG
        )
        if lag != DEFAULT_LAG:
            log.warning("[E] DEFAULT_LAG disagrees with the measurement -- update it")

    return lag


def _probe_depth(env, out, steps=60):
    """Phase F: capture depth against an independent metric reference, for offline analysis.

    A depth buffer cannot validate itself, so every frame records the centre pixel next to
    ``LineOfSight.distance`` -- Malmo's own server-side ray, computed against the world
    rather than read off the rasterizer. Everything is written to disk for offline analysis.

    Saves ``depth_series.npy`` with columns
    ``(centre, ray, min_central, x, y, z, yaw, pitch)`` plus a few full frames.
    """
    rng = np.random.default_rng(0)
    policy = HopPolicy(rng)
    rows, frames = [], []
    for _ in range(steps):
        a, _ = policy.sample()
        obs = env.step(a)[0]
        dep, los = obs.get("depth"), obs.get("line_of_sight")
        if dep is None or los is None:
            continue

        d = np.asarray(dep, dtype=np.float64)
        h, w = d.shape
        # The ray is infinitely thin; the centre pixel covers a small solid angle, so also
        # record the nearest depth in a small central patch. If the ray agrees with that but
        # not the exact centre, the disagreement is sub-pixel aim, not a broken conversion.
        patch = d[h // 2 - 2 : h // 2 + 3, w // 2 - 2 : w // 2 + 3]
        pose = read_pose(obs)
        rows.append((float(d[h // 2, w // 2]), float(los), float(patch.min()), *pose))
        if len(frames) < 4:
            frames.append((np.asarray(obs["pov"], dtype=np.uint8), d.astype(np.float32)))

    if not rows:
        log.error("[F] no depth/ray pairs -- the patched jar may not be in use")
        return

    arr = np.asarray(rows)
    np.save(out / "depth_series.npy", arr)
    for i, (rgb, d) in enumerate(frames):
        imageio.imwrite(out / "depth_rgb_{}.png".format(i), rgb)
        np.save(out / "depth_frame_{}.npy".format(i), d)
        imageio.imwrite(
            out / "depth_vis_{}.png".format(i),
            (np.clip(d, 0, 40) / 40.0 * 255).astype(np.uint8),
        )

    hit = arr[:, 1] > 0
    log.info(
        "[F] %d frames, %d ray hits; saved series + %d frames",
        len(arr),
        int(hit.sum()),
        len(frames),
    )
    log.info(
        "[F] centre depth  min %.2f med %.2f max %.2f",
        arr[:, 0].min(),
        float(np.median(arr[:, 0])),
        arr[:, 0].max(),
    )
    log.info(
        "[F] ray distance  min %.2f med %.2f max %.2f",
        arr[hit, 1].min(),
        float(np.median(arr[hit, 1])),
        arr[hit, 1].max(),
    )
    for off in (0, 1, 2):
        a = arr[off:, 0]
        b = arr[: len(arr) - off, 1]
        m = b > 0
        if m.sum() < 3:
            continue
        e = a[m] - b[m]
        log.info(
            "[F] centre vs ray, offset %+d: median |err| %.3f  frac within 0.5 = %.2f",
            off,
            float(np.median(np.abs(e))),
            float((np.abs(e) < 0.5).mean()),
        )
    for off in (0, 1, 2):
        a = arr[off:, 2]
        b = arr[: len(arr) - off, 1]
        m = b > 0
        if m.sum() < 3:
            continue
        e = a[m] - b[m]
        log.info(
            "[F] patch-min vs ray, offset %+d: median |err| %.3f  frac within 0.5 = %.2f",
            off,
            float(np.median(np.abs(e))),
            float((np.abs(e) < 0.5).mean()),
        )


def _probe_world(env, out, seed, poses):
    """Phase G: capture the episode's world save and read it back offline.

    This is the check the 3-D viewer stands on. Three things can go wrong independently and
    all of them look the same downstream (an empty or wrong-looking map), so each is
    asserted separately: the save is found and copied, ``level.dat`` says it is the world
    this seed generated, and the Anvil reader gets real blocks out of the region files.
    """
    from ..env.world_save import capture, newest_save, unpack
    from ..world.volume import level_info, read_volume

    world_dir = newest_save(env)
    log.info("phase G: world dir %s", world_dir)
    if world_dir is None:
        log.error("phase G: no world save directory found; capture is not possible")
        return

    log.info(
        "phase G: name %s (a TEMP_ prefix would mean Malmo reaps it at the next reset)",
        world_dir.name,
    )
    data, info = capture(env)
    if not data:
        log.error("phase G: capture returned nothing")
        return

    (out / "world.tar").write_bytes(data)
    log.info("phase G: captured %.2f MB -> %s", len(data) / 1e6, out / "world.tar")
    log.info("phase G: level.dat %s", info)
    if info.get("seed") != int(seed):
        log.warning("phase G: level.dat seed %s != probe seed %d", info.get("seed"), seed)

    # Read it back the way mc-orbit-ui will: unpack, then cut a box around the agent.
    world = unpack(data, out / "world")
    log.info("phase G: level_info after unpack: %s", level_info(world))

    # From the walk that just happened, not from the env: capture() flushed by resetting,
    # so the agent is now standing in a different world.
    walked = np.asarray(poses)
    cx, cy, cz = (int(v) for v in walked[-1, :3])
    lo = (cx - 24, max(cy - 12, 0), cz - 24)
    hi = (cx + 24, min(cy + 24, 255), cz + 24)
    ids, meta = read_volume(world, lo, hi)
    solid = int((ids > 0).sum())
    log.info(
        "phase G: box %s..%s -> %s, %d solid voxels (%.1f%%), %d distinct block ids",
        lo,
        hi,
        ids.shape,
        solid,
        100.0 * solid / ids.size,
        len(np.unique(ids)),
    )
    if solid == 0:
        log.error("phase G: the box is entirely air -- the reader or the capture is wrong")
        return

    from ..render.atlas import block_names

    names = block_names()
    counts = {}
    for bid, n in zip(*np.unique(ids, return_counts=True)):
        counts[names[bid] if bid < len(names) else str(bid)] = int(n)
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
    log.info("phase G: most common blocks %s", top)
    np.save(out / "world_ids.npy", ids)
    np.save(out / "world_meta.npy", meta)
    log.info("phase G: agent at (%d, %d, %d); volume saved for offline rendering", cx, cy, cz)


def main():
    """Run the probe phases and write artifacts under ``--out``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs/probe")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--settle", type=int, default=30)
    p.add_argument(
        "--world",
        action="store_true",
        help="enable phase G: capture the world save and read it back with the Anvil reader",
    )
    p.add_argument(
        "--depth",
        action="store_true",
        help="enable phase F: float32 metric depth (needs the patched Malmo jar)",
    )
    p.add_argument(
        "--grid-radius",
        type=int,
        default=0,
        help="enable phase D: request a (2r+1)^2 top-down surface-block window per tick",
    )
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import gym

    from ..env.spec import RetrievalExplore

    spec = RetrievalExplore(
        resolution=(args.resolution, args.resolution),
        biomes=[6],
        grid_radius=args.grid_radius,
        line_of_sight=args.depth,
        include_depth=args.depth,
        keep_world=args.world,
    )
    try:
        spec.register()
    except Exception:
        pass

    log.info("launching Minecraft (first launch builds nothing but still takes minutes)...")
    env = gym.make(spec.name)
    env.seed(args.seed)
    obs = env.reset()

    # Settle and level the camera.
    level = env_action("noop")
    level["setPitch"] = np.array([0.0], dtype=np.float32)
    obs, _, _, _ = env.step(level)
    for _ in range(args.settle - 1):
        obs, _, _, _ = env.step(env_action("noop"))

    # Phase A: forward hop-policy rollout.
    rng = np.random.default_rng(args.seed)
    policy = HopPolicy(rng)
    fwd_f, fwd_p = [obs["pov"]], [read_pose(obs)]
    grids = [obs.get("terrain_grid")] if args.grid_radius else []
    step_s = []
    for _ in range(args.steps - 1):
        a, _ = policy.sample()
        t0 = time.perf_counter()
        obs, _, done, _ = env.step(a)
        step_s.append(time.perf_counter() - t0)
        assert not done, "episode ended during the forward probe"
        fwd_f.append(obs["pov"])
        fwd_p.append(read_pose(obs))
        if args.grid_radius:
            grids.append(obs.get("terrain_grid"))

    fwd_f, fwd_p = np.asarray(fwd_f, dtype=np.uint8), np.asarray(fwd_p)
    disp = np.linalg.norm(fwd_p[-1, [0, 2]] - fwd_p[0, [0, 2]])
    log.info("[A] pose[0]  x=%.2f y=%.2f z=%.2f yaw=%.1f pitch=%.1f", *fwd_p[0])
    log.info("[A] pose[-1] x=%.2f y=%.2f z=%.2f yaw=%.1f pitch=%.1f", *fwd_p[-1])
    log.info(
        "[A] planar displacement %.2f blocks over %d frames; y range [%.2f, %.2f]",
        disp,
        len(fwd_p),
        fwd_p[:, 1].min(),
        fwd_p[:, 1].max(),
    )
    log.info(
        "[A] env.step: mean %.1f ms over %d steps (compare --grid-radius 0 vs >0)",
        1e3 * float(np.mean(step_s)),
        len(step_s),
    )
    imageio.mimwrite(out / "forward.mp4", list(fwd_f), fps=20, macro_block_size=1)
    np.save(out / "forward_poses.npy", fwd_p)

    # Phase B: no-flip reversed replay -> pose and render alignment.
    targets = fwd_p[::-1]
    bwd_f, bwd_p = _replay(env, targets, yaw_offset=0.0)
    same = np.linalg.norm(bwd_p[:, :3] - targets[:, :3], axis=1)
    behind = np.linalg.norm(bwd_p[1:, :3] - targets[:-1, :3], axis=1)
    log.info("[B] pose err same-step:  mean %.4f max %.4f blocks", same.mean(), same.max())
    log.info("[B] pose err one-behind: mean %.4f max %.4f blocks", behind.mean(), behind.max())
    xz = np.linalg.norm(bwd_p[:, [0, 2]] - targets[:, [0, 2]], axis=1)
    dy = bwd_p[:, 1] - targets[:, 1]
    log.info(
        "[B] err split: xz mean %.4f max %.4f | y mean %+.4f min %+.4f max %+.4f",
        xz.mean(),
        xz.max(),
        dy.mean(),
        dy.min(),
        dy.max(),
    )
    yaw_err = np.abs((bwd_p[:, 3] - targets[:, 3] + 180.0) % 360.0 - 180.0)
    log.info("[B] yaw err: mean %.3f max %.3f deg", yaw_err.mean(), yaw_err.max())
    ff = fwd_f[::-1]
    for off in (-1, 0, 1):
        if off >= 0:
            l1 = _l1(bwd_f[off:] if off else bwd_f, ff[: len(ff) - off or None])
        else:
            l1 = _l1(bwd_f[:off], ff[-off:])
        log.info("[B] render L1 @ offset %+d: %.2f  (argmin offset = frame_lag)", off, l1)
    imageio.mimwrite(out / "replay_noflip.mp4", list(bwd_f), fps=20, macro_block_size=1)

    # Phase C: the real return leg (yaw flipped), side-by-side with reversed forward.
    flip_f, flip_p = _replay(env, targets, yaw_offset=180.0)
    err = np.linalg.norm(flip_p[:, :3] - targets[:, :3], axis=1)
    log.info("[C] retrace err: mean %.4f max %.4f blocks", err.mean(), err.max())
    strip = np.concatenate([ff, flip_f], axis=2)
    imageio.mimwrite(out / "replay_flip_sxs.mp4", list(strip), fps=20, macro_block_size=1)
    np.save(out / "replay_flip_poses.npy", flip_p)

    # Phase D: the surface-block grid, checked before any collection run trusts it.
    if args.grid_radius > 0:
        _probe_surface(grids, fwd_p, args.grid_radius, out)
        # Phase E: settle the lag by direct measurement.
        _probe_lag(env, args.grid_radius)

    # Phase F: the patched depth plane, against an independent metric reference.
    if args.depth:
        _probe_depth(env, out)

    # Phase G: the world save. Must run before close(), which rmtree's the instance dir.
    if args.world:
        _probe_world(env, out, args.seed, fwd_p)

    env.close()
    log.info("probe artifacts in %s", out)


if __name__ == "__main__":
    main()

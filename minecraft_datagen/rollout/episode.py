"""Roll out one Minecraft there-and-back episode with an exact N/K/M frame structure.

The same state machine as MemoryMaze-DataGen's ``rollout.episode``, on MineRL:

1. forward leg -- N frames of genuine physics under the TECO hop policy, with the
   ground-truth pose read from ``location_stats`` every frame;
2. rotation block -- K frames: brake noops, then real +-turn_deg camera steps
   summing to exactly 180 degrees, then hold noops;
3. return leg -- M frames replaying the forward pose track backwards (yaw+180)
   through per-tick ``tp``/``setYaw``/``setPitch`` commands, so the retrace is
   exact on arbitrary terrain (jumps become descents; no drift, no impossible
   climbs). Physics cannot fail here, but the world stays live (water, mobs).

``env.store_resolution`` reduces every frame as it arrives, so an episode can be
rendered at one resolution and stored at another (see :func:`_shrink_obs`).
"""

import logging

import numpy as np
from PIL import Image

from ..control.policy import (
    N_ACTIONS,
    HopPolicy,
    LoopWalkPolicy,
    LowChamferPolicy,
    env_action,
    mirror_action_ids,
)
from ..env.blocks import NO_HEIGHT, block_names
from ..render.camera import render_pose
from .surface import aligned, build_height_map, build_map, choose_lag

log = logging.getLogger(__name__)


class EpisodeAborted(RuntimeError):
    """The env ended the episode early (death) -- re-roll with another seed."""


def wrap_deg(a):
    """Wrap degrees to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def read_pose(obs):
    """The ground-truth ``(x, y, z, yaw, pitch)`` float64 pose from ``location_stats``."""
    ls = obs["location_stats"]
    return np.array(
        [
            float(ls["xpos"]),
            float(ls["ypos"]),
            float(ls["zpos"]),
            float(ls["yaw"]),
            float(ls["pitch"]),
        ],
        dtype=np.float64,
    )


def teleport_action(pose, yaw_offset=180.0):
    """A noop-based action teleporting to ``pose`` with its yaw flipped by ``yaw_offset``."""
    a = env_action("noop")
    a["tp"] = np.asarray(pose[:3], dtype=np.float32)
    a["setYaw"] = np.array([wrap_deg(pose[3] + yaw_offset)], dtype=np.float32)
    a["setPitch"] = np.array([pose[4]], dtype=np.float32)
    return a


def _shrink_obs(obs, factor):
    """Reduce an observation's ``pov`` and ``depth`` planes by an integer ``factor``.

    Rendering above the stored resolution is how LoopCraft antialiases its frames (it
    renders 512 and boxes down to 256), and the supersampling is part of the training
    distribution rather than a detail of storage -- so it happens here, as frames arrive,
    and everything downstream (the seen mask, the shard) sees only the reduced size.

    RGB uses PIL's BOX filter, which at an integer factor is the area mean LoopCraft's own
    ``Image.resize(..., BOX)`` applies. Depth takes the block MINIMUM instead: a mean across
    an occlusion edge reports a range lying on neither of the two surfaces it straddles,
    while the minimum keeps the near one.

    Args:
        obs: A MineRL observation dict.
        factor: Integer reduction factor; ``<= 1`` returns ``obs`` untouched.

    Returns:
        The observation, with ``pov`` and any ``depth`` replaced by reduced copies.
    """
    if factor <= 1:
        return obs

    pov = np.asarray(obs["pov"])
    h, w = pov.shape[0] // factor, pov.shape[1] // factor
    out = dict(obs)
    out["pov"] = np.asarray(Image.fromarray(pov).resize((w, h), Image.BOX))
    if "depth" in obs:
        depth = np.asarray(obs["depth"], dtype=np.float32)
        out["depth"] = depth.reshape(h, factor, w, factor).min(axis=(1, 3))

    return out


def _step(env, action, where, factor=1):
    obs, _, done, _ = env.step(action)
    if done:
        raise EpisodeAborted(f"episode ended early during {where}")
    return _shrink_obs(obs, factor)


# The action ids a forward-leg step may carry. Enforced at the step rather than left to
# surface later: `mirror_action_ids` looks ids up in a dict on the return leg, so anything
# outside this set is a bare KeyError at assembly -- after every tick has been paid for, and
# not an EpisodeAborted, so no caller re-rolls it.
FORWARD_IDS = frozenset({0, 1, 2, 3})


def begin_episode(env, seed, traj) -> dict:
    """Reset the world, settle the agent, and open a rollout session.

    Split out of :func:`rollout_episode` so the forward leg can be driven one tick at a time
    from outside -- by the browser UI's keyboard driver (``ui.app``) as well as by ``HopPolicy``.
    Both paths run the same code, so a hand-driven episode is structurally identical to a
    generated one.

    Args:
        env: A live ``RetrievalExplore`` gym env.
        seed: Episode seed -- seeds the policy stream and the world generator.
        traj: The trajectory knobs; see :func:`rollout_episode`.

    Returns:
        A mutable session dict holding the env, the accumulators, and the one-tick pose
        carry. Pass it to :func:`step_episode` and then :func:`finish_episode`.

    Raises:
        ValueError: If ``turn_deg`` does not divide 180, ``n_turn`` is too small to fit the
            spin, ``init_action_id`` is not a storable id, or ``env.store_resolution`` does
            not divide the rendered frame.
        EpisodeAborted: If the env ends during the settle.
    """
    pol = traj["policy"]
    turn_deg = float(pol["turn_deg"])
    n_spin = int(round(180.0 / turn_deg))
    if abs(n_spin * turn_deg - 180.0) > 1e-6:
        raise ValueError(f"turn_deg={turn_deg} does not divide 180")

    n_turn = int(traj["n_turn"])
    # 0 is not "too small": it is the walk-only shape, which finish_episode pairs with
    # n_return 0.
    if n_turn and n_turn < n_spin:
        raise ValueError(f"n_turn={n_turn} < {n_spin} spin frames at {turn_deg} deg/frame")

    init_id = int(traj.get("init_action_id", 0))
    if init_id not in FORWARD_IDS:
        raise ValueError(f"init_action_id {init_id} outside {sorted(FORWARD_IDS)}")

    rng = np.random.default_rng(seed)
    env.seed(int(seed) % (2**31 - 1))  # world seed rides the Malmo token; reset each episode
    obs = env.reset()

    # Frames are reduced on arrival when the env renders above the stored size, so the settle
    # frames already come back at the size every later stage will see. Measured off the live
    # frame rather than env.resolution: the instance is launched once per worker and reused,
    # so a config edited mid-run would check itself instead of the running renderer.
    store = traj["env"].get("store_resolution")
    shrink = 1
    if store:
        store = int(store)
        h, w = np.shape(obs["pov"])[:2]
        if h != w or h % store:
            raise ValueError(f"store_resolution={store} does not divide the {h}x{w} render")

        shrink = h // store

    # Unrecorded settle: land the spawn drop, load chunks, and level the camera.
    level = env_action("noop")
    level["setPitch"] = np.array([0.0], dtype=np.float32)
    obs = _step(env, level, "settle", shrink)
    prev = read_pose(obs)
    for _ in range(int(traj["env"]["n_settle"]) - 1):
        prev = read_pose(obs)
        obs = _step(env, env_action("noop"), "settle", shrink)

    # Frame 0 is the settled view. Two pose tracks: `raw` is what the simulator reported at the
    # end of each tick (teleport targets, retrace check); `poses` is the render pose the frame
    # was drawn from, which any geometry over the frames needs (render.camera).
    cur = read_pose(obs)
    grid_radius = int(traj["env"].get("grid_radius", 0))
    return {
        "env": env,
        "traj": traj,
        "seed": seed,
        # Also drives finish_episode's turn_sign draw; a hand-driven leg makes no policy draws,
        # so its turn direction differs from a generated one with the same seed.
        "rng": rng,
        "obs": obs,
        # render_pose needs last tick's position; recomputing it from the current obs would
        # shift every stored pose by a tick.
        "prev": cur,
        "frames": [obs["pov"]],
        # Frame 0 has no producing action: id init_action_id (0 = init; 1 keeps one-hot channel
        # 0 empty, which also needs n_turn == 180/turn_deg so the spin has no noop frames).
        "ids": [init_id],
        "poses": [render_pose(prev, cur)],
        "raw": [cur],
        # Decided once, here. A later tick appending to a list that was never started would
        # leave np.asarray(depths) ragged.
        "depths": [obs["depth"]] if "depth" in obs else None,
        # Buffered rather than fused as they arrive: Malmo builds them asynchronously, so each
        # is centred on a pose a tick or two old and the offset is measured from the episode's
        # own data (see rollout.surface).
        "windows": [(obs.get("terrain_grid"), cur)] if grid_radius > 0 else [],
        "grid_radius": grid_radius,
        "turn_deg": turn_deg,
        "n_spin": n_spin,
        "shrink": shrink,
        "init_id": init_id,
    }


def step_episode(session, action, action_id):
    """Advance the forward leg by one tick.

    Args:
        session: A session from :func:`begin_episode`.
        action: The env action dict, as :func:`control.policy.env_action` builds it.
        action_id: Its discrete id; see :data:`FORWARD_IDS`.

    Returns:
        The session, mutated in place.

    Raises:
        ValueError: If ``action_id`` is not one the shard schema can store.
        EpisodeAborted: If the env ends this tick.
    """
    if int(action_id) not in FORWARD_IDS:
        raise ValueError(
            f"action_id {action_id} outside {sorted(FORWARD_IDS)}; the stored action is a "
            f"{N_ACTIONS}-wide one-hot with no room for it"
        )

    obs = _step(session["env"], action, "forward leg", session["shrink"])
    cur = read_pose(obs)
    session["obs"] = obs
    session["frames"].append(obs["pov"])
    session["poses"].append(render_pose(session["prev"], cur))
    session["raw"].append(cur)
    session["prev"] = cur
    session["ids"].append(int(action_id))
    if session["depths"] is not None:
        session["depths"].append(obs["depth"])
    if session["grid_radius"] > 0:
        session["windows"].append((obs.get("terrain_grid"), cur))

    return session


def finish_episode(session) -> dict:
    """Turn, retrace the walk, and assemble the episode.

    The forward leg is however long it ended up: ``n_forward`` comes from the frames
    actually collected, not from the config, so a hand-driven walk of any length is valid.
    ``n_return`` is clamped to it -- stopping a walk after 40 frames with a configured
    ``n_return`` of 101 would otherwise be unsatisfiable -- and a ``n_return`` of ``None``
    means retrace all of it, which is what brings the agent back to where it started.

    Args:
        session: A session from :func:`begin_episode`, driven by :func:`step_episode`.

    Returns:
        The episode dict; see :func:`rollout_episode`.

    Raises:
        ValueError: If the forward leg is empty.
        EpisodeAborted: If the env ends during the turn or the return.
    """
    env, traj, seed, rng = session["env"], session["traj"], session["seed"], session["rng"]
    obs, prev = session["obs"], session["prev"]
    frames, ids = session["frames"], session["ids"]
    poses, raw = session["poses"], session["raw"]
    depths, windows = session["depths"], session["windows"]
    grid_radius, turn_deg, n_spin = session["grid_radius"], session["turn_deg"], session["n_spin"]
    shrink = session["shrink"]
    height_radius = int(traj["env"].get("height_radius", 10))

    n_forward = len(frames)
    if n_forward < 1:
        raise ValueError("the forward leg is empty; drive at least one frame")

    n_turn = int(traj["n_turn"])
    # A missing n_return means retrace the whole walk. The replay steps backwards from the
    # last forward pose, so it only reaches the start when n_return == n_forward -- anything
    # less strands the agent partway back, which defeats the there-and-back structure. A
    # hand-driven leg has no length known up front, so this is its natural default.
    requested = traj.get("n_return")
    n_return = n_forward if requested is None else min(int(requested), n_forward)
    # A walk-only episode -- LoopCraft's own shape, no spin and no return -- is n_turn 0
    # with n_return 0. Either alone is a misconfiguration.
    walk_only = n_turn == 0 and n_return == 0
    if not walk_only and n_return < 1:
        raise ValueError(f"n_return must be at least 1; got {requested}")
    if not walk_only and n_turn == 0:
        raise ValueError(f"n_turn 0 needs n_return 0 too (a walk-only episode); got {requested}")

    # Rotation block: brake | spin 180 in real turn steps | hold. The spin keeps
    # the train-distribution turn rate (and hop, if turn_jump) rather than a
    # synthetic smooth yaw sweep.
    if walk_only:
        turn_sign = n_brake = n_spin = 0
    else:
        turn_sign = int(traj.get("turn_sign", 0)) or int(rng.choice([-1, 1]))
        turn_name = "left" if turn_sign < 0 else "right"
        n_brake = min(int(traj.get("n_brake", (n_turn - n_spin) // 2)), n_turn - n_spin)
        n_hold = n_turn - n_brake - n_spin
        plan = [("noop", n_brake), (turn_name, n_spin), ("noop", n_hold)]
        for name, count in plan:
            for _ in range(count):
                a = env_action(name, turn_deg, jump=bool(traj.get("turn_jump", True)))
                obs = _step(env, a, "rotation block", shrink)
                cur = read_pose(obs)
                frames.append(obs["pov"])
                poses.append(render_pose(prev, cur))
                raw.append(cur)
                prev = cur
                ids.append({"noop": 0, "left": 2, "right": 3}[name])
                if depths is not None:
                    depths.append(obs["depth"])
                if grid_radius > 0:
                    windows.append((obs.get("terrain_grid"), raw[-1]))

    # Return leg: teleport-replay the forward poses backwards, yaw flipped.
    # frame_lag covers a possible one-tick command->render delay: the obs matching
    # target t is the one observed frame_lag steps after its command.
    lag = int(traj.get("frame_lag", 0))
    fwd_raw = raw[:n_forward]
    # Retrace fidelity (observed return positions vs their teleport targets) is empty for a
    # walk-only episode, and its stats below are then 0 rather than NaN, which JSON has no
    # standard spelling for; n_return == 0 is the discriminator.
    err = np.zeros(0)
    if not walk_only:
        targets = [fwd_raw[n_forward - 1 - t] for t in range(n_return)]
        buf_frames, buf_raw, buf_depths = [], [], []
        for k in range(n_return + lag):
            tgt = targets[min(k, n_return - 1)]
            obs = _step(env, teleport_action(tgt), "return leg", shrink)
            buf_frames.append(obs["pov"])
            buf_raw.append(read_pose(obs))
            if depths is not None:
                buf_depths.append(obs["depth"])
            if grid_radius > 0:
                windows.append((obs.get("terrain_grid"), buf_raw[-1]))
        frames += buf_frames[lag:]
        # No render_pose here: teleporting snaps prevPos, so this leg's frames are drawn from
        # the position the observation reports rather than the previous tick's.
        poses += buf_raw[lag:]
        if depths is not None:
            depths += buf_depths[lag:]
        ids += mirror_action_ids(np.asarray(ids[:n_forward]), session["init_id"])[
            :n_return
        ].tolist()

        # Retrace fidelity: observed return positions vs their teleport targets.
        got = np.asarray(buf_raw[lag:])[:, :3]
        want = np.asarray(targets)[:, :3]
        err = np.linalg.norm(got - want, axis=1)

    # Forward coverage: how far the leg ever got from its start (planar). A
    # near-zero value means the agent hopped against an obstacle all leg
    # (spawn-facing-a-tree); the builder re-rolls such episodes.
    fwd_xy = np.asarray(fwd_raw)[:, [0, 2]]
    fwd_displacement = float(np.linalg.norm(fwd_xy - fwd_xy[0], axis=1).max())

    assert len(frames) == n_forward + n_turn + n_return
    episode = {
        "rgb": np.asarray(frames, dtype=np.uint8),
        **({"depth": np.asarray(depths, dtype=np.float32)} if depths is not None else {}),
        "pose": np.asarray(poses, dtype=np.float64),
        "action_ids": np.asarray(ids, dtype=np.int64),
        "n_forward": n_forward,
        "n_turn": n_turn,
        "n_return": n_return,
        "n_brake": n_brake,
        "n_spin": n_spin,
        "turn_sign": turn_sign,
        "retrace_err": float(err.max()) if err.size else 0.0,
        "retrace_err_mean": float(err.mean()) if err.size else 0.0,
        "fwd_displacement": fwd_displacement,
        "seed": int(seed),
    }

    vis = traj.get("visibility") or {}
    if vis.get("enabled"):
        if depths is None:
            raise ValueError("visibility.enabled needs env.include_depth (and the patched jar)")

        from ..data.retrieval_webdataset import _encode_depth, depth_far
        from ..render.camera import fov_vertical_deg
        from ..render.visibility import forward_leg_seen_masks

        # Mask the depth that will actually ship, not the float32 it came from: float16's
        # ULP near the far plane is 0.06 blocks, so a value just inside it rounds out to
        # sky on storage and the mask would disagree with its own depth map on those pixels.
        episode["seen_mask"] = forward_leg_seen_masks(
            _encode_depth(episode["depth"], depth_far()).astype(np.float32),
            episode["pose"],
            n_forward,
            fov_vertical_deg(),
            depth_far(),
            abs_tol=float(vis.get("abs_tol", 0.10)),
            rel_tol=float(vis.get("rel_tol", 0.02)),
            chunk_elems=int(vis.get("chunk_elems", 16_000_000)),
            device=vis.get("device"),
        )

    usable = [(g, p) for g, p in windows if g is not None]
    if usable:
        centres = np.asarray([p for _, p in usable])
        surface = np.asarray([g["surface"] for g, _ in usable])
        canopy = np.asarray([g["canopy"] for g, _ in usable])
        heights = np.asarray([g["height"] for g, _ in usable])

        # One lag for all three layers: they come from the same request on the same tick.
        grid_lag, agreement, lag_scores = choose_lag(surface, centres)
        raster, origin, meta = build_map(surface, centres, grid_radius, grid_lag)
        if raster is not None:
            episode["surface_block"] = raster
            episode["surface_origin"] = origin
            episode["surface_names"] = block_names()
            episode["surface_radius"] = grid_radius
            episode["surface_meta"] = dict(
                meta,
                agreement=round(float(agreement), 4),
                lag_scores={int(k): round(float(v), 4) for k, v in lag_scores.items()},
            )

            # The canopy layer shares the surface's origin so the two rasters align cell
            # for cell; forcing the same window avoids a second origin to reconcile.
            can_raster, can_origin, _ = build_map(canopy, centres, grid_radius, grid_lag)
            if can_raster is not None:
                episode["canopy_block"] = aligned(can_raster, can_origin, raster.shape, origin)

            hgt, h_origin, h_meta = build_height_map(
                heights, centres, height_radius, grid_lag, no_height=NO_HEIGHT
            )
            if hgt is not None:
                episode["surface_height"] = aligned(
                    hgt, h_origin, raster.shape, origin, fill=NO_HEIGHT
                )
                episode["surface_meta"]["height"] = h_meta

            log.info(
                "terrain %dx%d, surface %.2f canopy %.2f height %.2f, lag %d (%.3f of %s)",
                raster.shape[1],
                raster.shape[0],
                meta["coverage"],
                float((episode.get("canopy_block", raster) != 0).mean()),
                h_meta.get("coverage", 0.0) if hgt is not None else 0.0,
                grid_lag,
                agreement,
                {k: round(v, 3) for k, v in sorted(lag_scores.items())},
            )

    # Capture the world last: every chunk the agent walked through has been generated by
    # now, and Malmo does not reap this world folder until the next one is created, so the
    # copy has the whole gap before the next reset() to happen in.
    if traj.get("env", {}).get("keep_world"):
        from ..env.world_save import capture

        data, info = capture(env)
        if data:
            episode["world"] = data
            episode["world_meta"] = info
            if info.get("seed") not in (None, int(seed)):
                # Not fatal, but the capture is of a different world than the one this
                # episode's frames came from, so figures drawn from it would be wrong.
                log.warning(
                    "captured world seed %s != episode seed %d", info.get("seed"), int(seed)
                )

            log.info(
                "world captured: %.2f MB, level.dat seed %s", len(data) / 1e6, info.get("seed")
            )

    return episode


def rollout_episode(env, seed, traj):
    """Roll out one there-and-back episode of exactly N+K+M frames.

    A thin driver over :func:`begin_episode`, :func:`step_episode` and
    :func:`finish_episode`, so the bulk collector and the browser UI's keyboard driver produce
    episodes through the same code rather than two implementations that drift.

    Args:
        env: A live ``RetrievalExplore`` gym env (reused across episodes).
        seed: Episode seed -- seeds the policy stream and the world generator.
        traj: Mapping with the trajectory knobs (``n_forward``/``n_turn``/
            ``n_return``, ``policy.*`` including ``policy.kind``, ``env.n_settle``,
            ``env.store_resolution``, ``init_action_id``, ``turn_jump``, ``turn_sign``,
            ``frame_lag``).

    Returns:
        Dict with ``rgb`` (T,H,W,3) uint8, ``pose`` (T,5) float64 absolute
        ``(x, y, z, yaw, pitch)``, ``action_ids`` (T,) int64, the leg frame
        counts, ``turn_sign``, ``retrace_err`` stats and ``seed``.

    Raises:
        EpisodeAborted: If the env returns ``done`` before the frame budget.
        ValueError: If the trajectory knobs are inconsistent.
    """
    n_forward, n_return = int(traj["n_forward"]), int(traj["n_return"])
    # Checked up front, not just clamped in finish_episode: for a generated episode a
    # return longer than the walk is a misconfiguration worth failing on, while for a
    # hand-driven one it just means the walk was stopped early. n_turn 0 with n_return 0
    # is the walk-only shape finish_episode accepts.
    walk_only = int(traj["n_turn"]) == 0 and n_return == 0
    if not walk_only and not 1 <= n_return <= n_forward:
        raise ValueError(f"n_return must be in [1, n_forward]; got {n_return} vs {n_forward}")

    session = begin_episode(env, seed, traj)
    pol = traj["policy"]
    kind = str(pol.get("kind", "hop"))
    if kind == "hop":
        policy = HopPolicy(
            session["rng"],
            prob_forward=float(pol["prob_forward"]),
            action_repeat=int(pol["action_repeat"]),
            max_consec_fwd=int(pol["max_consec_fwd"]),
            turn_deg=session["turn_deg"],
        )
    elif kind == "loopwalk":
        policy = LoopWalkPolicy(
            session["rng"],
            action_repeat=int(pol["action_repeat"]),
            turn_deg=session["turn_deg"],
        )
    elif kind == "lowchamfer":
        # Plans the whole forward leg up front, frame 0 included (see the class), so the
        # n_forward - 1 samples below replay exactly the rest of the chosen plan.
        policy = LowChamferPolicy(
            session["rng"],
            n_forward,
            action_repeat=int(pol["action_repeat"]),
            turn_deg=session["turn_deg"],
            cutoff=int(pol.get("cutoff", 256)),
            window=pol.get("window"),
        )
    else:
        raise ValueError(
            f"unknown policy.kind {kind!r}; expected 'hop', 'loopwalk' or 'lowchamfer'"
        )

    for _ in range(n_forward - 1):
        step_episode(session, *policy.sample())

    return finish_episode(session)

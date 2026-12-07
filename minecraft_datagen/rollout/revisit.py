"""Roll out one revisit-heavy Minecraft episode: walk | spin | back | spin | out again.

Built to give a memory model frequent same- and opposite-heading revisits. Everything is real
physics from the same four actions the walks use:

1. walk -- N frames of hop-policy physics with ground-truth poses (the retrieval forward leg);
2. spin -- 180 degrees in real turn steps;
3. back -- the agent steers itself back along its recorded positions in reverse
   (``control.steer.SteerPolicy``), glancing 40-60 degrees aside every ``glance_every`` frames;
4. spin -- back around;
5. out -- the same steering along the walk's positions forward, so frames revisit walk poses
   with the same heading.

The ``min_coverage`` gate measures how much of the walk the back and out legs cover.
"""

import logging

import numpy as np

from ..control.policy import HopPolicy
from ..control.steer import SteerPolicy, spin_actions
from .episode import EpisodeAborted, begin_episode, step_episode

log = logging.getLogger(__name__)


def _coverage(walk_xz, leg_xz, radius=1.0):
    """Share of walk positions a leg passed within ``radius`` of, and the leg's median offset."""
    if len(leg_xz) == 0:
        return 0.0, float("inf")
    d = np.linalg.norm(walk_xz[:, None, :] - leg_xz[None, :, :], axis=-1)
    return float((d.min(axis=1) < radius).mean()), float(np.median(d.min(axis=0)))


def rollout_revisit_episode(env, seed, traj):
    """Roll out one walk | spin | back | spin | out episode; every frame from a real action.

    Args:
        env: A live ``RetrievalExplore`` gym env (reused across episodes).
        seed: Episode seed -- seeds the policy stream and the world generator.
        traj: Mapping with ``n_walk``/``n_back``/``n_out``, ``spin_sign`` (0 = random),
            ``policy.*``, ``steer.*`` (see :class:`SteerPolicy`), ``env.*`` and
            ``visibility.*``.

    Returns:
        Dict with ``rgb`` (T,H,W,3) uint8, ``pose`` (T,5) float64 absolute
        ``(x, y, z, yaw, pitch)`` render poses, ``action_ids`` (T,) int64 (valid on every
        frame), ``legs`` name -> ``(start, end)``, ``glances`` ``[start, end, turns, sign]``
        in episode frame indices, coverage statistics, ``fwd_displacement`` and ``seed``;
        plus ``depth`` and ``seen_mask`` when the env and config ask for them.

    Raises:
        EpisodeAborted: If the env returns ``done`` before the frame budget.
        ValueError: If a leg length is below 1.
    """
    n_walk, n_back, n_out = int(traj["n_walk"]), int(traj["n_back"]), int(traj["n_out"])
    if min(n_walk, n_back, n_out) < 1:
        raise ValueError("n_walk, n_back and n_out must all be >= 1")
    pol, steer = traj["policy"], dict(traj.get("steer") or {})
    turn_deg = float(pol["turn_deg"])
    n_spin = len(spin_actions(turn_deg))

    # begin_episode validates n_turn against the spin it expects; this episode spins twice
    # with no brake or hold, so hand it exactly one spin.
    session = begin_episode(env, seed, {**traj, "n_turn": n_spin})
    rng = session["rng"]
    policy = HopPolicy(
        rng,
        prob_forward=float(pol["prob_forward"]),
        action_repeat=int(pol["action_repeat"]),
        max_consec_fwd=int(pol["max_consec_fwd"]),
        turn_deg=session["turn_deg"],
    )
    for _ in range(n_walk - 1):
        step_episode(session, *policy.sample())

    walk_raw = np.asarray(session["raw"][:n_walk], dtype=np.float64)
    walk_xz = walk_raw[:, [0, 2]]
    # A walk that hopped against a tree has nothing worth revisiting. Checked before the return
    # legs are rolled; the retry loop treats it as any other abort.
    fwd_displacement = float(np.linalg.norm(walk_xz - walk_xz[0], axis=1).max())
    min_disp = float(traj.get("min_fwd_displacement", 0.0))
    if fwd_displacement < min_disp:
        raise EpisodeAborted(
            f"walk stuck: displacement {fwd_displacement:.2f} < {min_disp:.2f} blocks"
        )
    sign = int(traj.get("spin_sign", 0)) or int(rng.choice([-1, 1]))
    legs = {"walk": (0, n_walk)}
    glances = []

    def run(name, steps):
        start = len(session["frames"])
        for action, action_id in steps:
            step_episode(session, action, action_id)
        legs[name] = (start, len(session["frames"]))
        return start

    def steered(name, waypoints, n):
        p = SteerPolicy(waypoints, rng, turn_deg, **steer)
        start = len(session["frames"])
        for _ in range(n):
            step_episode(session, *p.sample(session["raw"][-1]))
        legs[name] = (start, len(session["frames"]))
        for t0, k, s in p.glances:
            # The policy's t-th sample produces the leg's t-th frame (0-based t0 = t - 1), so
            # the glance's first turn is frame start + t0; it spans turn, hold and turn back.
            a = start + t0
            glances.append([a, min(a + 2 * k + p.glance_hold, legs[name][1]), k, s])

    run("spin1", spin_actions(turn_deg, sign))
    steered("back", walk_xz[::-1], n_back)
    run("spin2", spin_actions(turn_deg, -sign))
    steered("out", walk_xz, n_out)

    frames, ids, poses = session["frames"], session["ids"], session["poses"]
    depths = session["depths"]
    assert len(frames) == n_walk + 2 * n_spin + n_back + n_out
    raw = np.asarray(session["raw"], dtype=np.float64)
    cov_back, med_back = _coverage(walk_xz, raw[slice(*legs["back"])][:, [0, 2]])
    cov_out, med_out = _coverage(walk_xz, raw[slice(*legs["out"])][:, [0, 2]])

    episode = {
        "rgb": np.asarray(frames, dtype=np.uint8),
        **({"depth": np.asarray(depths, dtype=np.float32)} if depths is not None else {}),
        "pose": np.asarray(poses, dtype=np.float64),
        "action_ids": np.asarray(ids, dtype=np.int64),
        "legs": legs,
        "glances": glances,
        "spin_sign": sign,
        "coverage_back": cov_back,
        "coverage_out": cov_out,
        "median_offset_back": med_back,
        "median_offset_out": med_out,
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

        # The walk is the reference set: "did the walk see this surface". Masked on the
        # float16 depth that ships, for the same reason finish_episode does.
        episode["seen_mask"] = forward_leg_seen_masks(
            _encode_depth(episode["depth"], depth_far()).astype(np.float32),
            episode["pose"],
            n_walk,
            fov_vertical_deg(),
            depth_far(),
            abs_tol=float(vis.get("abs_tol", 0.10)),
            rel_tol=float(vis.get("rel_tol", 0.02)),
            chunk_elems=int(vis.get("chunk_elems", 16_000_000)),
            device=vis.get("device"),
        )

    return episode

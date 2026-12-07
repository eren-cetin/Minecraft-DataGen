"""Build a Minecraft there-and-back retrieval dataset as WebDataset shards.

Each sample is one N/K/M episode from ``rollout.episode.rollout_episode``,
streamed as ``train-%06d.tar`` shards in the Memory Maze retrieval legs layout with the
Minecraft fields (see ``data.retrieval_webdataset``). Generation is parallel and
resumable via the shared sharded writer: any worker can build any shard, present
shards are skipped on rerun. Each pool process owns one long-lived Minecraft
instance reused across its shards and episodes.

Needs java 8 on PATH and a display (scripts/run_headless.sh wraps both)::

    xvfb-run -a .venv/bin/python -m minecraft_datagen.cli.build_retrieval n_samples=4

Configured with Hydra (configs/build_retrieval.yaml).
"""

import logging
import math
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..data.retrieval_webdataset import FIELD_SCHEMA, retrieval_sample_dict, write_sidecar
from ..data.webdataset_io import write_sharded_dataset
from ..rollout.episode import EpisodeAborted, rollout_episode

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "train-%06d.tar"

# One Minecraft instance per worker process, created lazily on the first episode
# and reused for the process lifetime (a launch costs minutes).
_ENV = None

# Seed stride between retry attempts of the same episode index, so a re-roll
# gets a genuinely different world/policy stream without colliding with the
# base_seed + i lattice of other indices.
_RETRY_STRIDE = 1_000_003


def _get_env(env_cfg):
    global _ENV
    if _ENV is None:
        import gym

        from ..env.spec import RetrievalExplore

        r = int(env_cfg["resolution"])
        radius = int(env_cfg.get("grid_radius", 0))
        spec = RetrievalExplore(
            resolution=(r, r),
            biomes=list(env_cfg["biomes"]),
            grid_radius=radius,
            canopy_up=int(env_cfg.get("canopy_up", 16)),
            height_radius=int(env_cfg.get("height_radius", 10)),
            height_span=int(env_cfg.get("height_span", 8)),
            include_depth=bool(env_cfg.get("include_depth", False)),
            keep_world=bool(env_cfg.get("keep_world", False)),
        )
        try:
            spec.register()
        except Exception:  # already in this process' gym registry
            pass

        log.info(
            "launching Minecraft instance (resolution %d, biomes %s, grid_radius %d,"
            " keep_world %s)",
            r,
            env_cfg["biomes"],
            radius,
            bool(env_cfg.get("keep_world", False)),
        )
        _ENV = gym.make(spec.name)
    return _ENV


def _close_env():
    global _ENV
    if _ENV is not None:
        try:
            _ENV.close()
        except Exception:
            pass

        _ENV = None


def _rollout_with_retries(ctx, i):
    """One valid episode for global index ``i``, re-rolling on death / bad retrace / crash."""
    max_retries = int(ctx["max_retries"])
    for attempt in range(max_retries + 1):
        seed = int(ctx["base_seed"]) + i + attempt * _RETRY_STRIDE
        try:
            ep = rollout_episode(_get_env(ctx["traj"]["env"]), seed, ctx["traj"])
        except EpisodeAborted as e:
            log.warning("episode %d attempt %d aborted: %s", i, attempt, e)
            continue
        except Exception as e:
            # Malmo instances do die (socket resets, client hangs); relaunch and retry.
            log.warning("episode %d attempt %d env failure (%s); restarting", i, attempt, e)
            _close_env()
            continue

        # Gate on the mean retrace error: the per-frame max routinely spikes to
        # ~1.5 blocks from the one tick of physics (gravity mid-hop) that runs
        # after each teleport, without the replay actually diverging. A hard cap
        # at 4x still catches true divergence (missed teleports).
        if ep["n_return"] and (
            ep["retrace_err_mean"] > float(ctx["max_retrace_err"])
            or ep["retrace_err"] > 4.0 * float(ctx["max_retrace_err"])
        ):
            log.warning(
                "episode %d attempt %d retrace mean %.3f / max %.3f (gate %.2f / %.2f); re-roll",
                i,
                attempt,
                ep["retrace_err_mean"],
                ep["retrace_err"],
                ctx["max_retrace_err"],
                4.0 * float(ctx["max_retrace_err"]),
            )
            continue

        if ep["fwd_displacement"] < float(ctx["min_fwd_displacement"]):
            log.warning(
                "episode %d attempt %d stuck (fwd displacement %.2f < %.2f); re-rolling",
                i,
                attempt,
                ep["fwd_displacement"],
                ctx["min_fwd_displacement"],
            )
            continue

        # LoopCraft's released test filter: the ground-plane path length over the first
        # walk_frames frames. Recorded on every episode; gated only when a cut is set.
        xz = ep["pose"][: min(int(ctx["walk_frames"]), int(ep["n_forward"])), [0, 2]]
        ep["walk_length"] = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())
        if ep["walk_length"] < float(ctx["min_walk_length"]):
            log.warning(
                "episode %d attempt %d walked %.2f < %.2f blocks over %d frames; re-rolling",
                i,
                attempt,
                ep["walk_length"],
                ctx["min_walk_length"],
                ctx["walk_frames"],
            )
            continue

        return ep

    raise RuntimeError(f"episode {i}: no valid rollout in {max_retries + 1} attempts")


def _build_retrieval_samples(indices, ctx):
    """Yield encoded sample dicts for the given global episode ``indices``.

    Runs inside a worker process (module-level for the ``spawn`` pool). Episode
    ``i`` seeds policy and world with ``base_seed + i``; note Minecraft worldgen
    is only as deterministic as the Malmo seed plumbing, so treat shard resume
    as completeness, not byte-stability.
    """
    for i in indices:
        ep = _rollout_with_retries(ctx, i)
        yield retrieval_sample_dict(
            f"{i:06d}",
            ep,
            ctx["params"],
            image_format=ctx["image_format"],
            image_hw=ctx["image_hw"],
            video_crf=ctx["video_crf"],
            store_depth=ctx["store_depth"],
        )


@hydra.main(version_base=None, config_path=_CONF, config_name="build_retrieval")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` there-and-back episodes as WebDataset shards."""
    OmegaConf.resolve(cfg)
    plain = OmegaConf.to_container(cfg, resolve=True)
    n_samples, sps = int(cfg.n_samples), int(cfg.samples_per_shard)

    traj_keys = (
        "n_forward",
        "n_turn",
        "n_return",
        "policy",
        "env",
        "turn_jump",
        "turn_sign",
        "frame_lag",
        "visibility",
        "init_action_id",
    )
    traj = {k: plain[k] for k in traj_keys}
    ctx = {
        "traj": traj,
        "base_seed": int(cfg.base_seed),
        "max_retries": int(cfg.max_retries),
        "max_retrace_err": float(cfg.max_retrace_err),
        "min_fwd_displacement": float(cfg.min_fwd_displacement),
        # LoopCraft's test filter, in blocks over the first walk_frames frames; 0 = off.
        "min_walk_length": float(cfg.get("min_walk_length", 0.0)),
        "walk_frames": int(cfg.get("walk_frames", 1024)),
        "image_format": str(cfg.image_format),
        "image_hw": None if cfg.image_hw is None else [int(v) for v in cfg.image_hw],
        "video_crf": int(cfg.video_crf),
        "store_depth": bool(cfg.store_depth),
        "params": traj,
    }
    n_shards = math.ceil(n_samples / sps)

    _, n_built, n_skipped, _ = write_sharded_dataset(
        local_dir=cfg.local_dir,
        basename=_BASENAME,
        n_samples=n_samples,
        samples_per_shard=sps,
        build_samples=_build_retrieval_samples,
        ctx=ctx,
        jobs=int(cfg.jobs),
        num_workers=int(cfg.num_workers),
        worker_id=int(cfg.worker_id),
        overwrite=bool(cfg.overwrite),
        verify=bool(cfg.verify),
    )
    _close_env()
    present = sum((Path(cfg.local_dir) / (_BASENAME % s)).exists() for s in range(n_shards))
    log.info(
        "retrieval shards: %d built, %d skipped; %d/%d present on disk",
        n_built,
        n_skipped,
        present,
        n_shards,
    )

    if int(cfg.worker_id) == 0:
        write_sidecar(
            cfg.local_dir,
            {
                "name": "minecraft-trajectory-reversal",
                "format": "webdataset",
                "n_samples": n_samples,
                "shards": [_BASENAME % s for s in range(n_shards)],
                "fields": FIELD_SCHEMA,
                "trajectory": traj,
                "reckoning": (
                    "ground-truth simulator poses "
                    "(see minecraft_datagen.data.retrieval_webdataset.planar_tracks)"
                ),
            },
        )
        log.info(
            "wrote dataset.json to %s (%d samples, %d shards)", cfg.local_dir, n_samples, n_shards
        )


if __name__ == "__main__":
    main()

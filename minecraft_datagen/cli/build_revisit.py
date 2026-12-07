"""Build a revisit-heavy Minecraft dataset in the flat per-episode layout SMART trains on.

Each sample is one walk | spin | back | spin | out episode from
``rollout.revisit.rollout_revisit_episode``, written as ``shard-%06d.tar`` shards in the same
flat layout as the converted TECO walks (see ``data.flat_webdataset``), so the same loader
reads it unchanged. Generation is parallel and resumable through the shared sharded writer;
the Minecraft instance, the retry gates and the seed lattice are those of ``build_retrieval``.

Needs java 8 on PATH and a display (scripts/run_headless.sh wraps both)::

    xvfb-run -a .venv/bin/python -m minecraft_datagen.cli.build_revisit n_samples=4

Configured with Hydra (configs/build_revisit.yaml).
"""

import logging
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..data.flat_webdataset import FIELD_SCHEMA, revisit_sample_dict
from ..data.retrieval_webdataset import write_sidecar
from ..data.webdataset_io import write_sharded_dataset
from ..rollout.episode import EpisodeAborted
from ..rollout.revisit import rollout_revisit_episode
from .build_retrieval import _RETRY_STRIDE, _close_env, _get_env

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "shard-%06d.tar"


def _rollout_with_retries(ctx, i):
    """One valid episode for global index ``i``, re-rolling on death / lost track / crash."""
    max_retries = int(ctx["max_retries"])
    for attempt in range(max_retries + 1):
        seed = int(ctx["base_seed"]) + i + attempt * _RETRY_STRIDE
        try:
            ep = rollout_revisit_episode(_get_env(ctx["traj"]["env"]), seed, ctx["traj"])
        except EpisodeAborted as e:
            log.warning("episode %d attempt %d aborted: %s", i, attempt, e)
            continue
        except Exception as e:
            log.warning("episode %d attempt %d env failure (%s); restarting", i, attempt, e)
            _close_env()
            continue

        # A back or out leg that lost the track (water, a trunk the steering clipped) has not
        # revisited it. Coverage = share of walk positions the leg passed within a block of.
        # (A stuck walk is aborted inside the rollout, before its return legs are rolled.)
        if min(ep["coverage_back"], ep["coverage_out"]) < float(ctx["min_coverage"]):
            log.warning(
                "episode %d attempt %d lost the track (coverage back %.2f / out %.2f < %.2f);"
                " re-rolling",
                i,
                attempt,
                ep["coverage_back"],
                ep["coverage_out"],
                ctx["min_coverage"],
            )
            continue

        return ep

    raise RuntimeError(f"episode {i}: no valid rollout in {max_retries + 1} attempts")


def _build_revisit_samples(indices, ctx):
    """Yield encoded sample dicts for the given global episode ``indices`` (worker process)."""
    for i in indices:
        ep = _rollout_with_retries(ctx, i)
        yield revisit_sample_dict(
            f"{i:06d}",
            ep,
            ctx["params"],
            store_depth=ctx["store_depth"],
            store_seen_mask=ctx["store_seen_mask"],
        )


@hydra.main(version_base=None, config_path=_CONF, config_name="build_revisit")
def main(cfg: DictConfig) -> None:
    """Generate ``n_samples`` revisit-heavy episodes as flat WebDataset shards."""
    OmegaConf.resolve(cfg)
    plain = OmegaConf.to_container(cfg, resolve=True)
    n_samples, sps = int(cfg.n_samples), int(cfg.samples_per_shard)

    traj_keys = (
        "n_walk",
        "n_back",
        "n_out",
        "spin_sign",
        "min_fwd_displacement",
        "policy",
        "steer",
        "env",
        "visibility",
    )
    traj = {k: plain[k] for k in traj_keys}
    ctx = {
        "traj": traj,
        "base_seed": int(cfg.base_seed),
        "max_retries": int(cfg.max_retries),
        "min_coverage": float(cfg.min_coverage),
        "store_depth": bool(cfg.store_depth),
        "store_seen_mask": bool(cfg.store_seen_mask),
        "params": traj,
    }
    n_shards = math.ceil(n_samples / sps)

    _, n_built, n_skipped, _ = write_sharded_dataset(
        local_dir=cfg.local_dir,
        basename=_BASENAME,
        n_samples=n_samples,
        samples_per_shard=sps,
        build_samples=_build_revisit_samples,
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
        "revisit shards: %d built, %d skipped; %d/%d present on disk",
        n_built,
        n_skipped,
        present,
        n_shards,
    )

    if int(cfg.worker_id) == 0:
        write_sidecar(
            cfg.local_dir,
            {
                "name": "minecraft-teco-revisit",
                "format": "webdataset",
                "n_samples": n_samples,
                "shards": [_BASENAME % s for s in range(n_shards)],
                "fields": FIELD_SCHEMA,
                "trajectory": traj,
                "reckoning": "ground-truth simulator poses, frame-0 rebased (planar_tracks)",
            },
        )
        log.info(
            "wrote dataset.json to %s (%d samples, %d shards)", cfg.local_dir, n_samples, n_shards
        )


if __name__ == "__main__":
    main()

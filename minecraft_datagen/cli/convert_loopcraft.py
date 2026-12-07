"""Convert the raw LoopCraft Minecraft dataset to sharded WebDataset.

Raw episodes (``train_videos/<chunk>/<episode>.mp4`` + ``.npy`` ground-truth pose) are
re-stored in the MemoryMaze-DataGen sharded ``.tar`` layout (``shard-%06d.tar`` +
``dataset.json``), one sample per episode, via the shared, parallel and resumable
:func:`data.webdataset_io.write_sharded_dataset`. Rerun the same command to resume
(present shards are skipped); ``num_workers``/``worker_id`` partition shards for a
SLURM array.

Unlike convert_teco this has no reckoning knobs: LoopCraft ships real poses, so there is
nothing to dead-reckon and no height to estimate from the video.

Configured with Hydra (configs/convert_loopcraft.yaml):

    uv run python -m minecraft_datagen.cli.convert_loopcraft \
        inputs='[/path/loopcraft/train_videos]' output_dir=out/train jobs=16
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..data.loopcraft_webdataset import (
    build_manifest,
    episode_sample_dict,
    field_schema,
    write_sidecar,
)
from ..data.webdataset_io import write_sharded_dataset

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_BASENAME = "shard-%06d.tar"


def _build_convert_samples(indices, ctx):
    """Yield encoded sample dicts for the given global episode ``indices``.

    Runs inside a worker process (module-level for the ``spawn`` pool); ``ctx``
    carries the manifest and the encoding knobs.
    """
    for i in indices:
        mp4, npy = ctx["manifest"][i]
        yield episode_sample_dict(
            f"{i:07d}",
            mp4,
            npy,
            image_hw=ctx["image_hw"],
            image_format=ctx["image_format"],
        )


@hydra.main(version_base=None, config_path=_CONF, config_name="convert_loopcraft")
def main(cfg: DictConfig) -> None:
    """Convert ``cfg.inputs`` raw dirs into a sharded WebDataset under ``cfg.output_dir``."""
    OmegaConf.resolve(cfg)
    image_hw = None if cfg.image_hw is None else [int(v) for v in cfg.image_hw]
    sps = int(cfg.samples_per_shard)
    worker_id, num_workers = int(cfg.worker_id), int(cfg.num_workers)

    # Pin the episode list on first run and reuse it. build_manifest lists what is on disk, and
    # reap_loopcraft_raw.py deletes episodes as their shard lands, so re-deriving it on a resume
    # returns a shorter list and shifts every global index -- shard s would then be rebuilt from
    # different episodes while the already-written shards keep the old numbering. The snapshot is
    # shared with the reaper so both agree on what index i means.
    snap = Path(cfg.output_dir) / ".manifest.tsv"
    if snap.is_file():
        manifest = [tuple(ln.split("\t")) for ln in snap.read_text().splitlines() if ln]
        log.info("reusing manifest snapshot %s (%d episodes)", snap, len(manifest))
    else:
        manifest = build_manifest([str(p) for p in cfg.inputs])
        if manifest:
            snap.parent.mkdir(parents=True, exist_ok=True)
            snap.write_text("\n".join(f"{m}\t{n}" for m, n in manifest) + "\n")
            log.info("wrote manifest snapshot %s (%d episodes)", snap, len(manifest))
    n_samples = len(manifest)
    if n_samples == 0:
        raise SystemExit(f"no mp4+npy episodes found under {list(cfg.inputs)}")

    ctx = {
        "manifest": manifest,
        "image_hw": image_hw,
        "image_format": str(cfg.image_format),
    }
    n_shards = math.ceil(n_samples / sps)
    log.info(
        "worker %d/%d: %d episodes -> %d shards @ %d/shard (image_hw=%s)",
        worker_id,
        num_workers,
        n_samples,
        n_shards,
        sps,
        image_hw,
    )

    _, n_built, n_skipped, n_written = write_sharded_dataset(
        local_dir=cfg.output_dir,
        basename=_BASENAME,
        n_samples=n_samples,
        samples_per_shard=sps,
        build_samples=_build_convert_samples,
        ctx=ctx,
        jobs=int(cfg.jobs),
        num_workers=num_workers,
        worker_id=worker_id,
        overwrite=bool(cfg.overwrite),
        verify=bool(cfg.verify),
    )
    log.info(
        "worker %d: built %d, skipped %d, wrote %d samples",
        worker_id,
        n_built,
        n_skipped,
        n_written,
    )

    if worker_id == 0:
        write_sidecar(
            cfg.output_dir,
            {
                "name": "loopcraft-webdataset",
                "format": "webdataset",
                "n_samples": n_samples,
                "shards": [_BASENAME % s for s in range(n_shards)],
                "fields": field_schema(image_hw, str(cfg.image_format)),
                "source": {
                    "repo": "charatan/loopcraft",
                    "dirs": sorted(str(p) for p in cfg.inputs),
                },
                "pose": "ground-truth (no dead reckoning)",
            },
        )
        log.info(
            "wrote dataset.json to %s (%d samples, %d shards)", cfg.output_dir, n_samples, n_shards
        )


if __name__ == "__main__":
    main()

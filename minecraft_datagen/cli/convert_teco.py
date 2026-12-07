"""Convert the raw TECO Minecraft dataset to sharded WebDataset.

Raw episodes (``<split>/<chunk>/<episode>.mp4`` + ``.npz`` actions) are re-stored in
the MemoryMaze-DataGen sharded ``.tar`` layout (``shard-%06d.tar`` + ``dataset.json``),
one sample per episode, via the shared, parallel and resumable
:func:`data.webdataset_io.write_sharded_dataset`. Rerun the same command to resume
(present shards are skipped); ``num_workers``/``worker_id`` partition shards for a
SLURM array.

Configured with Hydra (configs/convert_teco.yaml); run once per split:

    uv run mc-convert-teco inputs='[/path/to/minecraft/train]' output_dir=out/train jobs=16
    uv run mc-convert-teco inputs='[/path/to/minecraft/test]' output_dir=out/eval jobs=8
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from ..data.teco_webdataset import (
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
        mp4, npz = ctx["manifest"][i]
        yield episode_sample_dict(
            f"{i:07d}",
            mp4,
            npz,
            image_hw=ctx["image_hw"],
            turn_deg=ctx["turn_deg"],
            forward_step=ctx["forward_step"],
            height_from_video=ctx["height_from_video"],
            height_px_to_blocks=ctx["height_px_to_blocks"],
            height_highpass_frames=ctx["height_highpass_frames"],
            image_format=ctx["image_format"],
        )


@hydra.main(version_base=None, config_path=_CONF, config_name="convert_teco")
def main(cfg: DictConfig) -> None:
    """Convert ``cfg.inputs`` raw split dirs into a sharded WebDataset under ``cfg.output_dir``."""
    OmegaConf.resolve(cfg)
    image_hw = None if cfg.image_hw is None else [int(v) for v in cfg.image_hw]
    sps = int(cfg.samples_per_shard)
    worker_id, num_workers = int(cfg.worker_id), int(cfg.num_workers)

    manifest = build_manifest([str(p) for p in cfg.inputs])
    n_samples = len(manifest)
    if n_samples == 0:
        raise SystemExit(f"no mp4+npz episodes found under {list(cfg.inputs)}")

    ctx = {
        "manifest": manifest,
        "image_hw": image_hw,
        "turn_deg": float(cfg.turn_deg),
        "forward_step": float(cfg.forward_step),
        "height_from_video": bool(cfg.height_from_video),
        "height_px_to_blocks": float(cfg.height_px_to_blocks),
        "height_highpass_frames": int(cfg.height_highpass_frames),
        "image_format": str(cfg.image_format),
    }
    n_shards = math.ceil(n_samples / sps)
    log.info(
        "worker %d/%d: %d episodes -> %d shards @ %d/shard (image_hw=%s)",
        worker_id, num_workers, n_samples, n_shards, sps, image_hw,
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
    log.info("worker %d: built %d, skipped %d, wrote %d samples",
             worker_id, n_built, n_skipped, n_written)

    if worker_id == 0:
        write_sidecar(cfg.output_dir, {
            "name": "minecraft-teco-webdataset",
            "format": "webdataset",
            "n_samples": n_samples,
            "shards": [_BASENAME % s for s in range(n_shards)],
            "fields": field_schema(image_hw, str(cfg.image_format)),
            "source": {"dirs": sorted(str(p) for p in cfg.inputs)},
            "reckoning": {"turn_deg": float(cfg.turn_deg), "forward_step": float(cfg.forward_step)},
        })
        log.info("wrote dataset.json to %s (%d samples, %d shards)",
                 cfg.output_dir, n_samples, n_shards)


if __name__ == "__main__":
    main()

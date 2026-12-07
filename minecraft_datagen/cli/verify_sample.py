"""Render RGB + Plucker-ray visualization videos from converted WebDataset shards.

Pose/video alignment check: for each sample, build c2w from the stored
``agent_pos``/``agent_dir`` (frame-0 normalized) and normalized intrinsics from the
configured FoV, compute per-pixel Plucker maps at the image resolution, and write
``sample_<key>.mp4`` with frames laid out ``[RGB | moment | direction]`` side by side.
If poses and video are aligned, the direction map's hue field pans exactly with the
camera's turns (and only then), while the moment heatmap evolves only under
translation (it is all-zero while the camera sits at the frame-0 origin).

    uv run mc-verify-sample dataset_dir=/path/to/converted/train num_samples=4
"""

from __future__ import annotations

import io
import logging
import tarfile
import tempfile
from pathlib import Path

import hydra
import imageio.v3 as iio
import numpy as np
from omegaconf import DictConfig

from ..render.plucker import (
    agent_pose_to_c2w,
    build_intrinsics,
    compute_plucker_maps,
    plucker_to_flow_vis,
)

log = logging.getLogger(__name__)

_CONF = str(Path(__file__).resolve().parents[2] / "configs")

_POSE_FIELDS = ("agent_pos.npy", "agent_dir.npy")


def _load_frames(bufs) -> np.ndarray | None:
    """(T, H, W, 3) uint8 video from ``image.npy`` or the verbatim ``mp4`` member."""
    if "image.npy" in bufs:
        return np.load(io.BytesIO(bufs["image.npy"]))
    if "mp4" in bufs:
        # imageio's FFMPEG plugin wants a real file; the temp copy is tiny (~1 MB).
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(bufs["mp4"])
            f.flush()
            return np.stack(list(iio.imiter(f.name, plugin="FFMPEG")))
    return None


def iter_episode_samples(dataset_dir):
    """Yield ``(key, {field: bytes})`` per sample from ``shard-*.tar``, in shard order.

    A sample's members are contiguous in the tar (ShardWriter groups them), so plain
    prefix-grouping streams without loading a whole shard.
    """
    for shard in sorted(Path(dataset_dir).glob("shard-*.tar")):
        with tarfile.open(shard) as tf:
            key, bufs = None, {}
            for mem in tf:
                if not mem.isfile():
                    continue
                k, _, field = mem.name.partition(".")
                if k != key:
                    if key is not None:
                        yield key, bufs
                    key, bufs = k, {}
                bufs[field] = tf.extractfile(mem).read()
            if key is not None:
                yield key, bufs


@hydra.main(version_base=None, config_path=_CONF, config_name="verify_sample")
def main(cfg: DictConfig) -> None:
    """Write ``sample_<key>.mp4`` alignment videos for the first ``num_samples`` episodes."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fov = float(cfg.fov_vertical_deg)
    eye_h = float(cfg.eye_height)

    rendered = 0
    for key, bufs in iter_episode_samples(cfg.dataset_dir):
        if rendered >= int(cfg.num_samples):
            break
        image = _load_frames(bufs)  # (T, H, W, 3) uint8
        missing = [f for f in _POSE_FIELDS if f not in bufs]
        if image is None:
            missing.append("video (image.npy or mp4)")
        if missing:
            log.warning("sample %s: missing %s; skipped", key, missing)
            continue

        pos = np.load(io.BytesIO(bufs["agent_pos.npy"]))  # (T, 2) or (T, 3) f32
        head = np.load(io.BytesIO(bufs["agent_dir.npy"]))  # (T, 2) f32
        T, H, W = image.shape[:3]

        # (T, 3) positions carry the height delta in column 2 (c2w builder auto-detects).
        c2w = agent_pose_to_c2w(pos, head, eye_h)
        plucker = compute_plucker_maps(build_intrinsics(T, H, W, fov), c2w, H, W)

        frames = []
        for t in range(T):
            moment, direction = plucker_to_flow_vis(plucker[t].numpy())
            frames.append(
                np.concatenate(
                    [
                        image[t],
                        (moment.clip(0, 1) * 255).astype(np.uint8),
                        (direction.clip(0, 1) * 255).astype(np.uint8),
                    ],
                    axis=1,
                )
            )

        out_path = out_dir / f"sample_{key}.mp4"
        iio.imwrite(
            out_path, np.stack(frames), fps=int(cfg.fps), codec="libx264", macro_block_size=1
        )
        log.info("wrote %s (T=%d, %dx%d, fov=%.1f)", out_path, T, H, W, fov)
        rendered += 1

    if rendered == 0:
        raise SystemExit(f"no renderable samples found under {cfg.dataset_dir}")


if __name__ == "__main__":
    main()

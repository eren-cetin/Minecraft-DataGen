"""Write per-episode figures of a walk split into context and continuation.

Configured with Hydra (configs/render_views.yaml). For every episode that carries its world
save, writes ``orbit_<key>.png`` -- the world ray-marched from a fixed elevated viewpoint
with the walk drawn on it -- and ``topdown_<key>.svg``, the map from the same save. The walk
is split at ``context_frames``: the frames a model was shown, then everything after, each in
its own colour in both figures. The batch counterpart of pinning a view in ``mc-orbit-ui``.

    mc-render-views dataset=datasets/loopcraft-wds/manual context_frames=256
"""

import logging
import re
import tempfile
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from ..env.world_save import unpack
from ..render import voxel
from ..visualization import iter_episodes, topdown_svg
from ..visualization.episodes import LEGS
from ..world import attach_rasters, read_volume

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)


def scene_id(key: str, index: int) -> int:
    """The episode's scene number: the digits its key ends with, else its position.

    Sample keys are global across the dataset (``train-000007-000063`` is episode 63), so
    the number in the key is the episode's identity and survives rendering a subset.
    """
    match = re.search(r"(\d+)$", key)
    return int(match.group(1)) if match else index


def split_walk(episode: dict, cut: int) -> tuple:
    """The walk's poses in frame order, and its ``context`` / ``continuation`` legs.

    The legs of the shard are concatenated first, so a there-and-back episode splits on the
    flat frame axis like a walk-only one. The continuation starts at ``cut - 1`` so its
    stroke joins the context's; a cut at or past the end leaves the whole walk as context.
    """
    poses = np.concatenate(
        [np.asarray(episode[leg]["pose_raw"]) for leg in LEGS if episode.get(leg)]
    )
    cut = int(np.clip(cut, 1, len(poses)))
    legs = {"context": poses[:cut]}
    if cut < len(poses):
        legs["continuation"] = poses[cut - 1 :]

    return poses, legs


def _box(poses, margin: int, below: int, above: int) -> tuple:
    """The world box to load around a walk."""
    lo = np.floor(poses[:, :3].min(0)).astype(int)
    hi = np.ceil(poses[:, :3].max(0)).astype(int)
    return (
        (int(lo[0]) - margin, max(int(lo[1]) - below, 0), int(lo[2]) - margin),
        (int(hi[0]) + margin, min(int(hi[1]) + above, 255), int(hi[2]) + margin),
    )


def _map_crop(ids, lo, poses, margin: int):
    """The sub-volume the map covers: the walk plus ``margin`` blocks, at full height."""
    lo_arr = np.asarray(lo, dtype=np.int64)
    want_lo = np.floor(poses[:, :3].min(0)).astype(np.int64) - margin
    want_hi = np.ceil(poses[:, :3].max(0)).astype(np.int64) + margin
    start = np.clip(want_lo - lo_arr, 0, np.asarray(ids.shape) - 1)
    stop = np.clip(want_hi - lo_arr + 1, 1, np.asarray(ids.shape))
    cropped = ids[start[0] : stop[0], :, start[2] : stop[2]]
    return cropped, (int(lo_arr[0] + start[0]), int(lo_arr[1]), int(lo_arr[2] + start[2]))


def _pose(cfg: DictConfig, poses) -> voxel.OrbitPose:
    """The configured viewpoint, fitted to the walk unless a distance is given."""
    pad = float(cfg.frame_margin)
    fitted = voxel.default_pose(
        poses[:, :3].min(0) - pad, poses[:, :3].max(0) + pad, float(cfg.view.fovy)
    )
    return fitted._replace(
        azimuth=float(cfg.view.azimuth),
        elevation=float(cfg.view.elevation),
        distance=float(cfg.view.distance) or fitted.distance,
    )


@hydra.main(version_base=None, config_path=_CONF, config_name="render_views")
def main(cfg: DictConfig) -> None:
    """Write the orbit PNG and the top-down SVG for each episode of a dataset."""
    from PIL import Image

    dataset = Path(to_absolute_path(cfg.dataset))
    out_dir = Path(to_absolute_path(cfg.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    cut, px = int(cfg.context_frames), int(cfg.px)

    written = skipped = 0
    for index, episode in enumerate(
        iter_episodes(dataset, limit=int(cfg.n_samples) or None, world=True)
    ):
        if not episode.get("world"):
            log.warning(
                "%s carries no world save; skipped (collect with env.keep_world)", episode["key"]
            )
            skipped += 1
            continue

        poses, legs = split_walk(episode, cut)
        lo, hi = _box(poses, int(cfg.margin), int(cfg.below), int(cfg.above))
        # read_volume works off files, so the tar is unpacked for the length of the read only.
        with tempfile.TemporaryDirectory(prefix="mc-views-") as tmp:
            world_dir = unpack(episode["world"], Path(tmp) / "world")
            ids, meta = read_volume(world_dir, lo, hi)
            sky = voxel.SKY_RGB
            if cfg.sky:
                from ..data.retrieval_webdataset import render_distance_chunks
                from ..render.sky import sky_from_world

                sky = sky_from_world(world_dir, render_distance_chunks())

        # One directory per episode, or one flat directory with the key in every filename.
        if cfg.scene_dirs:
            dest = out_dir / "scene_{:03d}".format(scene_id(episode["key"], index))
            dest.mkdir(parents=True, exist_ok=True)
            orbit, topdown = dest / "orbit.png", dest / "topdown.svg"
        else:
            stem = episode["key"].replace("/", "_")
            orbit = out_dir / "orbit_{}.png".format(stem)
            topdown = out_dir / "topdown_{}.svg".format(stem)

        world = voxel.VoxelWorld(ids, meta, lo=lo)
        overlays = [
            voxel.trajectory_overlay(
                pts, voxel.leg_color(name), width=float(cfg.line_width), eye_height=1.0
            )
            for name, pts in legs.items()
        ]
        rgb, _ = voxel.render(
            world,
            _pose(cfg, poses),
            px,
            px,
            overlays=[o for o in overlays if o is not None],
            sky=sky,
            vegetation=bool(cfg.vegetation),
        )
        Image.fromarray(rgb).save(orbit)

        # The map is drawn from the same save, cropped to the walk, with the split legs in
        # place of the shard's own.
        map_ids, map_lo = _map_crop(ids, lo, poses, int(cfg.map_margin))
        attach_rasters(episode, map_ids, map_lo)
        for name, pts in legs.items():
            episode[name] = {"pose_raw": pts}

        n = len(poses)
        labels = {
            "context": "context (0-{})".format(len(legs["context"]) - 1),
            "continuation": "continuation ({}-{})".format(cut, n - 1),
        }
        svg = topdown_svg(
            episode,
            cell=int(cfg.topdown_cell),
            legs=tuple(legs),
            line_width=float(cfg.topdown_line_width),
            legend=True,
            labels=labels,
        )
        topdown.write_text(svg)
        log.info(
            "wrote %s and %s\t(%d frames, split at %d, world %s)",
            orbit.relative_to(out_dir),
            topdown.relative_to(out_dir),
            n,
            cut,
            "x".join(str(d) for d in world.dims),
        )
        written += 1

    if written == 0:
        raise SystemExit(
            "no episode with a world save under {} ({} without one)".format(dataset, skipped)
        )


if __name__ == "__main__":
    main()

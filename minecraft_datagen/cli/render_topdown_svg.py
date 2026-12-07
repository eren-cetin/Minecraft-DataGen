"""Write top-down SVG figures for episodes of a built retrieval dataset.

Configured with Hydra (configs/render_topdown_svg.yaml). Reads the absolute pose track
and, when the episode carries one, the surface-block raster straight out of the shards --
no env, and the leg videos are only decoded when frames are asked for -- and writes one
``topdown_<key>.svg`` per episode. An episode that ships its world save instead of grid
rasters gets its map derived from the save.

    mc-render-svg dataset=/path/to/retrieval_dataset n_samples=4
"""

import logging
import tempfile
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from ..visualization import iter_episodes, sample_indices, topdown_svg, write_frames
from ..visualization.episodes import LEGS

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
log = logging.getLogger(__name__)

# Blocks read below and above the walk's altitude range, as mc-orbit-ui loads them: enough to
# reach the ground under a hilltop walk and the canopy over a valley one.
_BELOW, _ABOVE = 14, 30


def _world_rasters(episode: dict, margin: int) -> None:
    """Derive the terrain rasters from the episode's world save, in place.

    Reads the columns under the walk plus ``margin`` blocks around it, which is the window
    the figure draws, and attaches ``surface_block`` / ``canopy_block`` /
    ``surface_height`` the way a grid-captured shard would carry them.
    """
    from ..env.world_save import unpack
    from ..world import attach_rasters, read_volume

    pts = np.concatenate([np.asarray(episode[leg]["pose_raw"]) for leg in LEGS if episode.get(leg)])
    lo = np.floor(pts[:, :3].min(0)).astype(int)
    hi = np.ceil(pts[:, :3].max(0)).astype(int)
    lo = (int(lo[0]) - margin, max(int(lo[1]) - _BELOW, 0), int(lo[2]) - margin)
    hi = (int(hi[0]) + margin, min(int(hi[1]) + _ABOVE, 255), int(hi[2]) + margin)

    # read_volume works off files, so the tar is unpacked for the length of the read only.
    with tempfile.TemporaryDirectory(prefix="mc-topdown-") as tmp:
        ids, _ = read_volume(unpack(episode["world"], Path(tmp) / "world"), lo, hi)

    attach_rasters(episode, ids, lo)


@hydra.main(version_base=None, config_path=_CONF, config_name="render_topdown_svg")
def main(cfg: DictConfig) -> None:
    """Write a top-down SVG for the first ``n_samples`` episodes of a dataset."""
    dataset = Path(to_absolute_path(cfg.dataset))
    out_dir = Path(to_absolute_path(cfg.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    legs = list(cfg.legs)
    stride = int(cfg.frame_stride)
    world = bool(cfg.world)

    written = 0
    for episode in iter_episodes(dataset, limit=int(cfg.n_samples), frames=stride > 0, world=world):
        if world and episode.get("world"):
            _world_rasters(episode, int(cfg.map_margin))

        # One source of truth for the sampled frames: the same indices mark the map and
        # name the PNGs, so the 4th disc along a leg is that leg's 4th file.
        samples = sample_indices(episode, legs, stride)
        svg = topdown_svg(
            episode,
            cell=int(cfg.cell_px),
            legs=legs,
            line_width=float(cfg.line_width),
            terrain_opacity=float(cfg.terrain_opacity),
            legend=bool(cfg.legend),
            samples=samples,
        )
        out = out_dir / "topdown_{}.svg".format(episode["key"])
        out.write_text(svg)
        has_terrain = "surface_block" in episode
        log.info(
            "wrote %s\t(seed %s, terrain %s)",
            out,
            episode["meta"].get("seed"),
            "yes" if has_terrain else "no",
        )
        written += 1

        if samples:
            frame_dir = out_dir / "pov_{}".format(episode["key"])
            paths = write_frames(episode, frame_dir, samples, size=int(cfg.frame_px))
            log.info(
                "wrote %d first-person frame(s) to %s\t(every %d frames)",
                len(paths),
                frame_dir,
                stride,
            )

    if written == 0:
        raise SystemExit("no episodes found under {}".format(dataset))


if __name__ == "__main__":
    main()

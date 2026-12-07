"""Read retrieval episodes straight out of the built ``.tar`` shards.

Leg videos stay in the tar unless frames are asked for. Fields are those in
:data:`minecraft_datagen.data.retrieval_webdataset.FIELD_SCHEMA`.

Maps are drawn from ``pose_raw``, never ``agent_pos``: the latter is rotated into a
per-episode frame by the spawn yaw and cannot be joined to world-space terrain.
``pose_raw[:, [0, 2]]`` is world ``(x, z)``, which the rasters are keyed to.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

LEGS = ("fwd", "turn", "bwd")
_POSE_FIELDS = ("pose_raw", "agent_dir")
# Either may carry the frames, depending on the builder's image_format.
_FRAME_FIELDS = ("mp4", "image.npy")
# Absent from shards built without visibility.enabled, so it is fetched only with the frames.
_MASK_FIELD = "seen_mask.npy"
_SHARED = ("json", "surface_block.npy", "canopy_block.npy", "surface_height.npy")
# The world save. Megabytes rather than kilobytes, so like the leg videos it is
# opt-in: only the 3-D viewer needs it, and the top-down figures never do.
_WORLD_FIELD = "world.tar"


def shard_paths(dataset, pattern: str = "train-*.tar") -> list:
    """Shard paths for ``dataset``, which may be a shard directory or a single tar."""
    path = Path(dataset)
    return sorted(path.glob(pattern)) if path.is_dir() else [path]


def _wanted(frames: bool, world: bool = False) -> frozenset:
    """Member names to extract; the leg videos are opt-in because they dominate size."""
    want = set(_SHARED)
    if world:
        want.add(_WORLD_FIELD)

    for leg in LEGS:
        want.update("{}.{}.npy".format(leg, f) for f in _POSE_FIELDS)
        if frames:
            want.update("{}.{}".format(leg, f) for f in _FRAME_FIELDS)
            want.add("{}.{}".format(leg, _MASK_FIELD))

    return frozenset(want)


def _episode(key: str, bufs: dict) -> dict:
    """Assemble one episode dict from its raw member buffers."""
    episode = {"key": key, "meta": json.loads(bufs["json"])}

    # Raw bytes; minecraft_datagen.world unpacks it only when something asks to render.
    if _WORLD_FIELD in bufs:
        episode["world"] = bufs[_WORLD_FIELD]

    # Terrain rasters are optional; each is loaded only if present.
    for field, key in (
        ("surface_block.npy", "surface_block"),
        ("canopy_block.npy", "canopy_block"),
        ("surface_height.npy", "surface_height"),
    ):
        if field in bufs:
            episode[key] = np.load(io.BytesIO(bufs[field]))

    for leg in LEGS:
        got = {}
        for f in _POSE_FIELDS:
            name = "{}.{}.npy".format(leg, f)
            if name in bufs:
                got[f] = np.load(io.BytesIO(bufs[name]))
        # Video is handed on as raw bytes; only visualization.frames decodes it.
        for f in _FRAME_FIELDS:
            name = "{}.{}".format(leg, f)
            if name in bufs:
                got["video"] = (f, bufs[name])
        name = "{}.{}".format(leg, _MASK_FIELD)
        if name in bufs:
            got["seen_mask"] = np.load(io.BytesIO(bufs[name]))
        episode[leg] = got

    return episode


def iter_episodes(
    dataset, limit=None, pattern: str = "train-*.tar", frames: bool = False, world: bool = False
):
    """Yield episode dicts in shard order.

    Each dict is ``{key, meta, fwd, turn, bwd}`` plus any terrain rasters the shard carries
    and ``world`` when requested; every leg is a nested ``{pose_raw, agent_dir}``, with
    ``video`` and ``seen_mask`` too when ``frames``. Keys are prefixed with the shard stem,
    since WebDataset numbers samples per shard and the bare key repeats across them.

    Args:
        dataset: Shard directory, or a single ``.tar``.
        limit: Stop after this many episodes; ``None`` reads them all.
        pattern: Shard glob used when ``dataset`` is a directory.
        frames: Also carry the leg videos out, for first-person PNG sampling.
        world: Also carry the world save out, for 3-D rendering. Several MB per episode.
    """
    wanted = _wanted(frames, world)
    n = 0
    for shard in shard_paths(dataset, pattern):
        with tarfile.open(shard) as tf:
            key, bufs = None, {}
            # A sample's members are contiguous in the tar (ShardWriter groups them),
            # so prefix-grouping streams a shard without holding it in memory.
            for mem in tf:
                if not mem.isfile():
                    continue
                k, _, field = mem.name.partition(".")
                if k != key:
                    if key is not None:
                        yield _episode("{}-{}".format(shard.stem, key), bufs)
                        n += 1
                        if limit is not None and n >= limit:
                            return
                    key, bufs = k, {}
                if field in wanted:
                    bufs[field] = tf.extractfile(mem).read()

            if key is not None:
                yield _episode("{}-{}".format(shard.stem, key), bufs)
                n += 1
                if limit is not None and n >= limit:
                    return

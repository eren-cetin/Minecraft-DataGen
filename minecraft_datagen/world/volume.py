"""Cut an arbitrary world-space box out of a saved world.

The renderer wants one dense array over the region an episode walked through, not a bag of
chunks. This joins the chunk grid to world coordinates and copies out the overlap.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .anvil import SECTION, chunk_sections, iter_chunks, region_name
from .nbt import parse_compressed

log = logging.getLogger(__name__)

AIR = 0


def read_volume(world_dir, lo, hi):
    """Read the inclusive world box ``lo..hi`` as dense block arrays.

    Args:
        world_dir: A world save directory (the one containing ``region/``).
        lo: ``(x, y, z)`` minimum world corner, inclusive.
        hi: ``(x, y, z)`` maximum world corner, inclusive.

    Returns:
        ``(ids, meta)``, both shaped ``(nx, ny, nz)`` and indexed ``[x, y, z]`` in world
        order. Anything ungenerated or outside the build height reads as air, which is what
        the game would render there anyway.

    Raises:
        FileNotFoundError: If ``world_dir`` has no ``region/`` directory.
    """
    world_dir = Path(world_dir)
    region_dir = world_dir / "region"
    if not region_dir.is_dir():
        raise FileNotFoundError("no region/ directory under {}".format(world_dir))

    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    if np.any(hi < lo):
        raise ValueError("empty box: lo={} hi={}".format(tuple(lo), tuple(hi)))

    dims = tuple(int(n) for n in (hi - lo + 1))
    ids = np.zeros(dims, dtype=np.uint16)
    meta = np.zeros(dims, dtype=np.uint8)

    # Group the chunks we need by the region file holding them, so each file is read once.
    wanted = {}
    for cx in range(int(lo[0]) >> 4, (int(hi[0]) >> 4) + 1):
        for cz in range(int(lo[2]) >> 4, (int(hi[2]) >> 4) + 1):
            wanted.setdefault(region_name(cx, cz), set()).add((cx, cz))

    sy_lo, sy_hi = int(lo[1]) >> 4, int(hi[1]) >> 4
    n_chunks = 0
    for name, chunks in sorted(wanted.items()):
        path = region_dir / name
        if not path.exists():
            continue  # that region was never generated

        for cx, cz, level in iter_chunks(path):
            if (cx, cz) not in chunks:
                continue

            n_chunks += 1
            for sy, (sec_ids, sec_meta) in chunk_sections(level).items():
                if not (sy_lo <= sy <= sy_hi):
                    continue

                src, dst = _overlap(lo, hi, cx, cz, sy)
                if src is None:
                    continue

                # Sections are [y, z, x]; the volume is [x, y, z].
                ids[dst] = sec_ids[src].transpose(2, 0, 1)
                meta[dst] = sec_meta[src].transpose(2, 0, 1)

    log.debug("read %s box from %d chunks under %s", dims, n_chunks, world_dir)
    return ids, meta


def _overlap(lo, hi, cx, cz, sy):
    """Matching source and destination slices for one section, or ``(None, None)``."""
    starts = (cx * SECTION, sy * SECTION, cz * SECTION)
    src, dst = [], []
    for axis, start in enumerate(starts):
        a = max(int(lo[axis]), start)
        b = min(int(hi[axis]), start + SECTION - 1)
        if b < a:
            return None, None

        src.append(slice(a - start, b - start + 1))
        dst.append(slice(a - int(lo[axis]), b - int(lo[axis]) + 1))

    # src is indexed [y, z, x]; dst is indexed [x, y, z].
    return (src[1], src[2], src[0]), (dst[0], dst[1], dst[2])


def level_info(world_dir) -> dict:
    """Worldgen provenance from ``level.dat``.

    Args:
        world_dir: A world save directory.

    Returns:
        ``{seed, generator_name, generator_options, spawn}``. This is what proves a captured
        world is the one an episode ran in -- ``seed`` should match the episode's seed.

    Raises:
        FileNotFoundError: If the save has no ``level.dat``.
    """
    path = Path(world_dir) / "level.dat"
    _, root = parse_compressed(path.read_bytes())
    data = root.get("Data", {})
    return {
        "seed": int(data.get("RandomSeed", 0)),
        "generator_name": data.get("generatorName", ""),
        "generator_options": data.get("generatorOptions", ""),
        "spawn": (
            int(data.get("SpawnX", 0)),
            int(data.get("SpawnY", 0)),
            int(data.get("SpawnZ", 0)),
        ),
    }

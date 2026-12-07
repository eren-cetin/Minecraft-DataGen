"""Top-down rasters derived from a captured world volume.

The collector can capture terrain as agent-relative grids (``env.grid_radius``), fused by
:mod:`minecraft_datagen.rollout.surface`. Those cost step time, only cover a band around the
walk, and report ``state.getBlock()`` -- so every wood species comes back as ``log``.

A captured world save has none of those limits: it is the finished world, so the same rasters
fall out of a column-wise scan for free and with full variant fidelity. This produces them in
exactly the shape :func:`minecraft_datagen.visualization.topdown_svg.topdown_svg` expects, so
an episode with a world always has a proper map even when it was collected with
``grid_radius: 0``.
"""

from __future__ import annotations

import logging

import numpy as np

from ..env.blocks import CLASS_RGB, UNOBSERVED, block_class, block_rgb

log = logging.getLogger(__name__)

# Blocks that sit on the ground rather than being it. The surface layer scans past these so
# the map shows what a walker stands on; the canopy layer keeps them. Listed by name because
# `BLOCK_CLASS` groups the grass block (the ground) with plants.
_OVERGROWTH = frozenset(
    {
        "leaves",
        "leaves2",
        "vine",
        "tallgrass",
        "deadbush",
        "double_plant",
        "yellow_flower",
        "red_flower",
        "brown_mushroom",
        "red_mushroom",
        "waterlily",
        "snow_layer",
        "reeds",
    }
)


def _top_indices(solid):
    """Highest solid ``y`` per column, and whether the column has any.

    Args:
        solid: ``(nx, ny, nz)`` boolean.

    Returns:
        ``(index, found)``, both ``(nx, nz)``.
    """
    # argmax on the reversed axis finds the last True, which is the topmost block.
    flipped = solid[:, ::-1, :]
    from_top = flipped.argmax(axis=1)
    found = flipped.any(axis=1)
    return solid.shape[1] - 1 - from_top, found


def surface_rasters(ids, lo, names_by_id=None) -> dict:
    """Top-down block and height rasters for one world volume.

    Args:
        ids: ``(nx, ny, nz)`` block ids indexed ``[x, y, z]``, as
            :func:`minecraft_datagen.world.read_volume` returns.
        lo: World coordinate of voxel ``[0, 0, 0]``.
        names_by_id: Registry name per numeric block id; defaults to Malmo's own table.

    Returns:
        ``{surface_block, canopy_block, surface_height, surface}`` where the three rasters
        are indexed ``[row, col]`` with ``x = origin_x + col`` and ``z = origin_z + row``
        -- the join back to ``pose_raw`` -- and ``surface`` is the metadata block
        ``topdown_svg`` reads its palette out of.
    """
    if names_by_id is None:
        from ..render.atlas import block_names

        names_by_id = block_names()

    ids = np.asarray(ids)
    solid = ids > 0

    # Per-column tops: the canopy layer takes the highest block of any kind, the surface
    # layer the highest that is not leaves or undergrowth.
    canopy_y, canopy_found = _top_indices(solid)

    present = np.unique(ids[solid]) if solid.any() else np.array([], dtype=ids.dtype)
    overgrowth_ids = {int(b) for b in present if _name(names_by_id, int(b)) in _OVERGROWTH}
    ground = solid & ~np.isin(ids, list(overgrowth_ids)) if overgrowth_ids else solid
    surface_y, surface_found = _top_indices(ground)

    # One palette per episode, indexed from 1: 0 stays "unobserved", matching the grid
    # pipeline's convention so both kinds of map read through the same code.
    order = [int(b) for b in present]
    names = ["unobserved"] + [_name(names_by_id, b) for b in order]
    lookup = np.zeros(int(ids.max()) + 1 if ids.size and ids.max() > 0 else 1, dtype=np.uint8)
    for local, block in enumerate(order, start=1):
        if local > 255:
            # uint8 rasters, like the grid pipeline's; a world with more than 255 distinct
            # blocks would need a wider dtype through topdown_svg as well.
            log.warning("more than 255 distinct blocks; the palette is truncated")
            break

        lookup[block] = local

    def raster(top_y, found):
        picked = np.take_along_axis(ids, top_y[:, None, :], axis=1)[:, 0, :]
        out = np.where(found, lookup[np.clip(picked, 0, len(lookup) - 1)], UNOBSERVED)
        # [x, z] -> [row=z, col=x], the orientation the figures and the shards use.
        return out.astype(np.uint8).T

    from ..env.blocks import NO_HEIGHT

    height = np.where(surface_found, surface_y + int(lo[1]), NO_HEIGHT).astype(np.int16).T
    classes = ["unknown"] + [block_class(n) for n in names[1:]]
    return {
        "surface_block": raster(surface_y, surface_found),
        "canopy_block": raster(canopy_y, canopy_found),
        "surface_height": height,
        "surface": {
            "origin_xz": [int(lo[0]), int(lo[2])],
            "shape": [int(ids.shape[2]), int(ids.shape[0])],
            "names": names,
            "rgb": [[0, 0, 0]] + [list(block_rgb(n)) for n in names[1:]],
            "classes": classes,
            "class_rgb": {k: list(v) for k, v in CLASS_RGB.items()},
            "source": "world_save",
            "coverage": round(float(canopy_found.mean()), 4),
        },
    }


def _name(names_by_id, block_id: int) -> str:
    """Registry name for a numeric block id, or a readable placeholder."""
    if 0 <= block_id < len(names_by_id) and names_by_id[block_id]:
        return names_by_id[block_id]

    return "block_{}".format(block_id)


def attach_rasters(episode: dict, ids, lo, prefer_world: bool = True) -> dict:
    """Add world-derived rasters to an episode dict.

    World-save rasters replace grid-captured ones by default: they are complete, exact and
    keep block metadata. The grids remain in the shard; only the figure changes.

    Args:
        episode: A viz episode dict, mutated in place.
        ids: The world volume, as :func:`minecraft_datagen.world.read_volume` returns.
        lo: World coordinate of voxel ``[0, 0, 0]``.
        prefer_world: Set False to keep grid-captured rasters when the episode has them.
    """
    if episode.get("surface_block") is not None and not prefer_world:
        return episode

    rasters = surface_rasters(ids, lo)
    episode["surface_block"] = rasters["surface_block"]
    episode["canopy_block"] = rasters["canopy_block"]
    episode["surface_height"] = rasters["surface_height"]
    episode.setdefault("meta", {})["surface"] = rasters["surface"]
    return episode

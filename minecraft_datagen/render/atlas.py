"""Resolve Minecraft block ids to face textures, and pack those into an atlas.

The 1.11.2 client jar sits inside the MineRL install and carries everything needed to draw
a block properly: 436 16x16 textures, 831 models saying which texture goes on which face,
361 blockstates mapping a block to its models, and the two colormaps that tint grass and
foliage per biome. This reads them.

Assets are extracted at run time and cached, never vendored into the repo: they are
Mojang's, and the jar is present in every install anyway.

Resolution is deliberately shallow. A faithful renderer would evaluate blockstate variants
against a block's metadata, which is per-block Java logic in this version. Instead the first
variant of each blockstate is taken, giving correct textures for the cubes that make up
terrain, and :data:`META_STATES` overrides the handful of blocks where metadata picks a
visibly different texture (wood species, leaf species, sand, stone). Anything unresolved
falls back to the flat class colour the top-down maps already use.
"""

from __future__ import annotations

import functools
import json
import logging
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

log = logging.getLogger(__name__)

TEXTURE_DIR = "assets/minecraft/textures/blocks/"
MODEL_DIR = "assets/minecraft/models/"
STATE_DIR = "assets/minecraft/blockstates/"
COLORMAP_DIR = "assets/minecraft/textures/colormap/"

TILE = 16

# Face order used everywhere below and by the renderer: -x, +x, -y, +y, -z, +z.
FACES = ("west", "east", "down", "up", "north", "south")
N_FACES = len(FACES)

# Blocks Minecraft draws with a special renderer rather than a blockstate model. Fluids have
# blockstates pointing at an empty model, so without this they resolve to nothing.
SPECIAL_TEXTURES = {
    "water": "water_still",
    "flowing_water": "water_still",
    "lava": "lava_still",
    "flowing_lava": "lava_still",
}

# Registry names are not blockstate names. Minecraft's registry has one entry per block
# ("log") while the assets carry one blockstate per variant ("oak_log", "spruce_log", ...),
# so a block whose metadata selects a species has no blockstate under its own name at all.
# This maps (registry name, metadata) to the blockstate that actually exists.
#
# Only the blocks swampland generates, plus the common stone and sand variants, are listed.
# Anything absent falls back to the blockstate matching its registry name, and anything with
# neither falls back to the flat class colour the top-down maps use.
META_STATES = {
    "log": {0: "oak_log", 1: "spruce_log", 2: "birch_log", 3: "jungle_log"},
    "log2": {0: "acacia_log", 1: "dark_oak_log"},
    "leaves": {0: "oak_leaves", 1: "spruce_leaves", 2: "birch_leaves", 3: "jungle_leaves"},
    "leaves2": {0: "acacia_leaves", 1: "dark_oak_leaves"},
    "planks": {
        0: "oak_planks",
        1: "spruce_planks",
        2: "birch_planks",
        3: "jungle_planks",
        4: "acacia_planks",
        5: "dark_oak_planks",
    },
    "sapling": {
        0: "oak_sapling",
        1: "spruce_sapling",
        2: "birch_sapling",
        3: "jungle_sapling",
        4: "acacia_sapling",
        5: "dark_oak_sapling",
    },
    "sand": {0: "sand", 1: "red_sand"},
    "stone": {
        0: "stone",
        1: "granite",
        2: "smooth_granite",
        3: "diorite",
        4: "smooth_diorite",
        5: "andesite",
        6: "smooth_andesite",
    },
    "dirt": {0: "dirt", 1: "coarse_dirt", 2: "podzol"},
    "tallgrass": {0: "dead_bush", 1: "tall_grass", 2: "fern"},
    "yellow_flower": {0: "dandelion"},
    # All nine, because `red_flower` metadata is nine different flowers -- without them
    # every one of them draws as a poppy.
    "red_flower": {
        0: "poppy",
        1: "blue_orchid",
        2: "allium",
        3: "houstonia",
        4: "red_tulip",
        5: "orange_tulip",
        6: "white_tulip",
        7: "pink_tulip",
        8: "oxeye_daisy",
    },
    # Registry name has no underscore; the blockstate does.
    "deadbush": {0: "dead_bush"},
    # All six: swamps generate the tall-grass and large-fern variants, but a metadata with no
    # entry here resolves to metadata 0's blockstate, so a missing one is a lilac drawn as a
    # sunflower rather than a gap.
    "double_plant": {
        0: "sunflower",
        1: "syringa",
        2: "double_grass",
        3: "double_fern",
        4: "double_rose",
        5: "paeonia",
    },
}

# Blocks whose metadata packs something other than a variant into its high bits: a log's
# bits 2-3 are its axis, not its species.
SPECIES_MASKED = {"log", "log2", "leaves", "leaves2"}

# Blocks whose texture is greyscale and multiplied by a biome colour at render time.
GRASS_TINTED = {"grass", "tallgrass", "double_plant", "vine", "waterlily"}
FOLIAGE_TINTED = {"leaves", "leaves2"}

# How a block is shaped, separate from its texture: most blocks are cubes, flowers and grass
# two intersecting vertical quads (the "cross" model), lily pads a single flat quad.
SHAPE_CUBE = 0
SHAPE_CROSS = 1
SHAPE_FLAT = 2

# Blocks drawn as one horizontal quad just above the floor of their voxel.
FLAT_BLOCKS = {"waterlily", "snow_layer", "carpet"}

# Height of that quad within the voxel, in block units, from the models' own y offsets.
FLAT_HEIGHT = {"waterlily": 0.015625, "snow_layer": 0.125, "carpet": 0.0625}

# Vines really are flat quads pinned to whichever faces their metadata names, but drawing
# them as a cross costs no extra plane test and reads correctly as hanging foliage; doing
# it properly means up to four more ray-plane solves per step for one block type.
CROSS_FALLBACK = {"vine"}


class BlockAtlas(NamedTuple):
    """Everything the renderer needs to draw a block, indexed by ``(id, metadata)``.

    Attributes:
        tiles: ``(n, 16, 16, 4)`` uint8 texture atlas.
        faces: ``(256, 16, 6)`` int32 tile index per face, ``-1`` where unresolved.
        tinted: ``(256, 16)`` uint8; 0 none, 1 grass, 2 foliage.
        shapes: ``(256, 16)`` uint8 of ``SHAPE_*``.
        flat_y: ``(256, 16)`` float32 height of a :data:`SHAPE_FLAT` block's quad.
    """

    tiles: np.ndarray
    faces: np.ndarray
    tinted: np.ndarray
    shapes: np.ndarray
    flat_y: np.ndarray


def jar_path(search_root=None) -> Path:
    """Locate the Forge client jar inside the MineRL install.

    Args:
        search_root: Directory to search under; defaults to the installed ``minerl``
            package.

    Returns:
        Path to a jar containing block textures.

    Raises:
        FileNotFoundError: If no such jar is present, which means MineRL is not installed.
    """
    if search_root is None:
        import minerl

        search_root = Path(minerl.__file__).parent

    root = Path(search_root)
    # The binpatched Forge jar is the canonical one; the Malmo fat jar also carries the
    # assets, so it is accepted as a fallback.
    patterns = ("**/forge-*-binpatched.jar", "**/forgeBin-*.jar", "**/MalmoMod-*-fat.jar")
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            with zipfile.ZipFile(path) as z:
                if any(n.startswith(TEXTURE_DIR) for n in z.namelist()[:5000]):
                    return path

    raise FileNotFoundError("no Minecraft client jar with block textures under {}".format(root))


def block_names(search_root=None) -> list:
    """Registry names indexed by numeric block id, from Malmo's own table.

    Args:
        search_root: Directory holding ``Malmo/Schemas/MinecraftBlocks.txt``; defaults to
            the installed ``minerl`` package.

    Returns:
        A list where index ``i`` is the registry name of block id ``i``. The table stops at
        id 197; ids beyond it read as ``""``.
    """
    if search_root is None:
        import minerl

        search_root = Path(minerl.__file__).parent

    table = Path(search_root) / "Malmo" / "Schemas" / "MinecraftBlocks.txt"
    names = [line.strip() for line in table.read_text().splitlines() if line.strip()]
    return names + [""] * (256 - len(names))


class _Assets:
    """Lazy reader over the client jar."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self._names = set(self.zip.namelist())

    def json(self, name):
        """One JSON asset, or None if absent."""
        if name not in self._names:
            return None

        return json.loads(self.zip.read(name))

    def texture(self, name):
        """One 16x16 RGBA tile, or None if absent.

        Animated textures (water, lava) ship as a vertical strip of frames; the first frame
        is taken, since a still figure has no use for the animation.
        """
        from PIL import Image

        entry = TEXTURE_DIR + name + ".png"
        if entry not in self._names:
            return None

        import io

        img = Image.open(io.BytesIO(self.zip.read(entry))).convert("RGBA")
        if img.height > img.width:
            img = img.crop((0, 0, img.width, img.width))

        if img.size != (TILE, TILE):
            img = img.resize((TILE, TILE), Image.NEAREST)

        return np.asarray(img, dtype=np.uint8)


def _merge_textures(assets, model_name, depth=0):
    """Walk a model's parent chain, collecting its texture bindings.

    A child's bindings win over its parent's, which is how ``cube_all`` works: the parent
    points every face at ``#all`` and the child says what ``all`` is.
    """
    if depth > 8 or not model_name:
        return {}

    name = model_name.split(":")[-1]
    if not name.startswith("block/") and not name.startswith("item/"):
        name = "block/" + name

    model = assets.json(MODEL_DIR + name + ".json")
    if model is None:
        return {}

    merged = _merge_textures(assets, model.get("parent"), depth + 1)
    merged.update(model.get("textures", {}))
    return merged


def _parents(assets, model_name, depth=0):
    """Every model in a blockstate's parent chain, nearest first."""
    out = []
    name = model_name
    while name and depth < 8:
        name = name.split(":")[-1]
        if not name.startswith(("block/", "item/")):
            name = "block/" + name

        out.append(name)
        model = assets.json(MODEL_DIR + name + ".json")
        if model is None:
            break

        name = model.get("parent")
        depth += 1

    return out


def block_shape(assets, name, state_name) -> int:
    """How a block should be drawn: as a cube, a cross, or one flat quad.

    Read off the model's parent chain rather than a hand-written list, so a block is drawn
    the way its own assets say it is. ``block/cross`` covers flowers, saplings, mushrooms
    and dead bushes; ``block/tinted_cross`` covers tall grass and ferns.
    """
    if name in FLAT_BLOCKS:
        return SHAPE_FLAT

    if name in CROSS_FALLBACK:
        return SHAPE_CROSS

    state = assets.json(STATE_DIR + state_name + ".json")
    model = _first_model(state) if state else None
    if model and any("cross" in parent for parent in _parents(assets, model)):
        return SHAPE_CROSS

    return SHAPE_CUBE


def _resolve(textures, key, depth=0):
    """Follow ``#ref`` indirection to a concrete texture name."""
    value = textures.get(key)
    if value is None or depth > 8:
        return None

    if value.startswith("#"):
        return _resolve(textures, value[1:], depth + 1)

    return value.split(":")[-1].split("/")[-1]


def _first_model(state):
    """The model name of a blockstate's first variant."""
    variants = state.get("variants")
    if variants:
        first = next(iter(variants.values()))
        if isinstance(first, list):
            first = first[0] if first else {}
        return first.get("model") if isinstance(first, dict) else None

    multipart = state.get("multipart")
    if multipart:
        for part in multipart:
            apply = part.get("apply")
            if isinstance(apply, list):
                apply = apply[0] if apply else {}
            if isinstance(apply, dict) and apply.get("model"):
                return apply["model"]

    return None


def face_textures(assets, name):
    """The texture on each of a block's six faces.

    Args:
        assets: An :class:`_Assets` over the client jar.
        name: A block registry name, e.g. ``"grass"``.

    Returns:
        A tuple of six texture names in :data:`FACES` order, or None if the block has no
        resolvable model (fluids, air, and blocks drawn by special renderers).
    """
    special = SPECIAL_TEXTURES.get(name)
    if special is not None:
        return (special,) * N_FACES

    state = assets.json(STATE_DIR + name + ".json")
    if state is None:
        return None

    textures = _merge_textures(assets, _first_model(state))
    if not textures:
        return None

    # Face keys first, then the shorthands the common cube parents use, then anything at
    # all: a cross model (flowers, tall grass) only defines "cross".
    fallbacks = {
        "up": ("up", "top", "all", "end", "cross", "texture", "particle"),
        "down": ("down", "bottom", "all", "end", "cross", "texture", "particle"),
    }
    side = ("north", "side", "all", "cross", "texture", "particle")
    out = []
    for face in FACES:
        for key in fallbacks.get(face, side):
            found = _resolve(textures, key)
            if found:
                out.append(found)
                break
        else:
            return None

    return tuple(out)


# Swampland's constant grass / foliage tint (BiomeSwamp, 0x6A7039) instead of a colormap
# lookup; the noise-driven secondary tint is ignored.
SWAMP_TINT = (106, 112, 57)


@functools.lru_cache(maxsize=4)
def block_atlas(search_root=None):
    """Pack per-block face textures into one atlas.

    Args:
        search_root: Where to find the MineRL install; defaults to the installed package.

    Returns:
        A :class:`BlockAtlas`.
    """
    assets = _Assets(jar_path(search_root))
    names = block_names(search_root)

    tiles, index = [], {}

    def tile_id(texture):
        if texture in index:
            return index[texture]

        pixels = assets.texture(texture)
        if pixels is None:
            return -1

        index[texture] = len(tiles)
        tiles.append(pixels)
        return index[texture]

    resolved = {}

    def textures_for(state_name):
        if state_name not in resolved:
            resolved[state_name] = face_textures(assets, state_name)

        return resolved[state_name]

    faces = np.full((256, 16, N_FACES), -1, dtype=np.int32)
    tinted = np.zeros((256, 16), dtype=np.uint8)
    shapes = np.zeros((256, 16), dtype=np.uint8)
    flat_y = np.zeros((256, 16), dtype=np.float32)
    for block_id, name in enumerate(names[:256]):
        if not name or name == "air":
            continue

        overrides = META_STATES.get(name, {})
        for meta in range(16):
            key = (meta & 3) if name in SPECIES_MASKED else meta
            state_name = overrides.get(key, name)
            chosen = textures_for(state_name)
            if chosen is None and overrides:
                # An out-of-range metadata (a log's axis bits with no species) still has to
                # draw as something; fall back to the variant metadata 0 selects.
                state_name = overrides.get(0, name)
                chosen = textures_for(state_name)

            if chosen is None:
                continue

            for f, texture in enumerate(chosen):
                faces[block_id, meta, f] = tile_id(texture)

            # Use the same blockstate the textures came from, so shape and texture describe
            # the same block.
            shapes[block_id, meta] = block_shape(assets, name, state_name)
            flat_y[block_id, meta] = FLAT_HEIGHT.get(name, 0.0625)
            if name in GRASS_TINTED:
                tinted[block_id, meta] = 1
            elif name in FOLIAGE_TINTED:
                tinted[block_id, meta] = 2

    atlas = np.stack(tiles) if tiles else np.zeros((1, TILE, TILE, 4), np.uint8)
    resolved_ids = int((faces >= 0).any(-1).any(-1).sum())
    log.info(
        "atlas: %d tiles, %d block ids resolved, %d drawn as cross, %d flat",
        len(tiles),
        resolved_ids,
        int((shapes[:, 0] == SHAPE_CROSS).sum()),
        int((shapes[:, 0] == SHAPE_FLAT).sum()),
    )
    return BlockAtlas(atlas, faces, tinted, shapes, flat_y)


def tint_table():
    """Biome tint multipliers, indexed by the ``tinted`` code from :func:`block_atlas`.

    Returns:
        ``(3, 3)`` float32: row 0 is no tint, row 1 grass, row 2 foliage.
    """
    swamp = np.array(SWAMP_TINT, dtype=np.float32) / 255.0
    return np.stack([np.ones(3, np.float32), swamp, swamp])

"""Block-name palette for the terrain maps: name <-> id, class, and colour.

Malmo reports blocks by name; a raster wants small integers. Ids are assigned in first-seen
order per process, so each episode stores its own ``names`` list alongside its raster. Id 0
means "never observed", letting a map be zero-initialised.

Deliberately free of any ``minerl`` import: the visualization package reads this module and
must stay importable without a Minecraft install.
"""

from __future__ import annotations

# Index 0 is reserved: an unobserved cell in an accumulated map, and the value a
# malformed observation falls back to.
UNOBSERVED = 0
# Sentinel for a column whose top could not be resolved (all air in the height window).
NO_HEIGHT = -32768
_NAMES = ["unobserved"]
_IDS = {"unobserved": UNOBSERVED}

# Nominal top-down colour per block, keyed by the name with the "minecraft:" prefix
# stripped. Roughly the block's map colour; swampland surfaces first, then the terrain
# and foliage that show up around them.
BLOCK_RGB = {
    "grass": (106, 138, 66),
    "dirt": (134, 96, 67),
    "sand": (219, 207, 163),
    "gravel": (142, 135, 133),
    "stone": (125, 125, 125),
    "cobblestone": (122, 122, 122),
    "bedrock": (85, 85, 85),
    "clay": (160, 166, 179),
    "water": (63, 92, 176),
    "flowing_water": (63, 92, 176),
    "ice": (160, 191, 255),
    "lava": (207, 92, 33),
    "flowing_lava": (207, 92, 33),
    "log": (102, 81, 50),
    "log2": (102, 81, 50),
    "leaves": (58, 95, 42),
    "leaves2": (58, 95, 42),
    "tallgrass": (98, 130, 60),
    "double_plant": (98, 130, 60),
    "deadbush": (129, 100, 47),
    "red_flower": (172, 79, 70),
    "yellow_flower": (185, 176, 60),
    "waterlily": (48, 110, 46),
    # Sugar cane; grows on the waterline, so it turns up on every swamp map.
    "reeds": (92, 148, 72),
    "vine": (72, 110, 42),
    "brown_mushroom": (140, 111, 87),
    "red_mushroom": (170, 74, 68),
    "snow": (240, 240, 240),
    "snow_layer": (240, 240, 240),
    "mycelium": (111, 96, 100),
    "sandstone": (216, 203, 155),
    "coal_ore": (105, 105, 105),
    "iron_ore": (136, 130, 127),
    "pumpkin": (196, 125, 39),
    "cactus": (85, 127, 45),
}
_FALLBACK_RGB = (200, 60, 200)  # loud magenta: an unmapped block should be obvious

# Semantic classes, and the colour a map draws them in.
BLOCK_CLASS = {
    # water: the strongest landmark in the TECO swamp terrain
    "water": "water",
    "flowing_water": "water",
    "ice": "water",
    # trees, split into canopy and trunk so a trunk's footprint stays readable
    "leaves": "canopy",
    "leaves2": "canopy",
    "vine": "canopy",
    "log": "trunk",
    "log2": "trunk",
    # walkable ground cover
    "grass": "vegetation",
    "tallgrass": "vegetation",
    "double_plant": "vegetation",
    "red_flower": "vegetation",
    "yellow_flower": "vegetation",
    "waterlily": "vegetation",
    "reeds": "vegetation",
    "brown_mushroom": "vegetation",
    "red_mushroom": "vegetation",
    "deadbush": "vegetation",
    "cactus": "vegetation",
    "pumpkin": "vegetation",
    # bare ground
    "dirt": "earth",
    "clay": "earth",
    "gravel": "earth",
    "mycelium": "earth",
    "grass_path": "earth",
    "sand": "sand",
    "sandstone": "sand",
    # slope faces, cave mouths and what they expose
    "stone": "rock",
    "cobblestone": "rock",
    "bedrock": "rock",
    "coal_ore": "rock",
    "iron_ore": "rock",
    # rare here, but unmistakable when present
    "lava": "lava",
    "flowing_lava": "lava",
    "snow": "snow",
    "snow_layer": "snow",
}

CLASS_RGB = {
    "water": (43, 108, 176),  # saturated blue, nothing else is near it
    "canopy": (31, 111, 63),  # dark green
    "trunk": (107, 68, 35),  # dark brown, reads against the canopy around it
    "vegetation": (143, 191, 96),  # light green
    "earth": (176, 128, 80),  # tan
    "sand": (232, 217, 160),  # pale
    "rock": (154, 154, 154),  # neutral grey
    "lava": (209, 71, 15),
    "snow": (234, 244, 255),
    # Red, so an unclassified block stands out.
    "unknown": (255, 0, 0),
}
UNKNOWN_CLASS = "unknown"


def block_class(name: str) -> str:
    """Semantic class for a block name, or ``unknown`` when it is not in the table."""
    return BLOCK_CLASS.get(name.split(":")[-1], UNKNOWN_CLASS)


def class_rgb(name: str) -> tuple:
    """Map colour for a block name, by its semantic class."""
    return CLASS_RGB[block_class(name)]


def palette_classes(names) -> list:
    """Class per id, index-aligned with ``names``; id 0 stays ``unobserved``."""
    return ["unobserved" if i == UNOBSERVED else block_class(n) for i, n in enumerate(names)]


def block_id(name: str) -> int:
    """Id for a block name, assigning the next free one the first time it is seen."""
    got = _IDS.get(name)
    if got is None:
        got = len(_NAMES)
        _IDS[name] = got
        _NAMES.append(name)

    return got


def block_names() -> list:
    """The name per id, index-aligned, as a snapshot to store beside a raster."""
    return list(_NAMES)


def block_rgb(name: str) -> tuple:
    """Nominal top-down colour for a block name; a loud fallback if it is unmapped."""
    return BLOCK_RGB.get(name.split(":")[-1], _FALLBACK_RGB)


def palette_rgb(names) -> list:
    """``block_rgb`` over a names list, with id 0 black so it is never mistaken for terrain."""
    return [(0, 0, 0) if i == UNOBSERVED else list(block_rgb(n)) for i, n in enumerate(names)]

"""Read a captured Minecraft world save offline, without Minecraft.

An episode's world is an ordinary Anvil save copied out of the Malmo instance directory
(see :mod:`minecraft_datagen.env.world_save`). These readers turn it back into block
arrays so a free camera can render the exact map the agent walked through.
"""

from .anvil import chunk_sections, iter_chunks
from .nbt import parse_compressed, parse_nbt
from .surface import attach_rasters, surface_rasters
from .volume import level_info, read_volume

__all__ = [
    "chunk_sections",
    "iter_chunks",
    "level_info",
    "parse_compressed",
    "parse_nbt",
    "attach_rasters",
    "read_volume",
    "surface_rasters",
]

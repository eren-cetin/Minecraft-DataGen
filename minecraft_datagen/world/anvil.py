"""Read Anvil region files as block-id arrays.

Minecraft 1.11.2 is PRE-FLATTENING: a chunk section stores a numeric block id split across
``Blocks`` (low 8 bits) and an optional ``Add`` (high 4 bits, nibble-packed), plus 4 bits of
``Data`` metadata -- there is no ``Palette``/``BlockStates`` pair. That metadata is the whole
reason for reading the save rather than Malmo's grid observation, which reports
``state.getBlock()`` and so collapses every wood species to ``log`` and granite to ``stone``.

Cell order inside a section is Y, then Z, then X (x fastest): ``i = y * 256 + z * 16 + x``.
"""

from __future__ import annotations

import logging
import struct
import zlib
from pathlib import Path

import numpy as np

from .nbt import NBTError, parse_nbt

log = logging.getLogger(__name__)

# Region layout: 1024 chunk slots, 4 bytes each, then 1024 timestamps of 4 bytes.
_SECTOR = 4096
_SLOTS = 1024
_HEADER = 2 * _SECTOR

# Chunk payload compression byte.
_GZIP = 1
_ZLIB = 2

# NBT DataVersion for Minecraft 1.11.2. Checked rather than trusted: a save written by a
# different version would decode into plausible-looking nonsense, since the section layout
# changed silently at the 1.13 flattening.
DATA_VERSION_1_11_2 = 922

SECTION = 16
BLOCKS_PER_SECTION = SECTION**3


def region_name(chunk_x: int, chunk_z: int) -> str:
    """The region file holding a chunk; a region is 32x32 chunks."""
    return "r.{}.{}.mca".format(chunk_x >> 5, chunk_z >> 5)


def _nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack a nibble-packed byte array to one value per byte, low nibble first."""
    b = np.ascontiguousarray(packed).view(np.uint8)
    out = np.empty(b.size * 2, dtype=np.uint8)
    out[0::2] = b & 0x0F
    out[1::2] = b >> 4
    return out


def iter_chunks(path):
    """Yield every generated chunk in one region file.

    Args:
        path: A ``r.<x>.<z>.mca`` file.

    Yields:
        ``(chunk_x, chunk_z, level)`` where ``level`` is the chunk's ``Level`` compound.
        Chunk coordinates are absolute, not region-relative.

    Raises:
        NBTError: If a chunk's payload is truncated or uses an unknown compression byte.
    """
    path = Path(path)
    data = path.read_bytes()
    if len(data) < _HEADER:
        # A region file that was created but never written is exactly zero bytes; treat it
        # as empty rather than an error, since Minecraft leaves these behind routinely.
        if data:
            log.warning("%s is %d bytes, shorter than a region header", path.name, len(data))
        return

    for slot in range(_SLOTS):
        entry = struct.unpack_from(">I", data, slot * 4)[0]
        offset, sectors = entry >> 8, entry & 0xFF
        if offset == 0 or sectors == 0:
            continue  # never generated

        start = offset * _SECTOR
        if start + 5 > len(data):
            log.warning("%s slot %d points past EOF; skipped", path.name, slot)
            continue

        (length,) = struct.unpack_from(">i", data, start)
        compression = data[start + 4]
        payload = data[start + 5 : start + 4 + length]
        if compression == _ZLIB:
            raw = zlib.decompress(payload)
        elif compression == _GZIP:
            import gzip

            raw = gzip.decompress(payload)
        else:
            raise NBTError("chunk compression byte {} in {}".format(compression, path.name))

        _, root = parse_nbt(raw)
        version = root.get("DataVersion")
        if version is not None and int(version) != DATA_VERSION_1_11_2:
            log.warning(
                "%s: DataVersion %s, expected %d (1.11.2); section layout may differ",
                path.name,
                version,
                DATA_VERSION_1_11_2,
            )

        level = root.get("Level")
        if level is None:
            continue

        yield int(level["xPos"]), int(level["zPos"]), level


def chunk_sections(level):
    """Decode one chunk's sections into block ids and metadata.

    Args:
        level: A chunk's ``Level`` compound, from :func:`iter_chunks`.

    Returns:
        ``{section_y: (ids, meta)}`` where both arrays are ``(16, 16, 16)`` indexed
        ``[y, z, x]``, ``ids`` is uint16 and ``meta`` is uint8. Sections absent from the
        file are absent here too: they are pure air, and materialising them would cost
        more than the rest of the chunk.
    """
    out = {}
    for section in level.get("Sections", []):
        blocks = section.get("Blocks")
        if blocks is None or blocks.size != BLOCKS_PER_SECTION:
            continue

        # Byte arrays are signed per the NBT spec; block ids are not.
        ids = blocks.view(np.uint8).astype(np.uint16)
        add = section.get("Add")
        if add is not None:
            ids |= _nibbles(add).astype(np.uint16) << 8

        data = section.get("Data")
        meta = _nibbles(data) if data is not None else np.zeros(BLOCKS_PER_SECTION, dtype=np.uint8)

        shape = (SECTION, SECTION, SECTION)
        out[int(section["Y"])] = (ids.reshape(shape), meta.reshape(shape))

    return out

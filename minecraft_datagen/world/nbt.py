"""Minimal read-only NBT parser.

Named Binary Tag is Minecraft's on-disk format: big-endian, self-describing, recursive.
This reads all twelve tag types into plain Python values, except that the three array tags
come back as numpy arrays: a chunk section carries 4096 blocks, and boxing each one would
dominate the parse.

Pure stdlib plus numpy, so it is testable without Minecraft.
"""

from __future__ import annotations

import gzip
import struct
import zlib

import numpy as np

# Tag ids, in spec order. TAG_End is not a value; it terminates a compound.
_END = 0
_BYTE = 1
_SHORT = 2
_INT = 3
_LONG = 4
_FLOAT = 5
_DOUBLE = 6
_BYTE_ARRAY = 7
_STRING = 8
_LIST = 9
_COMPOUND = 10
_INT_ARRAY = 11
_LONG_ARRAY = 12

# Scalar tags, as (struct format, byte width). Big-endian throughout.
_SCALARS = {
    _BYTE: (">b", 1),
    _SHORT: (">h", 2),
    _INT: (">i", 4),
    _LONG: (">q", 8),
    _FLOAT: (">f", 4),
    _DOUBLE: (">d", 8),
}

# Array tags, as (numpy dtype, element width). Byte arrays are signed per the spec;
# callers wanting Minecraft's unsigned block ids should ``.view(np.uint8)``.
_ARRAYS = {
    _BYTE_ARRAY: (np.dtype(">i1"), 1),
    _INT_ARRAY: (np.dtype(">i4"), 4),
    _LONG_ARRAY: (np.dtype(">i8"), 8),
}


class NBTError(ValueError):
    """Raised when a byte stream is not well-formed NBT."""


class _Reader:
    """A cursor over an NBT byte stream."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def scalar(self, tag: int):
        """One fixed-width scalar."""
        fmt, width = _SCALARS[tag]
        self._need(width)
        value = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += width
        return value

    def string(self) -> str:
        """A length-prefixed UTF-8 string.

        Minecraft writes Java's modified UTF-8, which differs from UTF-8 only for the NUL
        character and codepoints above the BMP. Neither occurs in block or tag names, so
        strict UTF-8 decoding is correct here and a mismatch is worth hearing about.
        """
        self._need(2)
        (n,) = struct.unpack_from(">H", self.data, self.pos)
        self.pos += 2
        self._need(n)
        raw = self.data[self.pos : self.pos + n]
        self.pos += n
        return raw.decode("utf-8")

    def array(self, tag: int) -> np.ndarray:
        """A length-prefixed array tag, as a numpy array.

        The result is a copy, not a view on the input buffer: the caller may outlive the
        bytes, and a view would silently keep the whole region file alive.
        """
        dtype, width = _ARRAYS[tag]
        self._need(4)
        (n,) = struct.unpack_from(">i", self.data, self.pos)
        self.pos += 4
        if n < 0:
            raise NBTError("negative array length {} at byte {}".format(n, self.pos))

        self._need(n * width)
        out = np.frombuffer(self.data, dtype=dtype, count=n, offset=self.pos).copy()
        self.pos += n * width
        return out

    def payload(self, tag: int):
        """The payload of one tag, given its type."""
        if tag in _SCALARS:
            return self.scalar(tag)
        if tag in _ARRAYS:
            return self.array(tag)
        if tag == _STRING:
            return self.string()
        if tag == _LIST:
            return self._list()
        if tag == _COMPOUND:
            return self._compound()

        raise NBTError("unknown tag id {} at byte {}".format(tag, self.pos))

    def _list(self) -> list:
        """A homogeneous list: element type, count, then that many bare payloads."""
        self._need(5)
        item = self.data[self.pos]
        (n,) = struct.unpack_from(">i", self.data, self.pos + 1)
        self.pos += 5
        if n <= 0:
            # An empty list is written with item type TAG_End, so there is nothing to read
            # and nothing to validate; a negative count is treated the same way by the
            # vanilla game's writers and readers.
            return []

        return [self.payload(item) for _ in range(n)]

    def _compound(self) -> dict:
        """Named tags until TAG_End."""
        out = {}
        while True:
            self._need(1)
            tag = self.data[self.pos]
            self.pos += 1
            if tag == _END:
                return out

            # Name first, and in its own statement: in `out[self.string()] = self.payload(t)`
            # Python evaluates the right-hand side first, so the payload would be read from
            # the name's bytes.
            name = self.string()
            out[name] = self.payload(tag)

    def _need(self, n: int) -> None:
        if self.pos + n > len(self.data):
            raise NBTError(
                "truncated: need {} bytes at {} of {}".format(n, self.pos, len(self.data))
            )


def parse_nbt(data: bytes):
    """Parse an uncompressed NBT document.

    Args:
        data: The whole document, starting at its root tag.

    Returns:
        ``(root_name, root_value)``. Minecraft's root is always an unnamed compound, so
        ``root_name`` is usually ``""`` and the value is a dict.

    Raises:
        NBTError: If the stream is truncated or carries an unknown tag id.
    """
    r = _Reader(data)
    r._need(1)
    tag = data[0]
    r.pos = 1
    if tag != _COMPOUND:
        raise NBTError("root tag is {}, expected a compound".format(tag))

    name = r.string()
    return name, r.payload(tag)


def parse_compressed(data: bytes):
    """Parse an NBT document that may be gzip'd, zlib'd or bare.

    ``level.dat`` is gzip'd and region chunks are zlib'd, but both carry a compression
    byte elsewhere rather than in the payload, so sniffing the magic keeps callers from
    having to thread that byte through.

    Args:
        data: The possibly-compressed document.

    Returns:
        The same ``(root_name, root_value)`` pair as :func:`parse_nbt`.
    """
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    elif data[:1] == b"\x78":
        data = zlib.decompress(data)

    return parse_nbt(data)

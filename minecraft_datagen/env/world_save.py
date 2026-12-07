"""Copy an episode's Minecraft world out of the Malmo instance directory.

MineRL runs a real vanilla 1.11.2 integrated server, so the world an episode ran in is an
ordinary Anvil save on local disk. Two facts make capturing it safe:

- Malmo reaps a world only when the next one is created
  (``MapFileHelper.cleanupTemporaryWorlds`` is called only from ``createAndLaunchWorld``),
  so the save is intact for the whole window between an episode ending and the next
  ``env.reset()``. Capture inside that window and no mod change is needed.
- The instance directory is a ``tempfile.mkdtemp()`` that MineRL ``rmtree``s on
  ``env.close()`` (``minerl/env/malmo.py``), so the copy must happen before the env closes.

Copying the save is what makes an episode re-renderable offline: it is the exact map, block
for block, including geometry the agent never looked at.
"""

from __future__ import annotations

import io
import logging
import tarfile
from pathlib import Path

log = logging.getLogger(__name__)

# The world folder Malmo would delete carries this prefix; see MapFileHelper.
TEMP_PREFIX = "TEMP_"


def _instance(env):
    """The ``MinecraftInstance`` behind a possibly-wrapped gym env.

    Raises:
        RuntimeError: If no instance is reachable, which means the env never launched.
    """
    seen = env
    for _ in range(8):
        instances = getattr(seen, "instances", None)
        if instances:
            return instances[0]

        nxt = getattr(seen, "env", None) or getattr(seen, "unwrapped", None)
        if nxt is None or nxt is seen:
            break

        seen = nxt

    raise RuntimeError("no Minecraft instance behind {!r}; was the env reset?".format(env))


def saves_dir(env) -> Path:
    """The instance's Minecraft ``saves`` directory."""
    return Path(_instance(env).minecraft_dir) / "run" / "saves"


def newest_save(env):
    """The world folder the running episode is using, or None if there is none yet.

    Malmo names a world ``[TEMP_]<port>_<uuid4>`` and never reuses one, so "most recently
    modified" identifies the live world unambiguously.
    """
    root = saves_dir(env)
    if not root.is_dir():
        return None

    worlds = [p for p in root.iterdir() if p.is_dir() and (p / "level.dat").exists()]
    if not worlds:
        return None

    return max(worlds, key=lambda p: p.stat().st_mtime)


def flush(env) -> None:
    """Force the running world to disk by restarting the mission.

    Malmo never saves a world itself, and ``/save-all`` through ``<ChatCommands/>`` has no
    effect. Vanilla writes chunks only when the integrated server stops, at the start of the
    next ``reset()``, so the flush is a reset. The world it brings up is thrown away; the one
    just walked through survives because :class:`PersistentWorldGenerator` stops Malmo reaping
    it. Costs one world generation (~20 s), which is why world capture is opt-in.
    """
    env.reset()


def capture(env, world_dir=None):
    """Flush and pack the world the episode just ran in.

    Args:
        env: A live MineRL env, still open.
        world_dir: The world to capture. Resolved from the env when omitted, which must
            happen before the flush -- afterwards the newest save is the throwaway world the
            flush brought up.

    Returns:
        ``(tar_bytes, info)``, with the worldgen provenance read back out of ``level.dat``.
        ``(b"", {})`` if no world directory could be found.
    """
    from ..world.volume import level_info

    world = Path(world_dir) if world_dir else newest_save(env)
    if world is None:
        log.warning("no world save found under %s", saves_dir(env))
        return b"", {}

    flush(env)
    try:
        info = level_info(world)
    except (OSError, ValueError) as exc:
        # A capture with unreadable provenance is still a usable world; losing the whole
        # episode over a metadata read would be the wrong trade.
        log.warning("could not read level.dat under %s: %s", world, exc)
        info = {}

    return pack(world), info


def pack(world_dir) -> bytes:
    """Tar up the parts of a world save that define the map.

    Args:
        world_dir: A world save directory containing ``level.dat`` and ``region/``.

    Returns:
        Uncompressed tar bytes. Region files are already zlib-compressed internally, so a
        second pass buys little and costs a decompress on every read.
    """
    world_dir = Path(world_dir)
    buf = io.BytesIO()
    # Fixed mtime: the archive lands in a shard, and a timestamp that changes per run makes
    # otherwise-identical captures compare unequal.
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for path in _members(world_dir):
            info = tf.gettarinfo(str(path), arcname=str(path.relative_to(world_dir)))
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(path, "rb") as fh:
                tf.addfile(info, fh)

    return buf.getvalue()


def unpack(data: bytes, dest) -> Path:
    """Extract a captured world archive.

    Args:
        data: Tar bytes from :func:`pack`.
        dest: Directory to extract into; created if absent.

    Returns:
        ``dest``, now usable as a ``world_dir`` for :mod:`minecraft_datagen.world`.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tf:
        for member in tf.getmembers():
            # The archive is ours, but a path check costs nothing and keeps a corrupted or
            # hand-edited shard from writing outside dest.
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError("world archive escapes dest: {}".format(member.name))

            tf.extract(member, dest)

    return dest


def _members(world_dir: Path):
    """The files worth keeping, in a stable order."""
    level = world_dir / "level.dat"
    if level.exists():
        yield level

    region = world_dir / "region"
    if region.is_dir():
        for path in sorted(region.glob("*.mca")):
            if path.stat().st_size > 0:
                yield path

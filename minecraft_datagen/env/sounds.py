"""Stop Minecraft warning about every sound it cannot find, by giving it sounds.

The Forge jar ships no sound assets, so on startup Minecraft logs ``Missing sound for event``
once per sound event (about a thousand lines). This module writes a resource pack whose
``sounds.json`` maps every event to an empty sound list, so none is missing. Empty lists are
safe: without OpenAL, ``SoundManager.playSound`` returns before reaching for any file.
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

PACK_NAME = "silent_sounds.zip"

# 1.11.x resource-pack format. A pack declaring the wrong one is ignored with its own warning.
PACK_FORMAT = 3

_EVENTS_FILE = Path(__file__).with_name("sound_events.txt")


def event_names() -> list:
    """Every sound event the 1.11.2 client registers.

    Vendored rather than read from the jar: the names are assembled from constant-pool
    fragments, so scanning the jar's strings finds 461 of them and misses 38 that warn
    anyway (the pressure plates, the elder guardian's land variants, and so on). These are
    identifiers, not assets.

    To regenerate after a Minecraft version change, harvest the names from a launch log
    with ``grep -oE "Missing sound for event: minecraft:[a-z0-9_.]+"``, strip the prefix
    and sort them into ``minecraft_datagen/env/sound_events.txt``.
    """
    return [line.strip() for line in _EVENTS_FILE.read_text().splitlines() if line.strip()]


def pack_bytes(events=None) -> bytes:
    """The resource pack, as zip bytes.

    Args:
        events: Sound event names to define; defaults to :func:`event_names`.

    Returns:
        A zip holding ``pack.mcmeta`` and ``assets/minecraft/sounds.json``.
    """
    events = list(event_names() if events is None else events)
    # Each event resolves to a real registry entry with nothing to play. The category is
    # left out, which makes it "master" -- already at whatever options.txt says.
    sounds = {name: {"sounds": []} for name in events}
    meta = {
        "pack": {
            "pack_format": PACK_FORMAT,
            "description": "Defines every sound event with no audio, so a headless "
            "client has nothing to report as missing.",
        }
    }

    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        # Fixed timestamps: the pack lands in a shared install and two builds of the same
        # event list should be the same bytes.
        for name, payload in (
            ("pack.mcmeta", json.dumps(meta, indent=2)),
            ("assets/minecraft/sounds.json", json.dumps(sounds, indent=1, sort_keys=True)),
        ):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, payload)

    return buf.getvalue()


def minecraft_run_dir(minerl_root=None) -> Path:
    """The Minecraft template directory MineRL copies for each instance."""
    if minerl_root is None:
        import minerl

        minerl_root = Path(minerl.__file__).parent

    return Path(minerl_root) / "Malmo" / "Minecraft" / "run"


def install(minerl_root=None) -> Path:
    """Write the pack into the Minecraft template and select it.

    Installs into the template MineRL copies per instance, so every future launch picks it
    up; a running instance is unaffected.

    Args:
        minerl_root: The installed ``minerl`` package; found automatically when omitted.

    Returns:
        The path the pack was written to.

    Raises:
        FileNotFoundError: If the Minecraft template is not where it should be.
    """
    run = minecraft_run_dir(minerl_root)
    if not run.is_dir():
        raise FileNotFoundError("no Minecraft run directory at {}".format(run))

    packs = run / "resourcepacks"
    packs.mkdir(parents=True, exist_ok=True)
    path = packs / PACK_NAME
    path.write_bytes(pack_bytes())

    _select_pack(run / "options.txt")
    log.info("silent sound pack -> %s (%d events)", path, len(event_names()))
    return path


def _select_pack(options: Path) -> None:
    """Add the pack to ``resourcePacks`` in options.txt, leaving other entries alone."""
    if not options.exists():
        log.warning("no options.txt at %s; the pack will not be selected", options)
        return

    lines = options.read_text().splitlines()
    out, seen = [], False
    for line in lines:
        if line.startswith("resourcePacks:"):
            seen = True
            current = json.loads(line.split(":", 1)[1] or "[]")
            if PACK_NAME not in current:
                current.append(PACK_NAME)

            out.append("resourcePacks:" + json.dumps(current))
        else:
            out.append(line)

    if not seen:
        out.append("resourcePacks:" + json.dumps([PACK_NAME]))

    options.write_text("\n".join(out) + "\n")

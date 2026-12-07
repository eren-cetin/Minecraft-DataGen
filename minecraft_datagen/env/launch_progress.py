"""Report MineRL's per-instance copy of the Minecraft tree, which is otherwise silent.

On its first ``reset()`` MineRL copytrees ``Malmo/Minecraft`` (~14k files) out of the venv
into a fresh ``tempfile.mkdtemp()`` before it starts the Java client
(``minerl/env/malmo.py``, ``MinecraftInstance.launch``). On a networked filesystem this can
take minutes, with nothing in the log meanwhile.
"""

from __future__ import annotations

import fnmatch
import os
import tempfile
import threading
import time


def _expected(src) -> int:
    """Files the copy writes: all but the ``*.lock`` files MineRL's copytree ignores."""
    return sum(
        sum(1 for name in names if not fnmatch.fnmatch(name, "*.lock"))
        for _, _, names in os.walk(src)
    )


def _count(root) -> tuple:
    """Files and bytes under ``root`` so far."""
    files = size = 0
    for dirpath, _, names in os.walk(root):
        for name in names:
            files += 1
            try:
                size += os.path.getsize(os.path.join(dirpath, name))
            except OSError:  # a file the copy has not finished creating
                pass
    return files, size


def watch_instance_copy(log, src=None, root=None, every=10.0, poll=2.0, timeout=1800.0):
    """Log the copy's progress from a daemon thread until it finishes.

    Call it before the first ``reset()``: the temp dir is snapshotted here, so the instance
    directory created afterwards is the one followed.

    Args:
        log: Logger to report through.
        src: The tree being copied; MineRL's ``InstanceManager.MINECRAFT_DIR`` by default.
        root: Where ``mkdtemp`` puts the instance; ``tempfile.gettempdir()`` by default.
        every: Seconds between progress lines.
        poll: Seconds between checks for the instance directory and for completion.
        timeout: Stop silently after this long, e.g. when no launch follows.

    Returns:
        The started thread.
    """
    if src is None:
        from minerl.env.malmo import InstanceManager

        src = InstanceManager.MINECRAFT_DIR

    root = root or tempfile.gettempdir()
    seen = set(os.listdir(root))
    started = time.time()

    def run():
        total = _expected(src)
        dest = None
        while dest is None:
            if time.time() - started > timeout:
                return
            for name in set(os.listdir(root)) - seen:
                if os.path.isdir(os.path.join(root, name, "Minecraft")):
                    dest = os.path.join(root, name, "Minecraft")
                    break
            else:
                time.sleep(poll)

        t0 = last = time.time()
        log.info("copying Minecraft into %s (%d files, once per instance launch)", dest, total)
        while time.time() - started <= timeout:
            files, size = _count(dest)
            took = time.time() - t0
            if files >= total:
                log.info(
                    "Minecraft copy done: %d files, %.0f MB in %.0f s; starting the Java client",
                    files,
                    size / 1e6,
                    took,
                )
                return

            if time.time() - last >= every:
                rate = files / took if took > 0 else 0.0
                left = "~{:.0f} s left".format((total - files) / rate) if rate > 0 else "starting"
                log.info(
                    "Minecraft copy %d/%d files (%.0f%%), %.0f MB, %.0f files/s, %s",
                    files,
                    total,
                    100.0 * files / max(total, 1),
                    size / 1e6,
                    rate,
                    left,
                )
                last = time.time()

            time.sleep(poll)

    thread = threading.Thread(target=run, name="minecraft-copy-progress", daemon=True)
    thread.start()
    return thread

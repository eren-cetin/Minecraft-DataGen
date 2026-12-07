"""Schema-agnostic WebDataset plumbing shared by the dataset modules.

Holds resumable parallel shard writing, so the dataset modules in this package differ only in
their per-sample schema.
"""

from __future__ import annotations

import io
import logging
import math
import multiprocessing as mp
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import webdataset as wds

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Writing: parallel + resumable local shards.
# ---------------------------------------------------------------------------


def _shard_indices(shard_index, samples_per_shard, n_samples):
    """Global sample indices belonging to ``shard_index`` (contiguous, deterministic)."""
    start = shard_index * samples_per_shard
    stop = min(start + samples_per_shard, n_samples)
    return list(range(start, stop))


def _shard_ok(path, expected):
    """True if ``path`` is a readable tar holding exactly ``expected`` distinct samples.

    WebDataset groups a tar's members by the key before the first dot, so the sample
    count is the number of distinct such prefixes. Used by ``verify`` on resume to
    reject a shard that a previous run left truncated.
    """
    try:
        keys = {m.name.split(".", 1)[0] for m in tarfile.open(path).getmembers() if m.isfile()}
        return len(keys) == expected

    except (tarfile.TarError, OSError):
        return False


def _write_shard(final_path, tmp_path, sample_indices, build_samples, ctx):
    """Build one shard's samples and write them atomically to ``final_path``.

    Writes to ``tmp_path`` first and ``os.replace``s it into place only after the tar
    is fully closed; ``os.replace`` is atomic on POSIX, so a file at ``final_path`` is
    by construction complete. ``build_samples(sample_indices, ctx)`` yields the encoded
    sample dicts; it runs here, inside the worker process, so no large arrays cross the
    process boundary. Returns the number of samples written.
    """
    n = 0
    with wds.TarWriter(str(tmp_path)) as sink:
        for sample in build_samples(sample_indices, ctx):
            sink.write(sample)
            n += 1

    os.replace(tmp_path, final_path)
    return n


def append_sample(shard_path, sample) -> int:
    """Append one encoded sample to a shard, creating it if absent.

    :func:`write_sharded_dataset` needs the sample count up front and builds a whole shard
    in one pass, which suits a batch collection run and not an interactive one where each
    episode is kept or discarded as it is made. This appends a single sample instead.

    Encoding goes through WebDataset's own extension handlers, so a shard grown this way is
    byte-compatible with one written by ``TarWriter``.

    Args:
        shard_path: The ``.tar`` to append to.
        sample: A sample dict, including ``__key__``.

    Returns:
        The number of samples now in the shard.

    Raises:
        ValueError: If the sample has no ``__key__``.
    """
    from webdataset.writer import encode_based_on_extension, make_handlers

    path = Path(shard_path)
    key = sample.get("__key__")
    if not key:
        raise ValueError("sample has no __key__")

    encoded = encode_based_on_extension(
        {k: v for k, v in sample.items() if not k.startswith("__")}, make_handlers()
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    # "a" on a missing file raises, and on an existing one seeks past the end-of-archive
    # blocks, which is exactly the append semantics wanted here.
    mode = "a" if path.exists() else "w"
    with tarfile.open(path, mode) as tf:
        for field, value in sorted(encoded.items()):
            info = tarfile.TarInfo("{}.{}".format(key, field))
            info.size = len(value)
            # Fixed mtime so two runs producing the same episodes produce the same bytes.
            info.mtime = 0
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(value))

    with tarfile.open(path) as tf:
        return len({n.name.partition(".")[0] for n in tf.getmembers() if n.isfile()})


def write_sharded_dataset(
    *,
    local_dir,
    basename,
    n_samples,
    samples_per_shard,
    build_samples,
    ctx,
    jobs=1,
    num_workers=1,
    worker_id=0,
    overwrite=False,
    verify=False,
):
    """Generate a WebDataset in parallel to ``local_dir``, resumably.

    The shard is the unit of work: shard ``s`` holds the contiguous samples
    ``[s * samples_per_shard, ...)`` and ``build_samples`` must derive each sample only from its
    global index, so any worker builds any shard identically. Shards run on a ``spawn`` process
    pool (each worker launches its own Minecraft instance) and are written atomically, so a rerun
    skips finished shards. ``num_workers`` / ``worker_id`` partition the shards for job arrays.

    Args:
        local_dir: Output directory.
        basename: Shard filename template, e.g. ``"shard-%06d.tar"``.
        n_samples: Total samples in the dataset.
        samples_per_shard: Samples per shard.
        build_samples: Picklable callable ``(sample_indices, ctx) -> iterable`` of
            encoded sample dicts. Called in the worker; must be importable at module
            level (not a closure) for the ``spawn`` pool.
        ctx: Picklable payload passed through to ``build_samples`` (config snapshot).
        jobs: Worker processes in the pool.
        num_workers: Total workers across a SLURM array (1 = this process owns all shards).
        worker_id: This worker's index in ``[0, num_workers)``.
        overwrite: Rebuild shards even if their tar already exists.
        verify: On resume, re-open each present shard and check its sample count before
            skipping it (rejects truncated shards; slower startup).

    Returns:
        ``(n_shards_total, n_built, n_skipped, n_samples_written)`` for this worker.
    """
    local = Path(local_dir)
    local.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(n_samples / samples_per_shard) if samples_per_shard else 0
    mine = [s for s in range(n_shards) if s % num_workers == worker_id]

    # Clear any temp files a previous (killed) run left for my shards.
    for s in mine:
        for stale in local.glob(f"{basename % s}.tmp.*"):
            stale.unlink(missing_ok=True)

    todo, skipped = [], 0
    for s in mine:
        final = local / (basename % s)
        expected = len(_shard_indices(s, samples_per_shard, n_samples))
        if final.exists() and not overwrite and (not verify or _shard_ok(final, expected)):
            skipped += 1
            continue

        todo.append(s)

    if not todo:
        log.info("all %d of this worker's shards already present; nothing to build", skipped)
        return n_shards, 0, skipped, 0

    log.info(
        "building %d shard(s), skipping %d already present (worker %d/%d, jobs=%d)",
        len(todo),
        skipped,
        worker_id,
        num_workers,
        jobs,
    )

    def args(s):
        return (
            local / (basename % s),
            local / f"{basename % s}.tmp.{s}",
            _shard_indices(s, samples_per_shard, n_samples),
            build_samples,
            ctx,
        )

    written = 0
    if jobs <= 1:
        for s in todo:
            written += _write_shard(*args(s))
            log.info("wrote shard %d (%s)", s, basename % s)
    else:
        # spawn, not fork: each worker launches its own Minecraft instance.
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            futures = {ex.submit(_write_shard, *args(s)): s for s in todo}
            for fut in as_completed(futures):
                s = futures[fut]
                written += fut.result()  # re-raises worker exceptions -> fail loudly
                log.info("wrote shard %d (%s)", s, basename % s)

    return n_shards, len(todo), skipped, written

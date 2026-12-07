"""Delete raw LoopCraft episodes once their shard is safely written.

Converting 745 GB of raw episodes into ~740 GB of verbatim-mp4 shards needs 1.5 TB if both
trees coexist, which may not fit a disk quota alongside everything else. But in mp4
mode a shard holds the same bytes as the episodes it consumed, so reaping each shard's inputs
right after it lands keeps the total flat at ~745 GB instead of doubling it.

Safety, in order:
  1. Only a final-named ``shard-%06d.tar`` is considered -- ``write_sharded_dataset`` writes to a
     temp file and ``os.replace``s it, so a final name always means a complete shard.
  2. The tar is opened and must contain every expected ``__key__`` for its index range.
  3. Each stored ``.mp4`` member's size must equal the source file's, which catches truncation.
Only then are that episode's ``.mp4`` and ``.npy`` unlinked. A reaped shard is recorded so it is
not rescanned. Anything unexpected leaves the raw files alone and is reported.

Run it alongside the converter (it polls) or once afterwards:

    python scripts/reap_loopcraft_raw.py OUT_DIR RAW_DIR [--samples-per-shard 512]
                                         [--poll 60] [--total N] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minecraft_datagen.data.loopcraft_webdataset import build_manifest  # noqa: E402


def shard_indices(shard: int, sps: int, n: int) -> range:
    """Global episode indices held by shard ``shard`` (contiguous, per write_sharded_dataset)."""
    return range(shard * sps, min((shard + 1) * sps, n))


def verify_shard(tar_path: Path, idx: range, manifest) -> tuple[bool, str]:
    """Check the shard holds every expected episode at the right mp4 size."""
    try:
        with tarfile.open(tar_path) as t:
            sizes = {
                m.name.split(".", 1)[0]: m.size for m in t.getmembers() if m.name.endswith(".mp4")
            }
    except (tarfile.TarError, OSError) as e:
        return False, f"unreadable: {e}"

    for i in idx:
        key = f"{i:07d}"
        if key not in sizes:
            return False, f"missing key {key}"
        src = Path(manifest[i][0])
        # A source already reaped by an earlier pass cannot be re-checked; the key's presence
        # is enough, since it only got here by passing this same test.
        if src.exists() and sizes[key] != src.stat().st_size:
            return False, f"{key} size {sizes[key]} != source {src.stat().st_size}"
    return True, "ok"


def main() -> int:
    """Reap raw episodes for every verified shard, once or on a poll loop."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", help="shard directory (shard-%%06d.tar)")
    ap.add_argument("raw_dirs", nargs="+", help="raw dirs passed to the converter as inputs")
    ap.add_argument("--samples-per-shard", type=int, default=512)
    ap.add_argument("--poll", type=float, default=0.0, help="seconds between passes; 0 = one pass")
    ap.add_argument("--total", type=int, default=0, help="stop once this many shards are reaped")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = Path(a.out_dir)
    # Snapshot the manifest on first use and reuse it forever after. build_manifest lists what is
    # on disk, and this script deletes as it goes, so re-deriving it on a later pass would return a
    # shorter list and shift every index -- shard s would then be checked against, and could delete,
    # the wrong episodes. The snapshot pins the original ordering the converter used.
    snap = out / ".manifest.tsv"
    if snap.is_file():
        manifest = [tuple(ln.split("\t")) for ln in snap.read_text().splitlines() if ln]
        print(f"manifest\treusing snapshot {snap}", flush=True)
    else:
        manifest = build_manifest(a.raw_dirs)
        if manifest and not a.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            snap.write_text("\n".join(f"{m}\t{n}" for m, n in manifest) + "\n")
            print(f"manifest\twrote snapshot {snap}", flush=True)
    n = len(manifest)
    if n == 0:
        print(f"no episodes under {a.raw_dirs}; nothing to reap", flush=True)
        return 1
    n_shards = -(-n // a.samples_per_shard)
    print(f"manifest\t{n} episodes\t{n_shards} shards @ {a.samples_per_shard}", flush=True)

    reaped_dir = out / ".reaped"
    if not a.dry_run:
        reaped_dir.mkdir(parents=True, exist_ok=True)

    freed = done = 0
    while True:
        progress = False
        for s in range(n_shards):
            marker = reaped_dir / f"{s:06d}"
            tar_path = out / f"shard-{s:06d}.tar"
            if marker.exists() or not tar_path.is_file():
                continue

            idx = shard_indices(s, a.samples_per_shard, n)
            ok, why = verify_shard(tar_path, idx, manifest)
            if not ok:
                print(f"shard {s:06d}\tKEPT raw ({why})", flush=True)
                continue

            n_files = bytes_freed = 0
            for i in idx:
                for p in (Path(manifest[i][0]), Path(manifest[i][1])):
                    if not p.exists():
                        continue
                    bytes_freed += p.stat().st_size
                    n_files += 1
                    if not a.dry_run:
                        p.unlink()
            if not a.dry_run:
                marker.touch()

            freed += bytes_freed
            done += 1
            progress = True
            print(
                f"shard {s:06d}\t{'would free' if a.dry_run else 'freed'} {n_files} files"
                f"\t{bytes_freed / 2**30:.2f} GiB\ttotal {freed / 2**30:.1f} GiB",
                flush=True,
            )
            if a.total and done >= a.total:
                print(f"reached --total {a.total}", flush=True)
                return 0

        if a.poll <= 0:
            break
        if not progress and done and done >= n_shards:
            break
        time.sleep(a.poll)

    print(f"done\t{done} shards reaped\t{freed / 2**30:.1f} GiB freed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

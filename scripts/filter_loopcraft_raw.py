"""Apply the released LoopCraft test filter to a raw loopcraft-datagen tree.

MilliVid's test index.json keeps the 10% of generated episodes whose agent walked furthest on
the ground plane over frames 0-1023; on their pool the cut is 123.65 blocks and it separates kept
from rejected episodes perfectly (kept min 123.67, rejected max 123.64). The step that applied it
was not released, so this reproduces it from the worker's ``<chunk>/<ep>.npy`` pose tracks
(columns id, x, y, z, yaw, pitch; the ground plane is (x, z)).

Kept episodes are hard-linked into ``<out>`` under their original keys with an index.json, so
the tree converts with cli.convert_loopcraft unchanged and the rejected episodes stay in place.

    python scripts/filter_loopcraft_raw.py <raw> <out> [--cut 123.65] [--frames 1024] [--min-frames 2048]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cut", type=float, default=123.65, help="minimum ground-plane path length in blocks")
    ap.add_argument("--frames", type=int, default=1024, help="frames the path length is measured over")
    ap.add_argument("--min-frames", type=int, default=2048, help="skip episodes shorter than this (still being written)")
    a = ap.parse_args()

    kept, lengths, short = {}, [], 0
    for npy in sorted(a.raw.glob("*/*.npy")):
        mp4 = npy.with_suffix(".mp4")
        if not mp4.is_file():
            continue
        track = np.load(npy)
        if track.shape[0] < a.min_frames:
            short += 1
            continue
        xz = track[: a.frames, [1, 3]]
        length = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())
        lengths.append(length)
        if length >= a.cut:
            key = f"{npy.parent.name}/{npy.stem}"
            kept[key] = int(track.shape[0])
            dst = a.out / npy.parent.name
            dst.mkdir(parents=True, exist_ok=True)
            for src in (npy, mp4):
                target = dst / src.name
                if not target.exists():
                    os.link(src, target)

    (a.out / "index.json").write_text(json.dumps(kept, indent=0))
    lengths = np.array(lengths)
    print(
        f"{len(lengths)} complete episodes ({short} short/incomplete skipped) | path length median {np.median(lengths):.1f}, "
        f"p90 {np.percentile(lengths, 90):.1f} | kept {len(kept)} ({100 * len(kept) / max(1, len(lengths)):.1f}%) at >= {a.cut} -> {a.out}"
    )


if __name__ == "__main__":
    main()

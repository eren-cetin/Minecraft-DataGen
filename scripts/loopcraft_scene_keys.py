"""Write scene_keys.json and index.json for a converted LoopCraft root from its .manifest.tsv.

The converter numbers episodes by position in the manifest, so scene ``0000012`` is whichever
raw ``<chunk>/<ep>`` sat at row 12. SMART's evaluation reads this map.

    python scripts/loopcraft_scene_keys.py <wds_root> [--frames 2048]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--frames", type=int, default=2048)
    a = ap.parse_args()
    rows = [ln.split("\t")[0] for ln in (a.root / ".manifest.tsv").read_text().splitlines() if ln]
    m = {f"{i:07d}": f"{Path(p).parts[-2]}/{Path(p).stem}" for i, p in enumerate(rows)}
    (a.root / "scene_keys.json").write_text(json.dumps(m, indent=0))
    (a.root / "index.json").write_text(json.dumps({k: a.frames for k in m.values()}, indent=0))
    print(f"scene_keys.json + index.json: {len(m)} episodes -> {a.root}")


if __name__ == "__main__":
    main()

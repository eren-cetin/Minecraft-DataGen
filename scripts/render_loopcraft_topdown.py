"""Render a top-down SVG for a LoopCraft episode, optionally split by a frame cut.

LoopCraft samples are flat (agent_pos / agent_dir) while ``topdown_svg`` expects the
retrieval leg schema, so the stored plane is inverted back to absolute Minecraft
``pose_raw`` and handed over as legs. With ``--cut`` the walk is drawn in two colours --
the frames a model was given as context, and the frames it had to generate.

LoopCraft ships no surface_block and no world.tar, and its generator seeds neither the
world nor numpy, so there is no terrain underlay here and none can be recovered.

    .venv/bin/python scripts/render_loopcraft_topdown.py \
        --tar <shard.tar> --key <key> --cut 256 --out <out.svg>
"""

import argparse
import importlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

# The package re-exports topdown_svg as a function, which shadows the module, so the
# module has to be pulled out of sys.modules rather than imported by attribute.
T = importlib.import_module("minecraft_datagen.visualization.topdown_svg")

# The stock ground plate is grey to mark "no terrain data" against captured terrain. A
# LoopCraft episode never has terrain to contrast with, so the grey says nothing here and
# a white plate drops straight into a figure.
T._NO_TERRAIN = "#ffffff"


def episode_from_loopcraft(tar_path: str, key: str) -> dict:
    """Build a topdown-compatible episode dict from one LoopCraft WebDataset sample."""
    with tarfile.open(tar_path) as tf:
        read = lambda f: tf.extractfile("{}.{}".format(key, f)).read()
        pos = np.load(io.BytesIO(read("agent_pos.npy")))  # (T,3) = (x, -z, altitude)
        dirv = np.load(io.BytesIO(read("agent_dir.npy")))  # (T,2) = (-sin yaw, -cos yaw)
        meta = json.loads(read("json"))

    # Invert loopcraft_webdataset.episode_pose: z flips back, and yaw comes off the
    # negated heading because the stored plane is (x, -z).
    x, z, y = pos[:, 0], -pos[:, 1], pos[:, 2]
    yaw = np.degrees(np.arctan2(-dirv[:, 0], -dirv[:, 1]))
    pose_raw = np.stack([x, y, z, yaw, np.zeros_like(x)], axis=1).astype(np.float32)

    # The figure title prints meta["seed"], which LoopCraft episodes do not have because
    # its generator seeds nothing. The source file is the only stable identifier there is.
    meta = {**meta, "seed": meta.get("source_file", key)}
    return {"key": key, "meta": meta, "pose_raw": pose_raw, "agent_dir": dirv}


def _legs(ep: dict, cut: int) -> tuple:
    """Split the walk into drawable legs at ``cut``; one leg when ``cut`` is 0."""
    pose, dirv = ep["pose_raw"], ep["agent_dir"]
    if not cut:
        return {"fwd": {"pose_raw": pose, "agent_dir": dirv}}, ("fwd",)

    # The context/continuation styles topdown_svg carries for mc-render-views; the second
    # segment starts at cut-1 so the strokes join.
    return (
        {
            "context": {"pose_raw": pose[:cut], "agent_dir": dirv[:cut]},
            "continuation": {"pose_raw": pose[cut - 1 :], "agent_dir": dirv[cut - 1 :]},
        },
        ("context", "continuation"),
    )


def main() -> None:
    """Write one episode's top-down SVG and print its walk statistics."""
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--cut", type=int, default=0, help="Frame generation starts at; 0 = single colour."
    )
    p.add_argument("--cell", type=int, default=22)
    p.add_argument("--line-width", type=float, default=0.30)
    a = p.parse_args()

    ep = episode_from_loopcraft(a.tar, a.key)
    pose = ep["pose_raw"]
    n = len(pose)
    legs, order = _legs(ep, a.cut)

    labels = {
        "context": "context (0-{})".format(a.cut - 1),
        "continuation": "generated ({}-{})".format(a.cut, n - 1),
    }

    disp = float(np.linalg.norm(pose[:, [0, 2]] - pose[0, [0, 2]], axis=1).max())
    path = float(np.linalg.norm(np.diff(pose[:, [0, 2]], axis=0), axis=1).sum())
    print("{}: {} frames  source={}".format(a.key, n, ep["meta"].get("source_file")))
    print(
        "  max-displacement {:.1f} blocks   path {:.1f}   turns {:.1f}".format(
            disp, path, np.abs(np.diff(pose[:, 3])).sum() / 360
        )
    )

    svg = T.topdown_svg(
        {"key": ep["key"], "meta": ep["meta"], **legs},
        cell=a.cell,
        legs=order,
        line_width=a.line_width,
        legend=True,
        labels=labels,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg)
    print("  wrote {} ({:.0f} KB)".format(out, len(svg) / 1024))


if __name__ == "__main__":
    main()

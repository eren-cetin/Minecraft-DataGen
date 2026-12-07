"""Sharded WebDataset schema for the LoopCraft Minecraft dataset (``charatan/loopcraft``).

Raw episodes are ``train_videos/<chunk>/<episode>.mp4`` (1024 frames of 256x256x3, H.264)
plus ``<episode>.npy`` holding ``(1024, 6) float32`` ground-truth pose, re-stored as sharded
tars, one sample per episode. The dataset card documents no schema; the columns are:

    col 0  action code, held in 9-frame blocks: 0 = forward (0.131 blocks/frame),
           1 = left (dyaw -10.0 deg/frame), 2 = right (dyaw +10.0 deg/frame)
    col 1  x position, blocks
    col 2  altitude, blocks (absolute world height)
    col 3  z position, blocks
    col 4  yaw, degrees, Minecraft convention (0 = +z, increasing clockwise)
    col 5  pitch, always zero

Minecraft yaw grows clockwise, while ``render.plucker.agent_pose_to_c2w`` expects ``+theta`` to be
a left turn, so poses are stored in the ``(x, -z, altitude)`` plane with heading
``(-sin yaw, -cos yaw)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .teco_webdataset import decode_video, resize_video, write_sidecar

__all__ = [
    "N_ACTIONS",
    "build_manifest",
    "episode_pose",
    "episode_sample_dict",
    "field_schema",
    "write_sidecar",
]

N_ACTIONS = 3  # 0 = forward, 1 = left, 2 = right
_POSE_COLS = 6


def build_manifest(input_dirs) -> list[tuple[str, str]]:
    """List ``(mp4_path, npy_path)`` for every episode, deterministically.

    Scans ``<dir>/<chunk>/<episode>.mp4`` recursively and pairs each with its sibling
    ``.npy``; ordered by path so a sample's global index is stable across workers (the
    invariant ``write_sharded_dataset`` relies on). Episodes missing either file are skipped.
    """
    manifest: list[tuple[str, str]] = []
    for d in sorted(str(p) for p in input_dirs):
        for mp4 in sorted(Path(d).rglob("*.mp4")):
            npy = mp4.with_suffix(".npy")
            if npy.is_file():
                manifest.append((str(mp4), str(npy)))
    return manifest


def episode_pose(npy_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one episode's ``(T, 6)`` pose file into ``(pos3, heading, actions)``.

    ``pos3`` is ``(T, 3)`` float32 ``(x, -z, altitude)`` and ``heading`` is ``(T, 2)`` float32
    unit ``(-sin yaw, -cos yaw)``, i.e. the displacement direction in that same plane with
    left turns increasing theta (see the module docstring). ``actions`` is ``(T,)`` int64.
    """
    raw = np.load(npy_path)
    if raw.ndim != 2 or raw.shape[1] != _POSE_COLS:
        raise ValueError(f"{npy_path}: expected (T, {_POSE_COLS}) pose array, got {raw.shape}")

    yaw = np.deg2rad(raw[:, 4].astype(np.float64))
    pos3 = np.stack([raw[:, 1], -raw[:, 3], raw[:, 2]], axis=1).astype(np.float32)
    heading = np.stack([-np.sin(yaw), -np.cos(yaw)], axis=1).astype(np.float32)
    actions = raw[:, 0].astype(np.int64)
    return pos3, heading, actions


def episode_sample_dict(
    key: str,
    mp4_path: str,
    npy_path: str,
    *,
    image_hw,
    image_format: str = "mp4",
) -> dict:
    """Encode one raw episode into a WebDataset sample dict.

    Both formats carry one-hot ``action.npy``, ground-truth ``agent_pos.npy`` ``(x, -z, altitude)``,
    ``agent_dir.npy`` and a ``json`` with provenance and the column mapping.

    Args:
        key: The sample ``__key__``.
        mp4_path: Raw episode video.
        npy_path: Raw ``(T, 6)`` pose file next to the video.
        image_hw: Target ``(H, W)`` for ``"npy"`` mode; ignored in ``"mp4"`` mode.
        image_format: ``"mp4"`` stores the original H.264 bytes verbatim; ``"npy"`` stores
            decoded uint8 frames resized to ``image_hw``.

    Returns:
        The sample dict.

    Raises:
        ValueError: If ``image_format`` is unknown or the video and pose frame counts differ.
    """
    if image_format not in ("mp4", "npy"):
        raise ValueError(f"image_format must be 'mp4' or 'npy', got {image_format!r}")

    pos3, heading, actions = episode_pose(npy_path)
    native = decode_video(mp4_path)
    if native.shape[0] != actions.shape[0]:
        raise ValueError(f"{mp4_path}: {native.shape[0]} frames vs {actions.shape[0]} poses")

    onehot = np.eye(N_ACTIONS, dtype=np.float32)[np.clip(actions, 0, N_ACTIONS - 1)]
    sample = {
        "__key__": key,
        "action.npy": onehot,
        "agent_pos.npy": pos3,
        "agent_dir.npy": heading,
        "json": {
            "source_file": str(Path(mp4_path).relative_to(Path(mp4_path).parents[2])),
            "n_frames": int(actions.shape[0]),
            "image_format": image_format,
            "action_ids": {"0": "forward", "1": "left", "2": "right"},
            "pose": "ground-truth",
            "pose_columns": "raw npy (action, x, altitude, z, yaw_deg, pitch); stored as"
            " (x, -z, altitude) with yaw -> (-sin, -cos) so +theta is a left turn",
        },
    }
    if image_format == "mp4":
        sample["mp4"] = Path(mp4_path).read_bytes()
        sample["json"]["image_hw"] = list(native.shape[1:3])
    else:
        image = resize_video(native, image_hw)
        sample["image.npy"] = image
        sample["json"]["image_hw"] = list(image.shape[1:3])
    return sample


def field_schema(image_hw, image_format: str = "mp4") -> dict:
    """Field -> description for the ``dataset.json`` sidecar."""
    if image_format == "mp4":
        video = {"mp4": "original H.264 episode video, verbatim bytes (native res; loader decodes)"}
    else:
        hw = "H,W" if image_hw is None else f"{int(image_hw[0])},{int(image_hw[1])}"
        video = {"image.npy": f"(T,{hw},3) uint8"}
    return video | {
        "action.npy": f"(T,{N_ACTIONS}) float32 one-hot (0=forward, 1=left, 2=right)",
        "agent_pos.npy": "(T,3) float32 GROUND-TRUTH (x, -z, altitude) in blocks, world frame;"
        " column 2 is an absolute height, not a delta on eye_height",
        "agent_dir.npy": "(T,2) float32 unit heading (-sin yaw, -cos yaw); +theta = left turn",
        "json": "per-episode metadata (source_file, n_frames, image_hw, pose column mapping)",
    }

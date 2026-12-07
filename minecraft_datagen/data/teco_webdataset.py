"""Sharded WebDataset schema for the raw TECO Minecraft dataset.

Raw episodes are ``<split>/<chunk>/<episode>.mp4`` (301 frames of 128x128x3 uint8) plus
``<episode>.npz`` holding ``{"actions": (301,) int32}``, re-stored as sharded tars, one sample
per episode. Action ids (``external/collect-minecraft`` collect.py, shifted by one): 0 = frame-0
placeholder, 1 = forward (with jump), 2 = left and 3 = right in-place yaw of 20 deg per frame.

No pose is recorded. Planar poses are dead-reckoned from the actions (a smooth relative
trajectory, not ground truth), and the camera height is estimated from the video's jump bobbing
by subpixel vertical phase correlation, integrated, high-passed and scaled by a config gain.
"""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image

N_ACTIONS = 4  # 0 = frame-0 placeholder, 1 = forward, 2 = left, 3 = right
# id 2 (left) = +dtheta: the downstream plane convention (agent_pose_to_c2w) has
# +theta = CCW from above = left turn; MineRL's raw camera-yaw sign is the opposite.
_YAW_SIGN = {2: 1.0, 3: -1.0}


def build_manifest(input_dirs) -> list[tuple[str, str]]:
    """List ``(mp4_path, npz_path)`` for every episode, deterministically.

    Scans ``<dir>/<chunk>/<episode>.mp4`` recursively and pairs each with its
    sibling ``.npz``; ordered by path so a sample's global index is stable across
    workers (the invariant ``write_sharded_dataset`` relies on). Episodes missing
    either file are skipped.
    """
    manifest: list[tuple[str, str]] = []
    for d in sorted(str(p) for p in input_dirs):
        for mp4 in sorted(Path(d).rglob("*.mp4")):
            npz = mp4.with_suffix(".npz")
            if npz.is_file():
                manifest.append((str(mp4), str(npz)))
    return manifest


def dead_reckon(actions, turn_deg: float, forward_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the action sequence into per-frame ``(pos, dir)`` arrays.

    ``actions[t]`` is the action leading into frame ``t`` (id 0 only at t=0), so
    frame t's pose is the cumulative effect of ``actions[:t+1]`` from the origin
    facing +x. Turns rotate in place; forward advances ``forward_step`` along the
    heading. Returns ``(T,2)`` float32 positions and unit heading vectors.
    """
    a = np.asarray(actions)
    yaw_step = np.deg2rad(turn_deg) * np.vectorize(lambda k: _YAW_SIGN.get(int(k), 0.0))(a)
    yaw = np.cumsum(yaw_step)
    heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    step = heading * (forward_step * (a == 1).astype(np.float64))[:, None]
    pos = np.cumsum(step, axis=0)
    return pos.astype(np.float32), heading.astype(np.float32)


def decode_video(mp4_path: str) -> np.ndarray:
    """Decode an episode mp4 to native-resolution ``(T, H, W, 3)`` uint8."""
    frames = np.stack(list(iio.imiter(mp4_path, plugin="FFMPEG")))
    return np.ascontiguousarray(frames, dtype=np.uint8)


def resize_video(frames: np.ndarray, image_hw=None) -> np.ndarray:
    """LANCZOS-resize ``(T, H, W, 3)`` uint8 frames to ``image_hw`` (no-op if None/same)."""
    if image_hw is None or tuple(image_hw) == frames.shape[1:3]:
        return frames
    h, w = int(image_hw[0]), int(image_hw[1])
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in frames])


def _shift_y_subpx(a: np.ndarray, b: np.ndarray) -> float:
    """Vertical content shift of ``b`` vs ``a`` in px (+ = content moved down), subpixel."""
    ga = a.mean(-1) - a.mean()
    gb = b.mean(-1) - b.mean()
    F = np.fft.fft2(ga) * np.conj(np.fft.fft2(gb))
    r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    py, px = np.unravel_index(np.argmax(r), r.shape)
    ym, y0, yp = r[(py - 1) % r.shape[0], px], r[py, px], r[(py + 1) % r.shape[0], px]
    dy = py + 0.5 * (ym - yp) / (ym - 2 * y0 + yp + 1e-12)
    return float(-(dy if dy <= r.shape[0] / 2 else dy - r.shape[0]))


def estimate_heights(frames: np.ndarray, px_to_blocks: float, highpass_frames: int) -> np.ndarray:
    """Per-frame camera height ``(T,)`` float32 estimated from vertical image motion.

    Subpixel phase correlation between consecutive native-resolution frames gives the
    vertical content shift; camera up = content down, so the (gain-scaled) shifts
    integrate directly into a height track. ``highpass_frames`` > 0 subtracts an EMA
    of that track, keeping the ~12-frame jump bobbing while suppressing integration
    drift (and, deliberately, slow terrain elevation -- which the estimate cannot
    separate from drift anyway).
    """
    f32 = frames.astype(np.float32)
    dy = np.zeros(len(frames), dtype=np.float64)
    for t in range(1, len(frames)):
        dy[t] = _shift_y_subpx(f32[t - 1], f32[t])
    h = np.cumsum(dy * px_to_blocks)
    if highpass_frames > 0:
        alpha = 1.0 / float(highpass_frames)
        ema = np.empty_like(h)
        acc = h[0]
        for t in range(len(h)):
            acc += alpha * (h[t] - acc)
            ema[t] = acc
        h = h - ema
    return h.astype(np.float32)


def episode_sample_dict(
    key: str,
    mp4_path: str,
    npz_path: str,
    *,
    image_hw,
    turn_deg: float,
    forward_step: float,
    height_from_video: bool = True,
    height_px_to_blocks: float = 0.1,
    height_highpass_frames: int = 25,
    image_format: str = "mp4",
) -> dict:
    """Encode one raw episode into a WebDataset sample dict.

    Both formats carry one-hot ``action.npy``, ``agent_pos.npy`` (dead-reckoned x, y plus the
    video-estimated height), ``agent_dir.npy`` and a ``json`` with provenance and the reckoning
    parameters.

    Args:
        key: The sample ``__key__``.
        mp4_path: Raw episode video.
        npz_path: Raw actions file next to the video.
        image_hw: Target ``(H, W)`` for ``"npy"`` mode; ignored in ``"mp4"`` mode.
        turn_deg: Yaw per turn frame, in degrees.
        forward_step: Distance per forward frame, in blocks.
        height_from_video: Estimate the camera height from the video; zeros otherwise.
        height_px_to_blocks: Gain from vertical pixel shift to blocks.
        height_highpass_frames: High-pass window of the height estimate, in frames.
        image_format: ``"mp4"`` stores the original H.264 bytes verbatim; ``"npy"`` stores
            decoded uint8 frames resized to ``image_hw``.

    Returns:
        The sample dict.

    Raises:
        ValueError: If ``image_format`` is unknown or the video and action frame counts differ.
    """
    if image_format not in ("mp4", "npy"):
        raise ValueError(f"image_format must be 'mp4' or 'npy', got {image_format!r}")

    actions = np.load(npz_path)["actions"].astype(np.int64)
    native = decode_video(mp4_path)
    if native.shape[0] != actions.shape[0]:
        raise ValueError(f"{mp4_path}: {native.shape[0]} frames vs {actions.shape[0]} actions")

    if height_from_video:
        # Estimated at native resolution (subpixel SNR); needed in both formats, so the
        # decode above is unavoidable even when the stored video is the verbatim mp4.
        height = estimate_heights(native, height_px_to_blocks, height_highpass_frames)
    else:
        height = np.zeros(actions.shape[0], dtype=np.float32)

    pos, heading = dead_reckon(actions, turn_deg, forward_step)
    pos3 = np.concatenate([pos, height[:, None]], axis=1)  # (T, 3) = (x, y, height)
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
            "action_ids": {"0": "init", "1": "forward", "2": "left", "3": "right"},
            "pose": "dead-reckoned",
            "turn_deg": float(turn_deg),
            "forward_step": float(forward_step),
        },
    }
    if image_format == "mp4":
        sample["mp4"] = Path(mp4_path).read_bytes()
        sample["json"]["image_hw"] = list(native.shape[1:3])
    else:
        image = resize_video(native, image_hw)
        sample["image.npy"] = image
        sample["json"]["image_hw"] = list(image.shape[1:3])
    if height_from_video:
        sample["json"]["height"] = {
            "source": "video-estimated (subpixel vertical phase corr); stored as agent_pos[:, 2]",
            "px_to_blocks": float(height_px_to_blocks),
            "highpass_frames": int(height_highpass_frames),
        }
    return sample


def field_schema(image_hw, image_format: str = "mp4") -> dict:
    """Field -> description for the ``dataset.json`` sidecar."""
    if image_format == "mp4":
        video = {"mp4": "original H.264 episode video, verbatim bytes (native res; loader decodes)"}
    else:
        hw = "H,W" if image_hw is None else f"{int(image_hw[0])},{int(image_hw[1])}"
        video = {"image.npy": f"(T,{hw},3) uint8"}
    return video | {
        "action.npy": f"(T,{N_ACTIONS}) float32 one-hot (0=init, 1=forward, 2=left, 3=right)",
        "agent_pos.npy": "(T,3) float32 dead-reckoned (x, y, height) in blocks; origin at frame 0,"
        " height video-estimated (zeros when height_from_video=false)",
        "agent_dir.npy": "(T,2) float32 dead-reckoned unit heading",
        "json": "per-episode metadata (source_file, n_frames, image_hw, reckoning params)",
    }


def write_sidecar(local_dir, sidecar: dict) -> None:
    """Write ``dataset.json`` next to the shards."""
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    (Path(local_dir) / "dataset.json").write_text(json.dumps(sidecar, indent=2))

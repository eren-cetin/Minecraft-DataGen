"""Write the agent's egocentric view at fixed points along a leg.

The same indices go to :func:`~minecraft_datagen.visualization.topdown_svg.topdown_svg`,
which marks those points on the map, so a frame ties back to where it was taken. Legs are
H.264, so frames are picked off the decoder as it streams rather than materialising a whole
leg to save a handful of PNGs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image

# Teal/orange rather than green/red so the two codes that carry the meaning stay separable
# for colour-blind readers. The codes themselves are read from the episode's own json.
_MASK_COLORS = {"seen": (12, 133, 153), "unseen": (247, 103, 7), "no_geometry": (222, 226, 230)}
_DEFAULT_MASK_CODES = {"unseen": 0, "seen": 1, "no_geometry": 2}


def sample_indices(episode: dict, legs, stride: int) -> dict:
    """Frame indices at a regular ``stride`` within each leg, from its first frame."""
    if stride <= 0:
        return {}

    # A walk-only episode has no turn or bwd leg at all; asking for one is not an error.
    return {
        leg: list(range(0, len(episode[leg]["pose_raw"]), stride))
        for leg in legs
        if len(episode.get(leg, {}).get("pose_raw", [])) > 0
    }


def _pick(video, idx):
    """Decode the requested frames of one leg, in index order.

    ``video`` is the ``(kind, bytes)`` pair carried by ``iter_episodes(frames=True)``.
    """
    kind, blob = video
    if kind == "image.npy":
        import io

        arr = np.load(io.BytesIO(blob))
        return {i: arr[i] for i in idx if i < len(arr)}

    want = set(idx)
    out = {}
    # imageio's FFMPEG plugin wants a real file; a leg is a few MB at most.
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(blob)
        f.flush()
        for i, frame in enumerate(iio.imiter(f.name, plugin="FFMPEG")):
            if i in want:
                out[i] = np.asarray(frame)
                if len(out) == len(want):
                    break

    return out


def pick_frames(episode: dict, leg: str, indices):
    """Decode specific frames of one leg.

    Args:
        episode: An episode dict from ``iter_episodes(frames=True)``.
        leg: ``"fwd"``, ``"turn"`` or ``"bwd"``.
        indices: Frame indices WITHIN that leg.

    Returns:
        ``{index: (H, W, 3) uint8}``, missing any index past the end of the leg.
    """
    video = episode.get(leg, {}).get("video")
    return {} if video is None else _pick(video, list(indices))


def _mask_rgb(mask, codes) -> np.ndarray:
    """One seen_mask frame as an RGB image, coloured by what each code means."""
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for name, code in codes.items():
        out[mask == code] = _MASK_COLORS[name]

    return out


def write_frames(episode: dict, out_dir, samples: dict, size: int = 256):
    """Write one PNG per sampled frame, named to match its marker on the map.

    Files land in ``out_dir`` as ``<leg>_<ordinal>_frame<index>.png``, where the ordinal
    counts the markers along that leg's path and the index is the frame's position within
    the leg. Frames are upscaled with nearest-neighbour when ``size`` is a clean multiple.
    Non-reference legs also get a ``..._seen.png`` of their seen mask.

    Args:
        episode: Episode dict from ``iter_episodes(frames=True)``.
        out_dir: Directory to write into.
        samples: Frame indices to write, per leg.
        size: Output side length in pixels.

    Returns:
        The paths written, in leg then frame order.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = episode.get("meta", {}).get("seen_mask", {})
    codes = meta.get("codes", _DEFAULT_MASK_CODES)
    reference = meta.get("reference", "fwd")

    def save(arr, path):
        img = Image.fromarray(arr)
        if size > img.width and size % img.width == 0:
            img = img.resize((size, size), Image.NEAREST)
        img.save(path)
        return path

    written = []
    for leg, idx in samples.items():
        video = episode[leg].get("video")
        if video is None:
            continue

        mask = episode[leg].get("seen_mask") if leg != reference else None
        picked = _pick(video, idx)
        for ordinal, i in enumerate(idx, start=1):
            if i not in picked:
                continue
            stem = "{}_{:02d}_frame{:04d}".format(leg, ordinal, i)
            written.append(save(picked[i], out / (stem + ".png")))
            if mask is not None and i < len(mask):
                written.append(save(_mask_rgb(mask[i], codes), out / (stem + "_seen.png")))

    return written

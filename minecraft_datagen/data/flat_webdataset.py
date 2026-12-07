"""Flat per-episode WebDataset samples, the layout SMART's Minecraft loader reads.

One sample per episode with flat members ``<key>.mp4`` / ``.action.npy`` / ``.agent_pos.npy`` /
``.agent_dir.npy`` / ``.json``, as ``teco_webdataset.episode_sample_dict`` writes for the converted
TECO walks. For a collected episode the planar tracks come from the ground-truth pose track rather
than dead reckoning, and the absolute poses ship as ``pose_raw.npy``. Depth and the seen mask are
optional; the training loader does not use them.
"""

import numpy as np

from ..control.policy import N_ACTIONS
from .retrieval_webdataset import (
    DEPTH_CONVENTION,
    POSE_FRAME_ALIGNMENT,
    _encode_depth,
    depth_far,
    encode_mp4,
    malmo_depth_meta,
    planar_tracks,
)

FIELD_SCHEMA = {
    "mp4": "H.264 video of the whole episode, native 128x128: walk | spin | back | spin | out",
    "action.npy": "(T, 4) float32 one-hot [noop, forward, left, right]; valid on every frame, "
    "every leg is real physics",
    "agent_pos.npy": "(T, 3) float32 planar (x, y) + height, frame-0 rebased from the GROUND-TRUTH "
    "pose track (retrieval_webdataset.planar_tracks), in blocks",
    "agent_dir.npy": "(T, 2) float32 unit heading in the same planar frame",
    "pose_raw.npy": "(T, 5) float32 absolute Minecraft (x, y, z, yaw, pitch) render pose",
    "depth.npy": "(T, H, W) float16 metric z-depth in blocks, inf = sky; only with store_depth",
    "seen_mask.npy": "(T, H, W) uint8 0 = surface the walk never saw, 1 = saw, 2 = sky; only with "
    "store_seen_mask",
    "json": "seed, n_frames, legs {name: [start, end)}, glances [[start, end, turns, sign]], "
    "coverage of the walk by the back and out legs, camera model for depth",
}


def revisit_sample_dict(key, episode, params, store_depth=False, store_seen_mask=False):
    """Build the flat WebDataset sample dict for one ``rollout.revisit`` episode.

    Args:
        key: The sample ``__key__``.
        episode: A ``rollout_revisit_episode`` dict.
        params: Config snapshot stored in the metadata (policy/steer/env/leg knobs).
        store_depth: Ship ``depth.npy``. Off for a train set: the training loader ignores it.
        store_seen_mask: Ship ``seen_mask.npy``; same trade-off.
    """
    rgb, pose = episode["rgb"], episode["pose"]
    ids = np.asarray(episode["action_ids"])
    onehot = np.eye(N_ACTIONS, dtype=np.float32)[np.clip(ids, 0, N_ACTIONS - 1)]
    pos, head = planar_tracks(pose)

    sample = {
        "__key__": key,
        "mp4": encode_mp4(rgb),
        "action.npy": onehot,
        "agent_pos.npy": pos,
        "agent_dir.npy": head,
        "pose_raw.npy": pose.astype(np.float32),
    }
    depth = _encode_depth(episode.get("depth"), depth_far()) if store_depth else None
    if depth is not None:
        sample["depth.npy"] = depth
    seen = episode.get("seen_mask") if store_seen_mask else None
    if seen is not None:
        sample["seen_mask.npy"] = np.asarray(seen, dtype=np.uint8)

    sample["json"] = {
        "seed": episode["seed"],
        "n_frames": int(rgb.shape[0]),
        "legs": {k: [int(a), int(b)] for k, (a, b) in episode["legs"].items()},
        "actions_valid": True,
        "glances": [[int(v) for v in g] for g in episode["glances"]],
        "spin_sign": episode["spin_sign"],
        "coverage_back": round(episode["coverage_back"], 4),
        "coverage_out": round(episode["coverage_out"], 4),
        "median_offset_back": round(episode["median_offset_back"], 4),
        "median_offset_out": round(episode["median_offset_out"], 4),
        "fwd_displacement": round(episode["fwd_displacement"], 3),
        "image_hw": list(rgb.shape[1:3]),
        "pose_frame_alignment": POSE_FRAME_ALIGNMENT,
        "reckoning": "ground-truth simulator poses, frame-0 rebased (planar_tracks)",
        "params": params,
    }
    if depth is not None:
        sample["json"]["depth"] = {**DEPTH_CONVENTION, **malmo_depth_meta()}
    if seen is not None:
        from ..render.camera import EYE_HEIGHT, FORWARD_OFFSET, fov_vertical_deg
        from ..render.visibility import ABS_TOL, NO_GEOMETRY, REL_TOL, SEEN, UNSEEN

        sample["json"]["seen_mask"] = {
            "codes": {"unseen": UNSEEN, "seen": SEEN, "no_geometry": NO_GEOMETRY},
            "reference": "walk",
            "occlusion": "z-buffer against the reference depth",
            "abs_tol": ABS_TOL,
            "rel_tol": REL_TOL,
            "fov_vertical_deg": round(fov_vertical_deg(), 4),
            "eye_height": EYE_HEIGHT,
            "forward_offset": FORWARD_OFFSET,
        }
    return sample

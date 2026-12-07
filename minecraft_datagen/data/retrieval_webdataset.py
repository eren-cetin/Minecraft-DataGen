"""Legs shard schema: the Memory Maze retrieval layout carrying the Minecraft fields.

Samples split into ``fwd | turn | bwd`` legs, and each leg stores the fields of
``minecraft_datagen.data.teco_webdataset`` (``mp4``/``image.npy``, ``action.npy`` one-hot,
``agent_pos.npy`` (T,3), ``agent_dir.npy`` (T,2)) so the Minecraft loaders decode them unchanged.
``agent_pos``/``agent_dir`` use the dead-reckon planar convention (origin at frame 0, initial
heading ``(1, 0)``, left turn = +angle) but are computed from the ground-truth simulator poses;
the absolute ``(x, y, z, yaw, pitch)`` track is kept as ``<leg>.pose_raw.npy``.
"""

import json
import tempfile
from pathlib import Path

import imageio
import numpy as np
from PIL import Image

from ..control.policy import N_ACTIONS
from ..env.blocks import CLASS_RGB, UNOBSERVED, palette_classes, palette_rgb
from ..render.camera import EYE_HEIGHT, FORWARD_OFFSET, POSE_FRAME_ALIGNMENT

# Hardcoded in Minecraft's EntityRenderer.renderWorldPass and mirrored by the patched mod.
DEPTH_Z_NEAR = 0.05


def render_distance_chunks() -> int:
    """The client's render distance, which sets the depth far plane."""
    from pathlib import Path as _P

    import minerl

    opts = _P(minerl.__file__).parent / "Malmo" / "Minecraft" / "run" / "options.txt"
    for line in opts.read_text().splitlines():
        if line.startswith("renderDistance:"):
            return int(line.split(":", 1)[1])

    raise RuntimeError("renderDistance not found in {}".format(opts))


def depth_far() -> float:
    """Far plane in blocks: ``renderDistanceChunks * 16 * sqrt(2)``."""
    return render_distance_chunks() * 16.0 * np.sqrt(2.0)


def _encode_depth(depth, far):
    """(T,H,W) float16 in blocks, with sky as ``inf``.

    Storing sky as ``inf`` matches what Memory Maze does and keeps "no geometry"
    distinguishable from a genuine distant surface. float16 is exact enough here -- the
    range is tens of blocks -- and halves the storage.

    Args:
        depth: ``(T,H,W)`` metric depth, or None.
        far: The far plane the source saturates sky at, mapped to ``inf``. Pass ``None`` for
            a source that already reports ``inf`` where it found no geometry, which is what
            the offline ray-march does -- thresholding that against a plane it never had
            would erase genuine distant surfaces.

    Returns:
        The float16 array, or None if ``depth`` was None.
    """
    if depth is None:
        return None

    d = np.asarray(depth, dtype=np.float32).astype(np.float16)
    if far is None:
        return d

    # The far-plane test runs after the cast: float16's ULP is 0.06 blocks up there, so a
    # value just inside the plane rounds back out to it, and thresholding first would leave
    # finite samples sitting at the far plane that the schema promises are ``inf``.
    return np.where(d >= np.float16(0.999 * far), np.float16(np.inf), d)


def malmo_depth_meta() -> dict:
    """Provenance for a depth track the patched Malmo mod captured live.

    The far plane and the field of view are client settings, so they are read at collection
    time and recorded per episode: change either and every stored depth map silently changes
    meaning.
    """
    from ..render.camera import fov_vertical_deg

    return {
        "source": "malmo",
        "z_near": DEPTH_Z_NEAR,
        "z_far": round(depth_far(), 4),
        "render_distance_chunks": render_distance_chunks(),
        "fov_vertical_deg": round(fov_vertical_deg(), 4),
        "inf_means": "sky: the depth buffer saturated at z_far",
    }


# What every depth track means, whichever source produced it. Stored with the depth rather
# than left to the reader, because pose_raw alone is not enough to unproject a depth map --
# the optical centre is offset from the pose, and the intrinsics are a client setting.
DEPTH_CONVENTION = {
    "units": "blocks",
    "convention": "perspective z along the view axis (not ray range)",
    "sky_value": "inf",
    "eye_height": EYE_HEIGHT,
    "forward_offset": FORWARD_OFFSET,
    "unproject": (
        "forward/right/down = render.camera.camera_basis(yaw, pitch) from pose_raw; "
        "origin = pose_raw[:3] + (0, eye_height, 0) + forward_offset * forward; "
        "point = origin + depth * (forward + x * right + y * down) with (x, y) from "
        "render.camera.pixel_offsets(H, W, fov_vertical_deg)"
    ),
}


FIELD_SCHEMA = {
    "{fwd,turn,bwd}.mp4": "H.264 leg video (mp4 mode; native res, loader decodes)",
    "{fwd,turn,bwd}.image.npy": "(T_leg,H,W,3) uint8 leg RGB (npy mode)",
    "{fwd,turn,bwd}.action.npy": "(T_leg,4) float32 one-hot (0=init/noop, 1=forward, 2=left, "
    "3=right); bwd ids are the mirrored forward ids (teleport replay). Frame 0 of fwd and of "
    "bwd were produced by no action -- a settle and a teleport -- and carry whatever "
    "json.params.init_action_id says: 0 is the init code, 1 labels them forward, which "
    "together with a pure-spin turn leg (n_turn = 180/turn_deg) leaves channel 0 unused for "
    "the whole episode so dropping it yields LoopCraft's 3-wide one-hot losslessly",
    "{fwd,turn,bwd}.agent_pos.npy": "(T_leg,3) float32 ground-truth (x, y, height) in blocks, "
    "dead-reckon planar frame, origin at episode frame 0",
    "{fwd,turn,bwd}.agent_dir.npy": "(T_leg,2) float32 ground-truth unit heading",
    "{fwd,turn,bwd}.pose_raw.npy": "(T_leg,5) float32 absolute Minecraft (x, y, z, yaw, pitch)",
    "surface_block.npy": "(H,W) uint8 top-most non-air block per world column, indexing "
    "json.surface.names; 0 = never observed. Cell [row,col] is world x = origin_x + col, "
    "z = origin_z + row, so it joins to pose_raw. Omitted unless env.grid_radius > 0",
    "canopy_block.npy": "(H,W) uint8 like surface_block but projected from above the agent, "
    "so it shows tree canopy rather than the ground beneath it; same origin and shape",
    "{fwd,turn,bwd}.depth.npy": "(T_leg,H,W) float16 metric z-depth in blocks along the view "
    "axis, inf where the ray found no geometry. Either the patched Malmo mod captured it live "
    "(env.include_depth) or it was ray-marched from world.tar afterwards; json.depth.source "
    "says which, and carries the camera model needed to unproject it against pose_raw",
    "{fwd,turn,bwd}.seen_mask.npy": "(T_leg,H,W) uint8 0 = surface the fwd leg never saw, "
    "1 = surface it saw, 2 = no geometry (sky); see json.seen_mask for the codes and the "
    "camera model. Omitted unless the rollout computed it",
    "surface_height.npy": "(H,W) int16 absolute world y of the top-most solid block per "
    "column, -32768 = unresolved; same origin and shape as surface_block",
    "world.tar": "the episode's Minecraft world save (level.dat + region/*.mca), tarred. "
    "This is the map itself, block for block, so the world can be rebuilt and re-rendered "
    "offline from any viewpoint -- Minecraft worldgen lives in the Java client and cannot "
    "be reproduced from the seed alone. ~1-3 MB. Omitted unless env.keep_world",
    "json": "per-episode metadata: leg frame counts, seed, turn/retrace stats, params; "
    "surface (origin_xz, names, rgb, classes, radius, lag) when terrain was captured; "
    "world (level.dat seed, spawn, generator) when the world was captured",
}


def planar_tracks(pose):
    """Ground-truth planar ``(pos3, heading)`` in the dead-reckon convention.

    ``pose`` is (T,5) absolute ``(x, y_up, z, yaw_deg, pitch_deg)``. The planar
    frame puts episode frame 0 at the origin facing ``(1, 0)`` with left turns
    rotating counter-clockwise (matching ``teco_webdataset.dead_reckon``), and
    column 2 carries the true height relative to frame 0 (terrain + jump arcs).
    """
    x, y_up, z = pose[:, 0], pose[:, 1], pose[:, 2]
    yaw = np.unwrap(np.deg2rad(pose[:, 3]))
    # Minecraft yaw: 0 faces +z, a left turn decreases yaw; heading = (-sin, cos)
    # in world (x, z). psi = -(yaw - yaw0) makes a left turn positive.
    psi = -(yaw - yaw[0])
    e1 = np.array([-np.sin(yaw[0]), np.cos(yaw[0])])  # world heading at frame 0
    e2 = np.array([np.cos(yaw[0]), np.sin(yaw[0])])  # left-turn direction
    d = np.stack([x - x[0], z - z[0]], axis=1)
    pos = np.stack([d @ e1, d @ e2, y_up - y_up[0]], axis=1)
    head = np.stack([np.cos(psi), np.sin(psi)], axis=1)
    return pos.astype(np.float32), head.astype(np.float32)


# libx264 CRF for the leg videos (imageio's quality=q maps to crf=int((1 - q/10) * 51)).
DEFAULT_CRF = 15


def encode_mp4(frames, fps=20, crf=DEFAULT_CRF):
    """Encode (T,H,W,3) uint8 frames to in-memory H.264 mp4 bytes.

    Args:
        frames: The leg's RGB frames.
        fps: Frame rate written into the container.
        crf: libx264 constant rate factor, 0 (lossless) to 51 (worst). Lower is bigger and
            sharper. LoopCraft's own collector leaves libx264 at its default of 23.

    Returns:
        The encoded mp4 as bytes.
    """
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "leg.mp4"
        imageio.mimwrite(
            path,
            list(frames),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            output_params=["-crf", str(int(crf))],
        )
        return path.read_bytes()


def resize_video(frames, image_hw):
    """LANCZOS-resize (T,H,W,3) uint8 frames (no-op if ``image_hw`` is None/same)."""
    if image_hw is None or tuple(image_hw) == frames.shape[1:3]:
        return np.ascontiguousarray(frames)

    h, w = int(image_hw[0]), int(image_hw[1])
    out = [np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in frames]
    return np.ascontiguousarray(np.stack(out), dtype=np.uint8)


def _leg_slices(episode):
    n_f, n_t = int(episode["n_forward"]), int(episode["n_turn"])
    return {"fwd": slice(0, n_f), "turn": slice(n_f, n_f + n_t), "bwd": slice(n_f + n_t, None)}


def retrieval_sample_dict(
    key,
    episode,
    params,
    image_format="mp4",
    image_hw=None,
    video_crf=DEFAULT_CRF,
    store_depth=True,
):
    """Build the WebDataset sample dict for one rollout episode.

    Args:
        key: The sample ``__key__``.
        episode: A ``rollout.rollout_episode`` dict.
        params: Config snapshot stored in the metadata (policy/env knobs).
        image_format: ``"mp4"`` (H.264 bytes per leg) or ``"npy"`` (uint8 frames).
        image_hw: npy mode only -- stored resolution (None = native).
        video_crf: mp4 mode only -- libx264 CRF for the leg videos; see :func:`encode_mp4`.
        store_depth: Write ``{leg}.depth.npy``. The seen mask is derived from depth, so
            turning this off keeps the mask while dropping most of a shard's bytes.
    """
    if image_format not in ("mp4", "npy"):
        raise ValueError(f"image_format must be 'mp4' or 'npy', got {image_format!r}")

    rgb = episode["rgb"]
    pose = episode["pose"]
    # A depth track that came from Malmo saturates sky at the client's far plane; one that
    # was ray-marched offline already reports inf. The episode says which it is holding.
    depth_meta = dict(episode.get("depth_meta") or {})
    if episode.get("depth") is not None and not depth_meta:
        depth_meta = malmo_depth_meta()

    depth = _encode_depth(
        episode.get("depth"), depth_far() if depth_meta.get("source") == "malmo" else None
    )
    seen = episode.get("seen_mask")
    seen = None if seen is None else np.asarray(seen, dtype=np.uint8)
    onehot = np.eye(N_ACTIONS, dtype=np.float32)[np.clip(episode["action_ids"], 0, N_ACTIONS - 1)]
    pos, head = planar_tracks(pose)

    sample = {"__key__": key}
    for leg, sl in _leg_slices(episode).items():
        # A walk-only episode (n_turn == n_return == 0) has no turn or bwd members at all,
        # rather than empty ones: there is no zero-frame mp4, and the loaders already treat
        # a missing leg as absent.
        if rgb[sl].shape[0] == 0:
            continue

        if image_format == "mp4":
            sample[f"{leg}.mp4"] = encode_mp4(rgb[sl], crf=video_crf)
        else:
            sample[f"{leg}.image.npy"] = resize_video(rgb[sl], image_hw)
        sample[f"{leg}.action.npy"] = onehot[sl]
        sample[f"{leg}.agent_pos.npy"] = pos[sl]
        sample[f"{leg}.agent_dir.npy"] = head[sl]
        sample[f"{leg}.pose_raw.npy"] = pose[sl].astype(np.float32)
        if depth is not None and store_depth:
            sample[f"{leg}.depth.npy"] = depth[sl]
        if seen is not None:
            sample[f"{leg}.seen_mask.npy"] = seen[sl]

    sample["json"] = {
        "seed": episode["seed"],
        "n_frames": int(rgb.shape[0]),
        "n_forward": episode["n_forward"],
        "n_turn": episode["n_turn"],
        "n_return": episode["n_return"],
        "n_brake": episode["n_brake"],
        "n_spin": episode["n_spin"],
        "turn_sign": episode["turn_sign"],
        "retrace_err": round(episode["retrace_err"], 4),
        "retrace_err_mean": round(episode["retrace_err_mean"], 4),
        # Ground-plane path length the builder gated on (min_walk_length), when it did.
        **(
            {"walk_length": round(float(episode["walk_length"]), 3)}
            if "walk_length" in episode
            else {}
        ),
        "image_hw": list(rgb.shape[1:3] if image_format == "mp4" else (image_hw or rgb.shape[1:3])),
        **({"video_crf": int(video_crf)} if image_format == "mp4" else {}),
        # Records which pose/frame convention pose_raw follows (see render.camera).
        "pose_frame_alignment": POSE_FRAME_ALIGNMENT,
        "params": params,
    }

    world = episode.get("world")
    if world:
        sample["world.tar"] = world
        # The level.dat seed is the check that this world is the one the episode ran in:
        # it should equal json.seed. Worth storing rather than recomputing, since reading it
        # back means unpacking the archive.
        sample["json"]["world"] = dict(episode.get("world_meta") or {})

    # Only when the planes ship: the block is the recipe for unprojecting them, and it would
    # describe an array that is not in the sample otherwise.
    if depth is not None and store_depth:
        sample["json"]["depth"] = {**DEPTH_CONVENTION, **depth_meta}

    if seen is not None:
        from ..render.camera import EYE_HEIGHT, FORWARD_OFFSET, fov_vertical_deg
        from ..render.visibility import ABS_TOL, NO_GEOMETRY, REL_TOL, SEEN, UNSEEN

        # Occlusion is settled against the reference frames' own depth (no world model ships
        # with an episode), so the tolerances are part of what the mask means and ride along.
        sample["json"]["seen_mask"] = {
            "codes": {"unseen": UNSEEN, "seen": SEEN, "no_geometry": NO_GEOMETRY},
            "reference": "fwd",
            "occlusion": "z-buffer against the reference depth",
            "abs_tol": ABS_TOL,
            "rel_tol": REL_TOL,
            "fov_vertical_deg": round(fov_vertical_deg(), 4),
            "eye_height": EYE_HEIGHT,
            "forward_offset": FORWARD_OFFSET,
        }

    if "surface_block" in episode:
        raster = np.asarray(episode["surface_block"], dtype=np.uint8)
        names = list(episode["surface_names"])
        sample["surface_block.npy"] = raster
        if "canopy_block" in episode:
            sample["canopy_block.npy"] = np.asarray(episode["canopy_block"], dtype=np.uint8)
        if "surface_height" in episode:
            sample["surface_height.npy"] = np.asarray(episode["surface_height"], dtype=np.int16)
        # Ids are assigned in first-seen order per process, so the names list has to ride
        # along with the raster; colour is by name, and stored so a consumer needs no
        # Minecraft install to draw the map.
        sample["json"]["surface"] = dict(
            episode.get("surface_meta", {}),
            origin_xz=[int(episode["surface_origin"][0]), int(episode["surface_origin"][1])],
            shape=[int(raster.shape[0]), int(raster.shape[1])],
            names=names,
            rgb=palette_rgb(names),
            # Per-class colours as well as per-block ones; figures colour by class.
            classes=palette_classes(names),
            class_rgb={k: list(v) for k, v in CLASS_RGB.items()},
            radius=int(episode["surface_radius"]),
            unobserved=UNOBSERVED,
        )

    return sample


def write_sidecar(local_dir, sidecar):
    """Write ``dataset.json`` next to the shards."""
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    (Path(local_dir) / "dataset.json").write_text(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    # Structural smoke test over built shards:
    #   .venv/bin/python -m minecraft_datagen.data.retrieval_webdataset <shard.tar> [more.tar ...]
    # Checks leg decoding, frame counts and resolution, spin structure, unused channel 0 and retrace.
    import io
    import sys
    import tarfile

    from ..control.steer import wrap_deg

    for path in sys.argv[1:]:
        with tarfile.open(path) as tar:
            samples = {}
            for m in tar.getmembers():
                key, field = m.name.split(".", 1)
                samples.setdefault(key, {})[field] = tar.extractfile(m).read()
        for key, s in sorted(samples.items()):
            meta = json.loads(s["json"])
            n_f, n_t, n_r = meta["n_forward"], meta["n_turn"], meta["n_return"]
            legs, acts = {}, {}
            for leg, n in (("fwd", n_f), ("turn", n_t), ("bwd", n_r)):
                if n == 0:
                    assert not any(k.startswith(leg + ".") for k in s), (key, leg, "members")
                    continue

                pose = np.load(io.BytesIO(s[f"{leg}.pose_raw.npy"]))
                act = np.load(io.BytesIO(s[f"{leg}.action.npy"]))
                assert pose.shape == (n, 5) and act.shape == (n, N_ACTIONS), (
                    key,
                    leg,
                    pose.shape,
                    act.shape,
                )
                if f"{leg}.mp4" in s:
                    frames = imageio.mimread(
                        io.BytesIO(s[f"{leg}.mp4"]), format="mp4", memtest=False
                    )
                    assert len(frames) == n, (key, leg, len(frames), n)
                    assert tuple(frames[0].shape[:2]) == tuple(meta["image_hw"]), (
                        key,
                        leg,
                        frames[0].shape,
                        meta["image_hw"],
                    )
                else:
                    assert np.load(io.BytesIO(s[f"{leg}.image.npy"])).shape[0] == n
                if f"{leg}.seen_mask.npy" in s:
                    m = np.load(io.BytesIO(s[f"{leg}.seen_mask.npy"]))
                    d = np.load(io.BytesIO(s[f"{leg}.depth.npy"]))
                    codes = set(meta["seen_mask"]["codes"].values())
                    assert m.dtype == np.uint8 and m.shape == d.shape, (key, leg, m.shape, d.shape)
                    assert set(np.unique(m).tolist()) <= codes, (key, leg, np.unique(m))
                    # no_geometry must be exactly the depth's sky, or downstream metrics
                    # would be masking pixels the depth says carry a surface.
                    sky = m == meta["seen_mask"]["codes"]["no_geometry"]
                    assert np.array_equal(sky, ~np.isfinite(d)), (key, leg)
                legs[leg] = pose
                acts[leg] = act

            params = meta.get("params") or {}
            env_params = params.get("env") or {}
            # When the rollout reduced frames on the way in, the stored size is the size the
            # config asked for -- not merely self-consistent with the metadata.
            store = env_params.get("store_resolution")
            if store is not None:
                assert tuple(meta["image_hw"]) == (store, store), (key, meta["image_hw"], store)

            # The spin is n_spin real turn steps of turn_deg summing to 180, with the brake
            # and hold frames holding yaw. Measured across the fwd|turn seam, since the turn
            # leg's first frame is produced by the rotation block's first command.
            turn_deg = float(params["policy"]["turn_deg"])
            if n_t:
                n_b, n_s = int(meta["n_brake"]), int(meta["n_spin"])
                d_turn = wrap_deg(
                    np.diff(np.concatenate([legs["fwd"][-1:, 3], legs["turn"][:, 3]]))
                )
                spin, held = d_turn[n_b : n_b + n_s], np.r_[d_turn[:n_b], d_turn[n_b + n_s :]]
                assert np.abs(np.abs(spin) - turn_deg).max() < 1e-3, (key, spin)
                assert abs(abs(spin.sum()) - 180.0) < 1e-3, (key, spin.sum())
                # held is empty for a pure spin (n_turn == n_spin), which is exactly the
                # LoopCraft recipe -- so this cannot go through .max() unguarded.
                assert held.size == 0 or np.abs(held).max() < 1e-3, (key, held)

            # A shard that labels its action-less frames forward must leave one-hot channel 0
            # empty -- the invariant that makes the 4 -> 3 remap lossless. It needs both
            # init_action_id 1 and a pure spin, so it is checked rather than inferred.
            if int(params.get("init_action_id", 0)) == 1:
                for leg, a in acts.items():
                    assert a[:, 0].max() == 0.0, (key, leg, "action id 0 present")

            # Every forward-leg yaw step should be exactly its own action's camera delta.
            ids = acts["fwd"].argmax(1)
            step_err = np.abs(
                wrap_deg(np.diff(legs["fwd"][:, 3]))
                - np.array([0.0, 0.0, -turn_deg, turn_deg])[ids[1:]]
            ).max()
            mix = {a: round(float((ids == a).mean()), 3) for a in (1, 2, 3)}

            pos_err = yaw_err = float("nan")  # a walk-only shard has no return to check
            if n_r:
                want = legs["fwd"][::-1][:n_r]
                pos_err = np.linalg.norm(legs["bwd"][:, :3] - want[:, :3], axis=1).max()
                # |wrap(delta - 180)|: zero when the bwd yaw is the fwd yaw + 180.
                delta = legs["bwd"][:, 3] - want[:, 3]
                yaw_err = np.abs(delta % 360.0 - 180.0).max()
            print(
                f"{Path(path).name}/{key}\tT={n_f}+{n_t}+{n_r}\thw={meta['image_hw']}"
                f"\tretrace_pos={pos_err:.4f}\tretrace_yaw={yaw_err:.3f}"
                f"\tjson_err={meta['retrace_err']:.4f}"
                f"\tfwd_mix={mix}\tfwd_yaw_err={step_err:.4f}"
            )
    print("shard structure OK")

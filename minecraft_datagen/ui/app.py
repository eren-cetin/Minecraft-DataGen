"""Author retrieval episodes by hand (``mc-ui``), two ways.

- Generate: roll out a whole episode with ``HopPolicy`` from a seed and policy knobs, inspect
  it, then keep or reroll.
- Drive: walk the forward leg yourself, one tick per keypress (`W` forward, `A`/`D` turn, `S`
  stand); turn, return leg, retrace check and world capture stay automatic.

Both run the same `rollout.episode` phases and write the same shard format. Hosts one live
Minecraft instance in-process, so it must run under the headless wrapper::

    bash scripts/run_headless.sh -m minecraft_datagen.ui.app

Environment knobs are fixed when that instance launches; only trajectory knobs vary.
"""

from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from ..data.retrieval_webdataset import DEFAULT_CRF, retrieval_sample_dict
from ..data.webdataset_io import append_sample
from ..env.world_save import unpack
from ..render import voxel
from ..visualization.topdown_svg import topdown_svg

log = logging.getLogger(__name__)

app = FastAPI(title="Minecraft Trajectory Studio")

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_STATIC = Path(__file__).resolve().parent / "static"

LEGS = ("fwd", "turn", "bwd")

CFG = {
    "out_dir": "outputs/manual_data",
    "shard": "train-000000.tar",
    "view_px": 640,
    "max_px": 1600,
    "jpeg_quality": 85,
    "margin": 24,
    "below": 14,
    "above": 30,
    "topdown_cell": 10,
    "map_margin": 10,
    # Ceiling on a hand-driven forward leg. Frames are held in memory until the walk is
    # finished, so at 128px this is about 60 MB -- generous, but not unbounded.
    "drive_max_frames": 1200,
    # The retrace error mc-build-retrieval rejects at. mc-ui only reports it, so a walk that
    # retraces badly (usually a steep descent) is visible before it is kept.
    "max_retrace_err": 0.5,
    # libx264 CRF of the kept leg videos; the collector's default.
    "video_crf": DEFAULT_CRF,
    "topdown_line_width": 0.3,
    "depth": {
        # Ray-march a depth map per frame from the episode's own world save when it is kept.
        # Independent of env.include_depth: that captures depth live and needs the patched
        # jar, this reconstructs it afterwards and needs only the world. Live depth wins
        # when both are available.
        "render_on_keep": True,
        # Blocks of world loaded around the walk for the march; 96 covers Malmo's 90.5-block
        # far plane (renderDistanceChunks 4 * 16 * sqrt(2)).
        "margin": 96,
        # Height of the loaded box above the walk, to catch the tree canopy the agent looks
        # up into. Below it, the walk's own floor plus a few blocks is enough.
        "above": 48,
        "below": 8,
        # Intersect the real cross quads of flowers and grass, as the game's own depth pass
        # does. Costs about twice the march.
        "vegetation": True,
    },
    # Apex-to-rim distance of a pinned camera's frustum, in blocks; small because the 130-deg
    # rim is ~4.3x this across.
    "frustum_size": 0.45,
    # Overlay stroke in pixels, so it does not scale with the render.
    "line_width": 1.5,
    "env": {
        "resolution": 128,
        "biomes": [6],
        "grid_radius": 0,
        "canopy_up": 16,
        "height_radius": 10,
        "height_span": 8,
        "include_depth": False,
        "keep_world": True,
        "n_settle": 30,
    },
    "trajectory": {
        "n_forward": 101,
        "n_turn": 21,
        "n_return": 101,
        "turn_jump": True,
        "turn_sign": 0,
        "frame_lag": 1,
        "policy": {
            "prob_forward": 0.9,
            "action_repeat": 5,
            "max_consec_fwd": 50,
            "turn_deg": 20.0,
        },
    },
}

# The live Minecraft instance, the one episode waiting to be kept or dropped, and the
# in-progress hand-driven walk. A drive and a pending episode are mutually exclusive:
# both own the env, and starting either abandons the other.
_ENV = None
_PENDING = {}
_DRIVE = {}


class GenerateRequest(BaseModel):
    """Trajectory knobs for one episode; environment knobs are fixed at launch."""

    seed: int = 1000
    n_forward: Optional[int] = None
    n_turn: Optional[int] = None
    n_return: Optional[int] = None
    prob_forward: Optional[float] = None
    action_repeat: Optional[int] = None
    max_consec_fwd: Optional[int] = None
    turn_deg: Optional[float] = None


class ViewModel(BaseModel):
    """A free-camera pose."""

    lookat: List[float] = [0.0, 0.0, 0.0]
    distance: float = 60.0
    azimuth: float = 45.0
    elevation: float = -35.0
    fovy: float = voxel.DEFAULT_FOVY_DEG


class OrbitRequest(BaseModel):
    """One orbit render of the pending episode."""

    view: ViewModel
    px: int = 512
    frame: Optional[int] = None
    show_path: bool = True
    show_current: bool = True
    vegetation: bool = True


class FrameRequest(BaseModel):
    """One recorded frame of the pending episode."""

    frame: int = 0
    px: int = 224


class DriveStartRequest(BaseModel):
    """Open a hand-driven walk in a fresh world.

    ``n_forward`` is deliberately absent: a driven leg is however long it is driven. The
    turn and return knobs still apply, and are taken from the same form the generate path
    uses so the two workflows do not silently disagree about them.
    """

    seed: int = 1000
    n_turn: Optional[int] = None
    # None means retrace the whole walk, which is the point of driving one: a partial
    # return leaves the agent stranded partway back to where it set off.
    n_return: Optional[int] = None
    turn_deg: Optional[float] = None


class DriveStepRequest(BaseModel):
    """One tick of a hand-driven walk."""

    action: str = "noop"
    px: int = 224


class KeepRequest(BaseModel):
    """Append the pending episode to a shard."""

    out_dir: Optional[str] = None
    shard: Optional[str] = None


# Launch prerequisites, checked up front so a missing one fails with a clear message.
_WRAPPER = "bash scripts/run_headless.sh -m minecraft_datagen.ui.app"


def preflight() -> list:
    """List the reasons a Minecraft launch would fail from this process, in plain words."""
    import os
    import shutil

    missing = []
    if shutil.which("java") is None:
        missing.append("no `java` on PATH (needs java 8)")

    if not os.environ.get("DISPLAY"):
        missing.append("no DISPLAY (needs an X server; the wrapper uses xvfb-run)")

    if os.environ.get("LIBGL_ALWAYS_INDIRECT"):
        # Some clusters set this globally in /etc/environment; modern Xorg rejects indirect
        # contexts, so every GL client dies at X_GLXCreateNewContext.
        missing.append("LIBGL_ALWAYS_INDIRECT is set (forces indirect GLX, which Xorg rejects)")

    if shutil.which("xrandr") is None:
        missing.append("no `xrandr` (LWJGL2 shells out to it; a copy lives in vendor/bin)")

    return missing


def _get_env():
    """Return the live Minecraft instance, launching it on first use.

    Held for the process's life, like ``mc-build-retrieval``'s ``_ENV``: a launch is minutes,
    and every generate reuses it.
    """
    global _ENV
    if _ENV is None:
        import gym

        from ..env.spec import RetrievalExplore

        env_cfg = CFG["env"]
        r = int(env_cfg["resolution"])
        spec = RetrievalExplore(
            resolution=(r, r),
            biomes=list(env_cfg["biomes"]),
            grid_radius=int(env_cfg.get("grid_radius", 0)),
            canopy_up=int(env_cfg.get("canopy_up", 16)),
            height_radius=int(env_cfg.get("height_radius", 10)),
            height_span=int(env_cfg.get("height_span", 8)),
            include_depth=bool(env_cfg.get("include_depth", False)),
            keep_world=bool(env_cfg.get("keep_world", True)),
        )
        try:
            spec.register()
        except Exception:  # already registered in this process
            pass

        problems = preflight()
        if problems:
            raise HTTPException(
                503,
                "cannot launch Minecraft from this process: {}. Start the studio through "
                "the headless wrapper instead:\n    {}".format("; ".join(problems), _WRAPPER),
            )

        log.info("launching Minecraft (resolution %d, keep_world %s)", r, env_cfg["keep_world"])

        # The first reset copies ~14k files out of the venv before Java starts; report it.
        from ..env.launch_progress import watch_instance_copy

        watch_instance_copy(log)

        try:
            _ENV = gym.make(spec.name)
        except Exception as exc:
            # Malmo reports a dead client as EOFError carrying the whole forge config dump;
            # keep the last line, which is the actual cause, and drop the rest.
            tail = str(exc).strip().splitlines()
            reason = next((ln for ln in reversed(tail) if ln.strip()), str(exc))
            raise HTTPException(
                503,
                "Minecraft failed to start: {}\nTry the headless wrapper:\n    {}".format(
                    reason.strip(), _WRAPPER
                ),
            ) from exc

    return _ENV


def _traj(req: GenerateRequest) -> dict:
    """Return the trajectory config for one generate: defaults with request overrides."""
    import copy

    traj = copy.deepcopy(CFG["trajectory"])
    traj["env"] = dict(CFG["env"])
    for key in ("n_forward", "n_turn", "n_return"):
        if getattr(req, key) is not None:
            traj[key] = int(getattr(req, key))

    for key in ("prob_forward", "action_repeat", "max_consec_fwd", "turn_deg"):
        if getattr(req, key) is not None:
            traj["policy"][key] = getattr(req, key)

    return traj


def _leg_spans(episode) -> list:
    """Return the leg spans on the flat frame axis."""
    counts = [int(episode["n_forward"]), int(episode["n_turn"]), int(episode["n_return"])]
    spans, at = [], 0
    for name, n in zip(LEGS, counts):
        spans.append({"name": name, "start": at, "stop": at + n})
        at += n

    return spans


def _viz_episode(episode, spans) -> dict:
    """Return the episode in the shape the top-down figure wants.

    ``rollout_episode`` returns one flat frame axis; the figures take per-leg dicts, the same
    split :func:`retrieval_sample_dict` writes into the shard.
    """
    pose = np.asarray(episode["pose"], dtype=np.float64)
    out = {
        "key": "pending",
        "meta": {
            "seed": episode["seed"],
            "n_frames": int(len(pose)),
            "n_forward": episode["n_forward"],
            "n_turn": episode["n_turn"],
            "n_return": episode["n_return"],
        },
    }
    for span in spans:
        out[span["name"]] = {"pose_raw": pose[span["start"] : span["stop"]]}

    return out


def _pending():
    if not _PENDING:
        raise HTTPException(409, "nothing generated yet")

    return _PENDING


def _box(poses):
    lo_xz = np.floor(poses[:, [0, 2]].min(0)).astype(int) - int(CFG["margin"])
    hi_xz = np.ceil(poses[:, [0, 2]].max(0)).astype(int) + int(CFG["margin"])
    y_lo = max(int(np.floor(poses[:, 1].min())) - int(CFG["below"]), 0)
    y_hi = min(int(np.ceil(poses[:, 1].max())) + int(CFG["above"]), 255)
    return (int(lo_xz[0]), y_lo, int(lo_xz[1])), (int(hi_xz[0]), y_hi, int(hi_xz[1]))


def _encode(rgb, fmt="jpeg", quality=85):
    from PIL import Image

    buf = io.BytesIO()
    img = Image.fromarray(np.asarray(rgb))
    if fmt == "png":
        img.save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    img.save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue(), "image/jpeg"


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the authoring page."""
    return (_STATIC / "index.html").read_text()


@app.get("/api/config")
async def api_config():
    """Return the form defaults, plus the palettes the preview needs."""
    return {
        "out_dir": CFG["out_dir"],
        "shard": CFG["shard"],
        "view_px": CFG["view_px"],
        "max_px": CFG["max_px"],
        "env": CFG["env"],
        "trajectory": CFG["trajectory"],
        "leg_colors": {k: voxel.color_hex(v) for k, v in voxel.LEG_COLORS.items()},
        "pending": bool(_PENDING),
        "driving": bool(_DRIVE),
        "drive_max_frames": CFG["drive_max_frames"],
        "depth": CFG["depth"],
        "max_retrace_err": CFG["max_retrace_err"],
    }


def _set_pending(episode, traj) -> dict:
    """Install a finished episode as the pending one and describe it to the browser.

    Shared by the generated and hand-driven paths so both produce the same `_PENDING`
    shape, and the preview, top-down, orbit, keep and discard endpoints need no idea which
    workflow made the episode.
    """
    spans = _leg_spans(episode)
    pose = np.asarray(episode["pose"], dtype=np.float64)
    _PENDING.clear()
    _PENDING.update(
        {
            "episode": episode,
            "traj": traj,
            "spans": spans,
            "poses": pose,
            "viz": _viz_episode(episode, spans),
            "world": None,
            "world_dir": None,
            "holder": None,
        }
    )

    return {
        "seed": int(episode["seed"]),
        "n_frames": int(len(pose)),
        "legs": spans,
        "retrace_err": round(float(episode["retrace_err"]), 4),
        "retrace_err_mean": round(float(episode["retrace_err_mean"]), 4),
        "fwd_displacement": round(float(episode["fwd_displacement"]), 3),
        "has_world": bool(episode.get("world")),
        "world_mb": round(len(episode.get("world") or b"") / 1e6, 2),
        "world_seed": (episode.get("world_meta") or {}).get("seed"),
    }


@app.post("/api/generate")
async def api_generate(req: GenerateRequest):
    """Roll out one episode and hold it for inspection.

    Replaces whatever was pending: generating again is how you discard a bad sample without
    thinking about it.
    """
    from ..rollout.episode import EpisodeAborted, rollout_episode

    traj = _traj(req)
    env = _get_env()
    _DRIVE.clear()  # both own the env; generating abandons a half-driven walk
    try:
        episode = rollout_episode(env, int(req.seed), traj)
    except EpisodeAborted as exc:
        raise HTTPException(422, "episode aborted: {}".format(exc)) from exc

    return _set_pending(episode, traj)


def _drive():
    """Return the live hand-driven walk, or raise a 409."""
    if not _DRIVE:
        raise HTTPException(409, "no walk in progress; start one first")

    return _DRIVE


def _drive_frame(session, px: int):
    """Encode the latest frame of a walk as JPEG bytes."""
    frame = session["frames"][-1]
    px = min(int(px), int(CFG["max_px"]))
    if px != frame.shape[0]:
        from PIL import Image

        img = Image.fromarray(np.asarray(frame))
        resample = Image.NEAREST if px > img.width and px % img.width == 0 else Image.LANCZOS
        frame = np.asarray(img.resize((px, px), resample))

    return _encode(frame, "jpeg", CFG["jpeg_quality"])


def _drive_headers(session) -> dict:
    """Return the frame count and current pose, for the browser's readout."""
    pose = session["raw"][-1]
    return {
        "X-Frames": str(len(session["frames"])),
        "X-Pose": ",".join("{:.2f}".format(float(v)) for v in pose),
    }


@app.post("/api/drive/start")
async def api_drive_start(req: DriveStartRequest):
    """Open a hand-driven walk: new world, settled agent, one frame recorded.

    Takes about as long as a generate's opening does -- a world reset plus the settle -- and
    then every step is a single tick.
    """
    from ..rollout.episode import EpisodeAborted, begin_episode

    traj = _traj(
        GenerateRequest(
            seed=req.seed,
            n_turn=req.n_turn,
            n_return=req.n_return,
            turn_deg=req.turn_deg,
        )
    )
    # Unless a length was asked for, drop the configured one so finish_episode retraces the
    # whole walk. The config's n_return is sized for a 101-frame generated leg and means
    # nothing for a walk whose length is decided by when you stop holding W.
    if req.n_return is None:
        traj["n_return"] = None

    env = _get_env()
    _PENDING.clear()  # both own the env
    _DRIVE.clear()
    try:
        session = begin_episode(env, int(req.seed), traj)
    except EpisodeAborted as exc:
        raise HTTPException(422, "episode aborted during settle: {}".format(exc)) from exc

    _DRIVE.update({"session": session, "traj": traj, "seed": int(req.seed)})
    log.info("drive: opened walk in world %s", req.seed)
    return {
        "seed": int(req.seed),
        "n_frames": len(session["frames"]),
        "pose": [round(float(v), 3) for v in session["raw"][-1]],
        "max_frames": int(CFG["drive_max_frames"]),
        "turn_deg": float(traj["policy"]["turn_deg"]),
    }


@app.get("/api/drive/view")
async def api_drive_view(px: int = 224):
    """Return the current frame of the walk, for the first paint after starting."""
    drive = _drive()
    body, media = _drive_frame(drive["session"], px)
    return Response(content=body, media_type=media, headers=_drive_headers(drive["session"]))


@app.post("/api/drive/step")
async def api_drive_step(req: DriveStepRequest):
    """Advance the walk by one tick and return the new view.

    Raw JPEG rather than base64 for the same reason /api/orbit uses it: this is the
    interactive path, and it runs once per held-key round trip.
    """
    from ..control.policy import drive_action
    from ..rollout.episode import EpisodeAborted, step_episode

    drive = _drive()
    session = drive["session"]
    if len(session["frames"]) >= int(CFG["drive_max_frames"]):
        raise HTTPException(
            422,
            "walk has reached drive_max_frames ({}); finish it".format(CFG["drive_max_frames"]),
        )

    try:
        action, action_id = drive_action(req.action, float(drive["traj"]["policy"]["turn_deg"]))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    try:
        step_episode(session, action, action_id)
    except EpisodeAborted as exc:
        _DRIVE.clear()
        raise HTTPException(422, "the agent died: {}".format(exc)) from exc

    body, media = _drive_frame(session, req.px)
    return Response(content=body, media_type=media, headers=_drive_headers(session))


def _live_terrain(viz, session) -> bool:
    """Fuse the per-tick terrain grids collected so far onto a viz episode.

    The finished map is drawn from the captured world, which does not exist until the walk
    ends, so during a walk Malmo's agent-centred terrain windows are stitched into a
    world-coordinate raster by `rollout.surface`.

    Returns:
        True if a raster was produced; False when the walk is too short or the env was built
        without ``grid_radius``.
    """
    from ..data.retrieval_webdataset import CLASS_RGB, palette_classes, palette_rgb
    from ..env.blocks import NO_HEIGHT, UNOBSERVED, block_names
    from ..rollout.surface import DEFAULT_LAG, aligned, build_height_map, build_map

    radius = int(session["grid_radius"])
    usable = [(g, p) for g, p in session["windows"] if g is not None]
    if radius <= 0 or not usable:
        return False

    centres = np.asarray([p for _, p in usable])
    surface = np.asarray([g["surface"] for g, _ in usable])
    canopy = np.asarray([g["canopy"] for g, _ in usable])
    heights = np.asarray([g["height"] for g, _ in usable])

    # The measured lag needs the whole walk to separate its candidates, and half a walk
    # would give a different answer every redraw. The documented default holds until
    # finish_episode measures it properly for the stored raster.
    raster, origin, meta = build_map(surface, centres, radius, DEFAULT_LAG)
    if raster is None:
        return False

    viz["surface_block"] = raster
    can, can_origin, _ = build_map(canopy, centres, radius, DEFAULT_LAG)
    if can is not None:
        viz["canopy_block"] = aligned(can, can_origin, raster.shape, origin)

    height_radius = int(session["traj"]["env"].get("height_radius", 10))
    hgt, h_origin, _ = build_height_map(
        heights, centres, height_radius, DEFAULT_LAG, no_height=NO_HEIGHT
    )
    if hgt is not None:
        viz["surface_height"] = aligned(hgt, h_origin, raster.shape, origin, fill=NO_HEIGHT)

    names = block_names()
    viz["meta"]["surface"] = dict(
        meta,
        origin_xz=[int(origin[0]), int(origin[1])],
        shape=[int(raster.shape[0]), int(raster.shape[1])],
        names=names,
        rgb=palette_rgb(names),
        classes=palette_classes(names),
        class_rgb={k: list(v) for k, v in CLASS_RGB.items()},
        radius=radius,
        unobserved=UNOBSERVED,
    )
    return True


@app.get("/api/drive/topdown")
async def api_drive_topdown():
    """Return the map of the walk so far, redrawn as the agent moves.

    Terrain comes from the fused per-tick grids rather than the world save, which is not
    written until the walk is finished. With ``env.grid_radius`` at 0 there are no grids and
    the map is the trajectory alone -- still useful for the shape of the walk, but bare.
    """
    drive = _drive()
    session = drive["session"]
    poses = np.asarray(session["poses"], dtype=np.float64)
    viz = {
        "key": "walking",
        "meta": {
            "seed": session["seed"],
            "n_frames": int(len(poses)),
            "n_forward": int(len(poses)),
            "n_turn": 0,
            "n_return": 0,
        },
        # Only the outbound leg exists yet; the figure skips legs with no poses.
        "fwd": {"pose_raw": poses},
        "turn": {"pose_raw": poses[:0]},
        "bwd": {"pose_raw": poses[:0]},
    }
    terrain = _live_terrain(viz, session)
    svg = topdown_svg(
        viz,
        cell=int(CFG["topdown_cell"]),
        legs=("fwd",),
        line_width=float(CFG["topdown_line_width"]),
        legend=False,
    )
    return {"svg": svg, "frames": int(len(poses)), "terrain": terrain}


@app.post("/api/drive/finish")
async def api_drive_finish():
    """Close the walk: turn, retrace it, capture the world, hold it for keep or discard.

    From here the episode is indistinguishable from a generated one -- same assembly code,
    same `_PENDING` shape -- so the preview and keep flow need no special case.
    """
    from ..rollout.episode import EpisodeAborted, finish_episode

    drive = _drive()
    try:
        episode = finish_episode(drive["session"])
    except EpisodeAborted as exc:
        _DRIVE.clear()
        raise HTTPException(422, "episode aborted while finishing: {}".format(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    traj = drive["traj"]
    _DRIVE.clear()
    payload = _set_pending(episode, traj)
    log.info("drive: finished a %d-frame walk", payload["n_frames"])
    return payload


@app.post("/api/drive/cancel")
async def api_drive_cancel():
    """Abandon the walk. The env is left mid-mission; the next start resets it anyway."""
    _drive()
    _DRIVE.clear()
    return {"driving": False}


@app.post("/api/frame")
async def api_frame(req: FrameRequest):
    """Return one recorded frame of the pending episode."""
    pending = _pending()
    rgb = pending["episode"]["rgb"]
    i = int(np.clip(req.frame, 0, len(rgb) - 1))
    frame = rgb[i]
    px = min(int(req.px), int(CFG["max_px"]))
    if px != frame.shape[0]:
        from PIL import Image

        img = Image.fromarray(frame)
        resample = Image.NEAREST if px > img.width and px % img.width == 0 else Image.LANCZOS
        frame = np.asarray(img.resize((px, px), resample))

    body, media = _encode(frame, "jpeg", CFG["jpeg_quality"])
    return Response(content=body, media_type=media, headers={"X-Frame": str(i)})


def _map_crop(ids, lo, poses, margin):
    """Crop the volume to the walk plus ``margin`` blocks, keeping full height."""
    lo_arr = np.asarray(lo, dtype=np.int64)
    want_lo = np.floor(poses[:, :3].min(0)).astype(np.int64) - margin
    want_hi = np.ceil(poses[:, :3].max(0)).astype(np.int64) + margin
    start = np.clip(want_lo - lo_arr, 0, np.asarray(ids.shape) - 1)
    stop = np.clip(want_hi - lo_arr + 1, 1, np.asarray(ids.shape))
    cropped = ids[start[0] : stop[0], :, start[2] : stop[2]]
    return cropped, (int(lo_arr[0] + start[0]), int(lo_arr[1]), int(lo_arr[2] + start[2]))


def _pending_world_dir():
    """Return the pending episode's world save, unpacked once into a temp dir.

    Shared by the 3-D view and the depth march, which read different boxes from it.
    """
    pending = _pending()
    if pending.get("world_dir") is not None:
        return pending["world_dir"]

    data = pending["episode"].get("world")
    if not data:
        raise HTTPException(
            422,
            "this episode carries no world save, so it cannot be shown in 3-D; "
            "set env.keep_world in configs/ui.yaml and restart",
        )

    holder = tempfile.TemporaryDirectory(prefix="mc-studio-")
    pending.update({"holder": holder, "world_dir": unpack(data, Path(holder.name) / "world")})
    return pending["world_dir"]


def _pending_world():
    """Return the pending episode's voxel volume, unpacked and uploaded once."""
    pending = _pending()
    if pending["world"] is not None:
        return pending["world"]

    from ..world.volume import read_volume

    world_dir = _pending_world_dir()
    lo, hi = _box(pending["poses"])
    ids, meta = read_volume(world_dir, lo, hi)

    # Redraw the top-down map from the world. mc-ui runs with grid_radius 0 by default,
    # so without this the figure is a bare background with a trajectory on it.
    from ..world.surface import attach_rasters

    map_ids, map_lo = _map_crop(ids, lo, pending["poses"], int(CFG["map_margin"]))
    attach_rasters(pending["viz"], map_ids, map_lo)
    pending["topdown"] = topdown_svg(
        pending["viz"],
        cell=int(CFG["topdown_cell"]),
        legs=("fwd", "bwd"),
        line_width=float(CFG["topdown_line_width"]),
        legend=True,
    )

    world = voxel.VoxelWorld(ids, meta, lo=lo)
    pending.update({"world": world, "box": (lo, hi)})
    return world


@app.post("/api/orbit")
async def api_orbit(req: OrbitRequest):
    """Render the pending episode's world from a free camera."""
    pending = _pending()
    world = _pending_world()
    px = min(int(req.px), int(CFG["max_px"]))
    poses = pending["poses"]

    overlays = []
    if req.show_path:
        for span in pending["spans"]:
            if span["stop"] - span["start"] < 2:
                continue

            overlays.append(
                voxel.trajectory_overlay(
                    poses[span["start"] : span["stop"], :3],
                    voxel.leg_color(span["name"]),
                    width=float(CFG["line_width"]),
                    eye_height=1.0,
                    dash=voxel.leg_dash(span["name"]),
                    offset=voxel.leg_offset(span["name"]),
                )
            )

    if req.show_current and req.frame is not None:
        i = int(np.clip(req.frame, 0, len(poses) - 1))
        overlays.append(
            voxel.frustum_overlay(
                poses[i],
                voxel.CURRENT_CAMERA_COLOR,
                size=float(CFG["frustum_size"]),
                width=float(CFG["line_width"]),
            )
        )

    pose = voxel.OrbitPose(
        lookat=tuple(float(v) for v in req.view.lookat),
        distance=float(req.view.distance),
        azimuth=float(req.view.azimuth),
        elevation=float(req.view.elevation),
        fovy=float(req.view.fovy),
    )
    rgb, _ = voxel.render(
        world,
        pose,
        px,
        px,
        overlays=[o for o in overlays if o is not None],
        vegetation=req.vegetation,
    )
    body, media = _encode(rgb, "jpeg", CFG["jpeg_quality"])
    return Response(content=body, media_type=media, headers={"X-Render-Px": str(px)})


@app.get("/api/topdown")
async def api_topdown():
    """Return the top-down figure for the pending episode.

    Served separately from /api/generate because it is drawn from the captured world, which
    is only unpacked on demand -- and a map drawn without it is a trajectory on a blank
    background.
    """
    _pending_world()
    return {"svg": _pending()["topdown"]}


@app.post("/api/orbit/default")
async def api_orbit_default():
    """Return a view framing the pending episode's world."""
    _pending_world()
    pending = _pending()
    lo, hi = pending["box"]
    # Frame the walk; the loaded box is deliberately wider, for context to fly out to.
    poses = pending["poses"][:, :3]
    view = voxel.default_pose(poses.min(0) - 8.0, poses.max(0) + 8.0)
    return {"view": view._asdict(), "box": {"lo": list(lo), "hi": list(hi)}}


def _attach_depth(episode) -> dict:
    """Give the pending episode a per-frame depth track, if it has none and can have one.

    Ray-marches depth from the episode's world save when it is kept, so mc-ui writes depth
    without the patched jar. Live Malmo depth (``env.include_depth``) wins when present.

    Returns:
        What went into the shard, for the browser to report: ``source``, and either the
        march's cost or the reason there is no depth.
    """
    cfg = CFG["depth"]
    if episode.get("depth") is not None:
        return {"source": (episode.get("depth_meta") or {}).get("source", "malmo")}

    if not cfg.get("render_on_keep"):
        return {"source": None, "reason": "depth.render_on_keep is off"}

    if not episode.get("world"):
        return {"source": None, "reason": "no world save to march through (env.keep_world)"}

    import time

    from ..render import depth as depth_render
    from ..render.camera import fov_vertical_deg
    from ..world.volume import read_volume

    poses = np.asarray(episode["pose"], dtype=np.float64)
    margin = int(cfg["margin"])
    lo = np.floor(poses[:, :3].min(0)).astype(np.int64) - margin
    hi = np.ceil(poses[:, :3].max(0)).astype(np.int64) + margin
    # The vertical span is framed on the walk rather than on the margin: a full-height column
    # would triple the volume to march through sky and bedrock.
    lo[1] = max(int(np.floor(poses[:, 1].min())) - int(cfg["below"]), 0)
    hi[1] = min(int(np.ceil(poses[:, 1].max())) + int(cfg["above"]), 255)

    started = time.time()
    ids, meta = read_volume(_pending_world_dir(), lo, hi)
    world = voxel.VoxelWorld(ids, meta, lo=lo)
    fov = fov_vertical_deg()
    vegetation = bool(cfg["vegetation"])
    height, width = episode["rgb"].shape[1:3]
    episode["depth"] = depth_render.render_depth(
        world, poses, height, width, fov_deg=fov, vegetation=vegetation
    )
    episode["depth_meta"] = depth_render.depth_meta(world, fov, vegetation)
    seconds = round(time.time() - started, 1)
    log.info(
        "marched depth for %d frames in %.1fs\tvolume %s",
        len(poses),
        seconds,
        "x".join(str(n) for n in world.dims),
    )
    return {
        "source": "voxel_render",
        "seconds": seconds,
        "mb": round(episode["depth"].astype(np.float16).nbytes / 1e6, 1),
    }


@app.post("/api/keep")
async def api_keep(req: KeepRequest):
    """Append the pending episode to a shard, and clear it."""
    pending = _pending()
    out_dir = Path(req.out_dir) if req.out_dir else Path(CFG["out_dir"])
    shard = out_dir / (req.shard or CFG["shard"])

    # Key by position in the shard, so appending never collides with what is already there.
    existing = 0
    if shard.exists():
        import tarfile

        with tarfile.open(shard) as tf:
            existing = len({m.name.partition(".")[0] for m in tf.getmembers() if m.isfile()})

    depth = _attach_depth(pending["episode"])
    sample = retrieval_sample_dict(
        "{:06d}".format(existing),
        pending["episode"],
        pending["traj"],
        image_format="mp4",
        video_crf=int(CFG["video_crf"]),
    )
    n = append_sample(shard, sample)
    log.info("kept episode as %s in %s (%d sample(s))", sample["__key__"], shard, n)
    _discard()
    return {"shard": str(shard), "key": sample["__key__"], "n": n, "depth": depth}


@app.post("/api/discard")
async def api_discard():
    """Throw the pending episode away."""
    _pending()
    _discard()
    return {"pending": False}


def _discard():
    holder = _PENDING.get("holder")
    if holder is not None:
        holder.cleanup()

    _PENDING.clear()


def run():
    """Hydra entry point for ``mc-ui``."""
    import hydra
    from omegaconf import DictConfig, OmegaConf

    @hydra.main(version_base=None, config_path=_CONF, config_name="ui")
    def _main(cfg: DictConfig) -> None:
        import uvicorn

        from .tunnel import log_access

        OmegaConf.resolve(cfg)
        for key in CFG:
            if key in cfg:
                # to_object only accepts containers; a scalar (port, px, a path) comes
                # straight out of the config and would raise on the way through it.
                value = cfg[key]
                CFG[key] = OmegaConf.to_object(value) if OmegaConf.is_config(value) else value

        logging.getLogger().setLevel(logging.INFO)
        problems = preflight()
        if problems:
            log.warning("Minecraft CANNOT launch from this process:")
            for problem in problems:
                log.warning("  - %s", problem)

            log.warning("The page will load and Generate will fail. Restart with:")
            log.warning("    %s", _WRAPPER)

        log_access(str(cfg.host), int(cfg.port), "Minecraft Trajectory Studio")
        uvicorn.run(app, host=str(cfg.host), port=int(cfg.port), log_level="info")

    _main()


if __name__ == "__main__":
    run()

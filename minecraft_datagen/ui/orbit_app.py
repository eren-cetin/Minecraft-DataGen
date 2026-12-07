"""Browse a retrieval dataset and fly a free camera over the world each episode ran in.

Minecraft worldgen lives in the Java client and cannot be reproduced offline, so the
world rides along in the shard as its own Anvil save (``world.tar``); this unpacks
it, cuts out the box the walk happened in, and hands that to the voxel renderer. A shard
collected without ``env.keep_world`` therefore cannot be opened here, and says so.

Every handler is ``async def`` on purpose: the cached GPU volume belongs to whichever thread
built it, and uvicorn runs the whole app on one thread.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from ..env.world_save import unpack
from ..render import voxel
from ..visualization.episodes import iter_episodes, shard_paths
from ..visualization.frames import pick_frames
from ..visualization.topdown_svg import topdown_svg
from ..world.volume import level_info

log = logging.getLogger(__name__)

app = FastAPI(title="Minecraft Orbit Viewer")

_CONF = str(Path(__file__).resolve().parents[2] / "configs")
_STATIC = Path(__file__).resolve().parent / "static"

# One export is two files per camera plus an index, which would bury the single top-down
# and orbit figures written next to them.
_POV_SUBDIR = "pov_renders"

LEGS = ("fwd", "turn", "bwd")

# Module-level rather than passed in, so the ASGI app is usable under TestClient and
# `uvicorn minecraft_datagen.ui.orbit_app:app` without Hydra ever running.
CFG = {
    "dataset": "",
    "out_dir": "outputs/orbit_figures",
    "view_px": 640,
    "figure_px": 1024,
    "max_px": 1600,
    "jpeg_quality": 85,
    "margin": 24,
    "below": 14,
    "above": 30,
    "list_limit": 200,
    "topdown_cell": 10,
    "map_margin": 10,
    "topdown_line_width": 0.3,
    # Apex-to-rim distance of a pinned camera's frustum, in blocks; small because the 130-deg
    # rim is ~4.3x this across.
    "frustum_size": 0.45,
    # Overlay stroke in pixels, so it does not scale with the render.
    "line_width": 1.5,
}

_EPISODES = {}
# At most this many worlds stay resident on the GPU; each is a few hundred thousand voxels
# plus the atlas, so the cap is about churn rather than memory.
_WORLD_CACHE = {}
_WORLD_LIMIT = 2


class DatasetRequest(BaseModel):
    """Point the viewer at a different shard directory."""

    dataset: str


class EpisodeRequest(BaseModel):
    """Select an episode by position in the listing."""

    index: int = 0


class ViewModel(BaseModel):
    """A free-camera pose, as the browser holds it."""

    lookat: List[float] = [0.0, 0.0, 0.0]
    distance: float = 60.0
    azimuth: float = 45.0
    elevation: float = -35.0
    fovy: float = voxel.DEFAULT_FOVY_DEG


class RenderRequest(BaseModel):
    """One orbit render."""

    token: str
    view: ViewModel
    px: int = 512
    frame: Optional[int] = None
    show_path: bool = True
    show_turn: bool = True
    show_cameras: bool = True
    show_current: bool = True
    cameras: List[int] = []
    vegetation: bool = True
    atmosphere: bool = False
    quality: int = 85


class FrameViewRequest(BaseModel):
    """The agent's own recorded frame, or a pose derived from it."""

    token: str
    frame: int = 0
    px: int = 256


class SaveRequest(BaseModel):
    """Write an orbit render to disk."""

    token: str
    view: ViewModel
    px: int = 1024
    frame: Optional[int] = None
    show_path: bool = True
    show_turn: bool = True
    show_cameras: bool = True
    show_current: bool = False
    cameras: List[int] = []
    vegetation: bool = True
    atmosphere: bool = False
    out_dir: Optional[str] = None


class SaveTopdownRequest(BaseModel):
    """Write the top-down SVG for the loaded episode."""

    token: str
    cameras: List[int] = []
    out_dir: Optional[str] = None


class SaveTopdownPngRequest(BaseModel):
    """Store a browser-rasterised PNG beside the SVG it came from."""

    token: str
    png: str
    out_dir: Optional[str] = None
    stem: Optional[str] = None


class SaveCamerasRequest(BaseModel):
    """Export every pinned camera's own view, bordered in its colour."""

    token: str
    cameras: List[int] = []
    px: int = 512
    border: float = 24.0
    out_dir: Optional[str] = None


def _dataset_path() -> Path:
    if not CFG["dataset"]:
        raise HTTPException(422, "no dataset configured; set one in the sidebar")

    return Path(CFG["dataset"])


def _episode_list() -> list:
    """Summarise the episodes in the configured dataset."""
    path = _dataset_path()
    if not shard_paths(path):
        raise HTTPException(422, "no train-*.tar shards under {}".format(path))

    out = []
    for episode in iter_episodes(path, limit=CFG["list_limit"]):
        meta = episode["meta"]
        # No has_world flag: listing deliberately does not extract world.tar (megabytes an
        # episode), so any value here would be a guess. Selecting a worldless episode
        # explains itself with a 422.
        out.append(
            {
                "key": episode["key"],
                "seed": meta.get("seed"),
                "n_frames": int(meta.get("n_frames", 0)),
            }
        )

    if not out:
        raise HTTPException(422, "no episodes found under {}".format(path))

    return out


def _flat_poses(episode) -> tuple:
    """Return the episode's poses on one frame axis, plus the span of each leg.

    Spans come from the array lengths, not the recorded counts: a shard whose json
    disagrees with its arrays would mislabel every frame downstream, and the arrays are
    what the viewer actually indexes.
    """
    poses, legs, at = [], [], 0
    for leg in LEGS:
        arr = episode.get(leg, {}).get("pose_raw")
        n = 0 if arr is None else len(arr)
        if n:
            poses.append(np.asarray(arr, dtype=np.float64))

        legs.append({"name": leg, "start": at, "stop": at + n})
        at += n

    if not poses:
        raise HTTPException(422, "episode {} has no poses".format(episode["key"]))

    return np.concatenate(poses), legs


def _load_episode(index: int) -> dict:
    """Read one episode, unpack its world, and cache it under a token."""
    path = _dataset_path()
    wanted = None
    for i, episode in enumerate(iter_episodes(path, limit=index + 1, frames=True, world=True)):
        if i == index:
            wanted = episode

    if wanted is None:
        raise HTTPException(404, "no episode at index {}".format(index))

    if not wanted.get("world"):
        raise HTTPException(
            422,
            "episode {} carries no world save, so it cannot be rendered in 3-D. "
            "Collect with env.keep_world=true (mc-build-retrieval) or author it in "
            "mc-ui; existing shards built before world capture cannot be viewed "
            "here.".format(wanted["key"]),
        )

    poses, legs = _flat_poses(wanted)
    token = "{}::{}".format(wanted["key"], index)

    # Unpack under a per-token temp dir kept alive by the payload: read_volume works off
    # real files rather than one in-memory blob.
    holder = tempfile.TemporaryDirectory(prefix="mc-orbit-")
    world_dir = unpack(wanted["world"], Path(holder.name) / "world")
    try:
        provenance = level_info(world_dir)
    except (OSError, ValueError):
        provenance = {}

    lo, hi = _box(poses)
    _EPISODES[token] = {
        "key": wanted["key"],
        "index": index,
        "meta": wanted["meta"],
        "raw": wanted,
        "poses": poses,
        "legs": legs,
        "world_dir": world_dir,
        "holder": holder,
        "lo": lo,
        "hi": hi,
        "provenance": provenance,
        "sky": None,
    }
    return _EPISODES[token] | {"token": token}


def _box(poses):
    """Return the world box to load around a walk."""
    lo_xz = np.floor(poses[:, [0, 2]].min(0)).astype(int) - int(CFG["margin"])
    hi_xz = np.ceil(poses[:, [0, 2]].max(0)).astype(int) + int(CFG["margin"])
    y_lo = max(int(np.floor(poses[:, 1].min())) - int(CFG["below"]), 0)
    y_hi = min(int(np.ceil(poses[:, 1].max())) + int(CFG["above"]), 255)
    return (int(lo_xz[0]), y_lo, int(lo_xz[1])), (int(hi_xz[0]), y_hi, int(hi_xz[1]))


def _walk_box(poses, margin: float = 8.0):
    """Return a tight box around the trajectory, for framing rather than for loading."""
    lo = poses[:, :3].min(0) - margin
    hi = poses[:, :3].max(0) + margin
    return tuple(float(v) for v in lo), tuple(float(v) for v in hi)


def _map_crop(ids, lo, poses, margin):
    """Crop the volume to the walk plus ``margin`` blocks, keeping full height."""
    lo_arr = np.asarray(lo, dtype=np.int64)
    want_lo = np.floor(poses[:, :3].min(0)).astype(np.int64) - margin
    want_hi = np.ceil(poses[:, :3].max(0)).astype(np.int64) + margin
    start = np.clip(want_lo - lo_arr, 0, np.asarray(ids.shape) - 1)
    stop = np.clip(want_hi - lo_arr + 1, 1, np.asarray(ids.shape))
    cropped = ids[start[0] : stop[0], :, start[2] : stop[2]]
    return cropped, (int(lo_arr[0] + start[0]), int(lo_arr[1]), int(lo_arr[2] + start[2]))


def _world_for(token: str):
    """Return the episode's voxel volume, built once and kept on the GPU."""
    if token in _WORLD_CACHE:
        return _WORLD_CACHE[token]

    payload = _episode(token)
    from ..world.volume import read_volume

    ids, meta = read_volume(payload["world_dir"], payload["lo"], payload["hi"])
    if not (ids > 0).any():
        raise HTTPException(
            500,
            "the captured world is empty over the walk's box {}..{}; the capture or the "
            "reader is wrong".format(payload["lo"], payload["hi"]),
        )

    # The map is drawn from the world too, unless the shard captured terrain grids. A
    # grid_radius=0 episode would otherwise get a blank top-down figure with a line on it.
    from ..world.surface import attach_rasters

    map_ids, map_lo = _map_crop(ids, payload["lo"], payload["poses"], int(CFG["map_margin"]))
    attach_rasters(payload["raw"], map_ids, map_lo)
    world = voxel.VoxelWorld(ids, meta, lo=payload["lo"])
    while len(_WORLD_CACHE) >= _WORLD_LIMIT:
        _WORLD_CACHE.pop(next(iter(_WORLD_CACHE)))

    _WORLD_CACHE[token] = world
    log.info(
        "world for %s: %s voxels, %.1f%% solid", token, world.dims, 100.0 * float((ids > 0).mean())
    )
    return world


def _episode(token: str) -> dict:
    payload = _EPISODES.get(token)
    if payload is None:
        raise HTTPException(404, "unknown episode token; reselect the episode")

    return payload


def _agent_fovy(payload) -> float:
    """Return the field of view the episode's frames were drawn at.

    Read from the shard's depth or seen-mask block; falls back to ``AGENT_FOVY_DEG`` when the
    shard records no fov.
    """
    meta = payload.get("meta") or {}
    for block in ("depth", "seen_mask"):
        recorded = (meta.get(block) or {}).get("fov_vertical_deg")
        if recorded:
            return float(recorded)

    return float(voxel.AGENT_FOVY_DEG)


def _render_distance(payload) -> int:
    """Return the client render distance the episode was collected at (sets where fog ends).

    Recorded in the shard's depth block when there is one, because it is a client setting;
    otherwise read from the installed client, which is the one that collected it.
    """
    recorded = (payload.get("meta", {}).get("depth") or {}).get("render_distance_chunks")
    if recorded:
        return int(recorded)

    from ..data.retrieval_webdataset import render_distance_chunks

    return int(render_distance_chunks())


def _sky_for(token: str):
    """Return the episode's own sky, built once from the ``DayTime`` in its ``level.dat``."""
    payload = _episode(token)
    if payload.get("sky") is None:
        from ..render.sky import sky_from_world

        payload["sky"] = sky_from_world(payload["world_dir"], _render_distance(payload))
        log.info(
            "sky for %s: DayTime %d, fog %.0f-%.0f blocks",
            token,
            payload["sky"].day_time,
            payload["sky"].fog_start,
            payload["sky"].fog_end,
        )

    return payload["sky"]


def _leg_of(payload, frame: int) -> str:
    for leg in payload["legs"]:
        if leg["start"] <= frame < leg["stop"]:
            return leg["name"]

    return "fwd"


def _pose(view: ViewModel) -> voxel.OrbitPose:
    return voxel.OrbitPose(
        lookat=tuple(float(v) for v in view.lookat),
        distance=float(view.distance),
        azimuth=float(view.azimuth),
        elevation=float(view.elevation),
        fovy=float(view.fovy),
    )


def _overlays(payload, frame, show_path, show_cameras, show_current, cameras, show_turn=True):
    """Build the trajectory legs, pinned camera frusta, and the live frame's frustum.

    ``show_turn`` hides the turn block, which barely moves and draws as a knot of colour at
    the turnaround.
    """
    poses = payload["poses"]
    fovy = _agent_fovy(payload)
    out = []
    if show_path:
        for leg in payload["legs"]:
            if leg["stop"] - leg["start"] < 2:
                continue

            if leg["name"] == "turn" and not show_turn:
                continue

            out.append(
                voxel.trajectory_overlay(
                    poses[leg["start"] : leg["stop"], :3],
                    voxel.leg_color(leg["name"]),
                    width=float(CFG["line_width"]),
                    eye_height=1.0,
                    dash=voxel.leg_dash(leg["name"]),
                    offset=voxel.leg_offset(leg["name"]),
                )
            )

    if show_cameras:
        for order, index in enumerate(cameras):
            i = int(np.clip(index, 0, len(poses) - 1))
            out.append(
                voxel.frustum_overlay(
                    poses[i],
                    voxel.camera_color(order),
                    size=float(CFG["frustum_size"]),
                    fov_deg=fovy,
                    width=float(CFG["line_width"]),
                )
            )

    if show_current and frame is not None:
        i = int(np.clip(frame, 0, len(poses) - 1))
        out.append(
            voxel.frustum_overlay(
                poses[i],
                voxel.CURRENT_CAMERA_COLOR,
                size=float(CFG["frustum_size"]),
                fov_deg=fovy,
                width=float(CFG["line_width"]),
            )
        )

    return [o for o in out if o is not None]


def _check_px(px: int) -> int:
    if px > CFG["max_px"]:
        raise HTTPException(422, "px {} exceeds max_px {}".format(px, CFG["max_px"]))

    return max(int(px), 16)


def _encode(rgb, fmt: str, quality: int = 85):
    """Encode as PNG for figures, JPEG for interaction."""
    from PIL import Image

    buf = io.BytesIO()
    if fmt == "png":
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue(), "image/jpeg"


def _render(req, fmt: str):
    """Shared body of /api/render and /api/save_png."""
    payload = _episode(req.token)
    px = _check_px(req.px)
    world = _world_for(req.token)
    overlays = _overlays(
        payload,
        req.frame,
        req.show_path,
        req.show_cameras,
        getattr(req, "show_current", False),
        req.cameras,
        show_turn=getattr(req, "show_turn", True),
    )
    rgb, _ = voxel.render(
        world,
        _pose(req.view),
        px,
        px,
        overlays=overlays,
        sky=_sky_for(req.token) if getattr(req, "atmosphere", False) else voxel.SKY_RGB,
        vegetation=getattr(req, "vegetation", True),
    )
    quality = getattr(req, "quality", CFG["jpeg_quality"])
    body, media = _encode(rgb, fmt, quality)
    return body, media, px


def _unique(out_dir: Path, stem: str, suffix: str) -> Path:
    """Return the first free ``<stem>_NNN.<suffix>`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in range(1000):
        path = out_dir / "{}_{:03d}{}".format(stem, n, suffix)
        if not path.exists():
            return path

    raise HTTPException(500, "more than 1000 files named {} in {}".format(stem, out_dir))


def _out_dir(requested) -> Path:
    return Path(requested) if requested else Path(CFG["out_dir"])


def _stem(payload) -> str:
    return payload["key"].replace("/", "_")


def _camera_svg(png: bytes, px: int, border: float, color: str, order: int, frame: int, leg: str):
    """Wrap one camera's view in an SVG with a coloured border.

    The image is embedded as a data URI so the file survives being moved, and the border is
    a stroked rect centred on the image edge -- so its width can be changed in a vector
    editor without moving the image or cropping it.
    """
    b = float(border)
    side = px + 2 * b
    data = base64.b64encode(png).decode("ascii")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="{side}" height="{side}" viewBox="0 0 {side} {side}">\n'
        "  <title>camera {order} - frame {frame} ({leg})</title>\n"
        '  <image id="camera-{order:02d}-view" x="{b}" y="{b}" width="{px}" height="{px}" '
        'image-rendering="pixelated" xlink:href="data:image/png;base64,{data}"/>\n'
        '  <rect id="camera-{order:02d}-border" x="{half}" y="{half}" width="{outer}" '
        'height="{outer}" fill="none" stroke="{color}" stroke-width="{b}"/>\n'
        "</svg>\n"
    ).format(
        side=side,
        order=order,
        frame=frame,
        leg=leg,
        b=b,
        px=px,
        data=data,
        half=b / 2.0,
        outer=px + b,
        color=color,
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the viewer page."""
    return (_STATIC / "orbit.html").read_text()


@app.get("/api/config")
async def api_config():
    """Return the limits and palettes the browser needs up front."""
    return {
        "dataset": CFG["dataset"],
        "out_dir": CFG["out_dir"],
        "view_px": CFG["view_px"],
        "figure_px": CFG["figure_px"],
        "max_px": CFG["max_px"],
        # Shown in the camera read-out: moving the view to a frame adopts the agent's much
        # wider field of view.
        "default_fovy": voxel.DEFAULT_FOVY_DEG,
        "agent_fovy": voxel.AGENT_FOVY_DEG,
        "camera_colors": [voxel.color_hex(c) for c in voxel.CAMERA_COLORS],
        "current_camera_color": voxel.color_hex(voxel.CURRENT_CAMERA_COLOR),
        "leg_colors": {k: voxel.color_hex(v) for k, v in voxel.LEG_COLORS.items()},
    }


@app.post("/api/dataset")
async def api_dataset(req: DatasetRequest):
    """Switch datasets, forgetting everything loaded from the old one."""
    path = Path(req.dataset).expanduser()
    if not path.exists():
        raise HTTPException(422, "no such path: {}".format(path))

    CFG["dataset"] = str(path)
    _EPISODES.clear()
    _WORLD_CACHE.clear()
    episodes = _episode_list()
    return {"dataset": CFG["dataset"], "episodes": episodes, "n": len(episodes)}


@app.get("/api/episodes")
async def api_episodes():
    """List the episodes in the configured dataset."""
    episodes = _episode_list()
    return {"episodes": episodes, "n": len(episodes), "limit": CFG["list_limit"]}


@app.post("/api/episode")
async def api_episode(req: EpisodeRequest):
    """Load one episode and warm its world."""
    payload = _load_episode(req.index)
    token = payload["token"]
    world = _world_for(token)
    lo, hi = payload["lo"], payload["hi"]
    # Frame the walk, not the loaded box, which carries `margin` blocks of context to fly to.
    view = voxel.default_pose(*_walk_box(payload["poses"]))
    return {
        "token": token,
        "key": payload["key"],
        "index": payload["index"],
        "seed": payload["meta"].get("seed"),
        "n_frames": int(len(payload["poses"])),
        "legs": payload["legs"],
        "box": {"lo": list(lo), "hi": list(hi), "dims": list(world.dims)},
        "provenance": payload["provenance"],
        "view": view._asdict(),
    }


@app.post("/api/view/random")
async def api_view_random(req: EpisodeRequest):
    """Return a random elevated viewpoint of the loaded episode."""
    if not _EPISODES:
        raise HTTPException(409, "no episode loaded")

    payload = next(reversed(list(_EPISODES.values())))
    rng = np.random.default_rng()
    return {"view": voxel.random_pose(payload["lo"], payload["hi"], rng)._asdict()}


@app.post("/api/view/frame")
async def api_view_frame(req: FrameViewRequest):
    """Return the free-camera pose that sits on the agent's eye at one frame."""
    payload = _episode(req.token)
    i = int(np.clip(req.frame, 0, len(payload["poses"]) - 1))
    view = voxel.pose_from_agent(payload["poses"][i], fovy=_agent_fovy(payload))
    return {"view": view._asdict(), "frame": i}


@app.post("/api/render")
async def api_render(req: RenderRequest):
    """Render one interactive orbit view."""
    body, media, px = _render(req, "jpeg")
    return Response(content=body, media_type=media, headers={"X-Render-Px": str(px)})


@app.post("/api/frame_view")
async def api_frame_view(req: FrameViewRequest):
    """Return the agent's own recorded frame, decoded straight out of the shard.

    Ground truth to compare the orbit camera against when it sits on a frame's pose.
    """
    payload = _episode(req.token)
    i = int(np.clip(req.frame, 0, len(payload["poses"]) - 1))
    leg = _leg_of(payload, i)
    start = next(s["start"] for s in payload["legs"] if s["name"] == leg)
    got = pick_frames(payload["raw"], leg, [i - start])
    if not got:
        raise HTTPException(404, "no stored frame for index {}".format(i))

    frame = next(iter(got.values()))
    body, media = _encode(frame, "jpeg", CFG["jpeg_quality"])
    return Response(content=body, media_type=media, headers={"X-Frame": str(i)})


@app.post("/api/save_png")
async def api_save_png(req: SaveRequest):
    """Write a lossless orbit figure."""
    payload = _episode(req.token)
    body, _, px = _render(req, "png")
    path = _unique(_out_dir(req.out_dir), "orbit_{}".format(_stem(payload)), ".png")
    path.write_bytes(body)
    return {"path": str(path), "px": px, "bytes": len(body)}


@app.post("/api/save_topdown")
async def api_save_topdown(req: SaveTopdownRequest):
    """Write the top-down SVG, and hand the markup back for the browser to rasterise."""
    payload = _episode(req.token)
    svg = topdown_svg(
        payload["raw"],
        cell=int(CFG["topdown_cell"]),
        legs=("fwd", "bwd"),
        line_width=float(CFG["topdown_line_width"]),
        legend=True,
        cameras=_topdown_cameras(payload, req.cameras) or None,
    )
    out = _out_dir(req.out_dir)
    path = _unique(out, "topdown_{}".format(_stem(payload)), ".svg")
    path.write_text(svg)
    return {"path": str(path), "svg": svg, "stem": path.stem}


def _topdown_cameras(payload, cameras) -> list:
    """Return the pinned cameras in the form the top-down map wants.

    Numbering and colour follow the pin order, matching the 3-D frusta and the borders on the
    exported views.
    """
    out = []
    for order, index in enumerate(cameras, start=1):
        i = int(np.clip(index, 0, len(payload["poses"]) - 1))
        leg = _leg_of(payload, i)
        start = next(s["start"] for s in payload["legs"] if s["name"] == leg)
        out.append(
            {
                "order": order,
                "leg": leg,
                "index": i - start,
                "color": voxel.color_hex(voxel.camera_color(order - 1)),
            }
        )

    return out


@app.post("/api/save_topdown_png")
async def api_save_topdown_png(req: SaveTopdownPngRequest):
    """Store the browser's rasterisation of the SVG just written.

    The server has no cairo, rsvg or headless browser, so the page renders the SVG on a
    canvas and posts it back.
    """
    payload = _episode(req.token)
    raw = req.png.split(",", 1)[-1]
    data = base64.b64decode(raw)
    out = _out_dir(req.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = (
        out / "{}.png".format(req.stem)
        if req.stem
        else _unique(out, "topdown_{}".format(_stem(payload)), ".png")
    )
    path.write_bytes(data)
    return {"path": str(path), "bytes": len(data)}


@app.post("/api/save_cameras")
async def api_save_cameras(req: SaveCamerasRequest):
    """Export each pinned camera's own view, bordered in that camera's colour.

    Writes, per camera, the recorded frame as a PNG and an SVG wrapping it in a border of
    the same hex the frustum is drawn in, plus one manifest listing colour, frame index and
    pin order.
    """
    payload = _episode(req.token)
    if not req.cameras:
        raise HTTPException(422, "no cameras pinned")

    px = _check_px(req.px)
    out = _out_dir(req.out_dir) / _POV_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    stem = _stem(payload)

    entries = []
    for order, index in enumerate(req.cameras, start=1):
        i = int(np.clip(index, 0, len(payload["poses"]) - 1))
        leg = _leg_of(payload, i)
        start = next(s["start"] for s in payload["legs"] if s["name"] == leg)
        got = pick_frames(payload["raw"], leg, [i - start])
        if not got:
            continue

        frame = next(iter(got.values()))
        rgba = _upscale(frame, px)
        png, _ = _encode(rgba, "png")
        rgb = voxel.camera_color(order - 1)
        color = voxel.color_hex(rgb)
        png_path = out / "{}_cam{:02d}_frame{:04d}.png".format(stem, order, i)
        svg_path = png_path.with_suffix(".svg")
        png_path.write_bytes(png)
        svg_path.write_text(_camera_svg(png, px, req.border, color, order, i, leg))
        entries.append(
            {
                "order": order,
                "frame": i,
                "leg": leg,
                "color": color,
                "rgba": [round(float(c), 4) for c in rgb],
                "png": png_path.name,
                "svg": svg_path.name,
                "pose_raw": [round(float(v), 4) for v in payload["poses"][i]],
            }
        )

    index_path = out / "{}_cameras.json".format(stem)
    index_path.write_text(
        json.dumps(
            {
                "dataset": CFG["dataset"],
                "episode": payload["key"],
                "seed": payload["meta"].get("seed"),
                "n_frames": int(len(payload["poses"])),
                "px": px,
                "border": req.border,
                "cameras": entries,
            },
            indent=2,
        )
    )
    return {"dir": str(out), "index": index_path.name, "n": len(entries), "cameras": entries}


def _upscale(frame, px: int):
    """Upscale nearest-neighbour when ``px`` is a clean multiple, so frames stay crisp."""
    from PIL import Image

    img = Image.fromarray(np.asarray(frame))
    if px > img.width and px % img.width == 0:
        img = img.resize((px, px), Image.NEAREST)
    elif px != img.width:
        img = img.resize((px, px), Image.LANCZOS)

    return np.asarray(img)


def run():
    """Hydra entry point for ``mc-orbit-ui``."""
    import hydra
    from omegaconf import DictConfig, OmegaConf

    @hydra.main(version_base=None, config_path=_CONF, config_name="orbit_ui")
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
        log_access(str(cfg.host), int(cfg.port), "Minecraft Orbit Viewer")
        uvicorn.run(app, host=str(cfg.host), port=int(cfg.port), log_level="info")

    _main()


if __name__ == "__main__":
    run()

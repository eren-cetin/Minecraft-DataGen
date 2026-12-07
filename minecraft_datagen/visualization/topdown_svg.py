"""Top-down Minecraft maps as SVG, drawn from what a retrieval episode stores.

One ``<rect>`` per world column plus the agent's there-and-back path. Terrain comes from
the captured rasters; without them the figure falls back to a plain ground.

Deliberately granular for hand-editing in a vector editor: every cell is its own rect with
a stable ``id``, cells group by terrain class, and arrow heads are real paths rather than
SVG ``marker`` elements, which editors tend to drop on import.

Orientation: world ``x`` runs right and world ``z`` runs down, with no flip -- the usual
Minecraft convention, north up.
"""

from __future__ import annotations

import html
import math

import numpy as np

# Leg colours sit away from the green/brown/blue terrain palette. context / continuation
# are the two halves of a walk split at a frame (mc-render-views).
LEG_COLORS = {
    "fwd": "#000000",
    "turn": "#00e5ff",
    "bwd": "#ecb300",
    "context": "#111111",
    "continuation": "#e03131",
}

# The return leg retraces the forward one almost exactly, so it is dashed (dash, gap in
# units of stroke width): drawn solid on top it would hide the forward path completely.
_LEG_DASH = {"bwd": (4.5, 4.0)}

# The forward leg is drawn first and the dashed return runs back over it, so it is drawn
# wider; its line stays visible between the dashes, and its head and start dot -- both
# sized off the stroke width -- grow with it.
# The context gets the same treatment under the continuation, which loops back over it.
_LEG_WIDTH = {"fwd": 1.5, "context": 1.5}

# Sideways offset of everything drawn for a leg, in blocks, perpendicular to travel, so the
# return reads as a track beside the outbound one. Figure-only; exact positions stay in
# pose_raw. Mirrors `render.voxel.LEG_OFFSET`.
_LEG_OFFSET = {"bwd": 0.6}

_LEG_LABELS = {
    "fwd": "forward",
    "turn": "turn in place",
    "bwd": "return",
    "context": "context",
    "continuation": "continuation",
}

_FIGURE_FONT = "'Avenir-Book', Avenir, sans-serif"

# Legend band under the map, in cells: padding above and below, and one row per entry.
_LEGEND_PAD, _LEGEND_ROW = 0.55, 1.55
# Terrain classes are laid out in columns so the band does not grow a row per class.
_LEGEND_COLS, _LEGEND_COL_W = 3, 7.2

# Arrow-head geometry, in units of the trajectory stroke width: overall length, half the
# width at the back, and how far forward the notch between the barbs sits.
_HEAD_LEN, _HEAD_HALF, _HEAD_WAIST = 4.2, 2.0, 2.6

# Ground under a figure with no captured terrain, and under cells no window ever saw.
_NO_TERRAIN = "#d8d8d0"
# Blocks beyond the trajectory get a margin so the path is not flush against the edge.
_MARGIN = 4
# Ceiling on the shading alpha, reached on the steepest slopes.
_RELIEF_MAX = 0.40
# Alpha per block of smoothed slope, and the half-width of the smoothing window in blocks.
# Swamp relief is shallow, so the gain is large.
_RELIEF_GAIN, _RELIEF_SMOOTH = 0.45, 2
NO_HEIGHT = -32768


def _num(v: float) -> str:
    """Format a coordinate as a short SVG number (2 dp, no trailing zeros)."""
    return "{:.2f}".format(v).rstrip("0").rstrip(".")


def _extent(episode: dict, legs):
    """Return the drawn world window as ``(origin_x, origin_z, width, height)`` in blocks.

    The surface raster when there is one, otherwise the trajectory's bounding box with a
    margin, so a terrain-free episode still gets a sensibly framed figure.
    """
    raster = episode.get("surface_block")
    if raster is not None:
        ox, oz = episode["meta"]["surface"]["origin_xz"]
        return int(ox), int(oz), int(raster.shape[1]), int(raster.shape[0])

    pts = np.concatenate([np.asarray(episode[leg]["pose_raw"]) for leg in legs])
    ox = int(math.floor(pts[:, 0].min())) - _MARGIN
    oz = int(math.floor(pts[:, 2].min())) - _MARGIN
    width = int(math.floor(pts[:, 0].max())) + _MARGIN + 1 - ox
    height = int(math.floor(pts[:, 2].max())) + _MARGIN + 1 - oz
    return ox, oz, width, height


def _shade(height, cell: int) -> list:
    """Hillshade the local height gradient, lit from the north-west.

    Shading the gradient rather than absolute height leaves flat ground untouched, which
    matters because the height grid's coverage is a cross-shaped union of windows along the
    walk -- veiling by height would make that shape the figure's most prominent feature.
    """
    if height is None:
        return []

    h = np.asarray(height, dtype=np.float64)
    known = h != NO_HEIGHT
    if known.sum() < 4:
        return []

    # Fill unknowns with the local mean so the gradient does not see a cliff at the
    # coverage boundary; those cells are masked out again before drawing.
    filled = np.where(known, h, np.median(h[known]))

    # Smooth first: whole-block heights give +-1 gradients that read as noise.
    pad = np.pad(filled, _RELIEF_SMOOTH, mode="edge")
    win = 2 * _RELIEF_SMOOTH + 1
    smooth = np.zeros_like(filled)
    for dr in range(win):
        for dc in range(win):
            smooth += pad[dr : dr + filled.shape[0], dc : dc + filled.shape[1]]
    smooth /= win * win

    dz_dx = np.gradient(smooth, axis=1)
    dz_dy = np.gradient(smooth, axis=0)
    lit = -(dz_dx + dz_dy) / 2.0  # north-west light: falling to the SE is shadowed

    rows, cols = h.shape
    parts = ['<g id="relief" shape-rendering="crispEdges">']
    for r in range(rows):
        for c in range(cols):
            if not known[r, c]:
                continue
            v = float(lit[r, c])
            a = min(abs(v) * _RELIEF_GAIN, _RELIEF_MAX)
            if a < 0.02:
                continue  # flat: leave the terrain colour alone
            parts.append(
                '<rect id="relief-r{:03d}-c{:03d}" x="{}" y="{}" width="{}" height="{}" '
                'fill="{}" fill-opacity="{}"/>'.format(
                    r,
                    c,
                    c * cell,
                    r * cell,
                    cell,
                    cell,
                    "#ffffff" if v > 0 else "#000000",
                    _num(a),
                )
            )

    parts.append("</g>")
    return parts if len(parts) > 2 else []


def _top_raster(episode: dict):
    """Return the raster the map draws: canopy over surface, trunks over both.

    The canopy grid scans from above the agent, so it reports the true top of every column;
    surface fills in any column the canopy grid never resolved.
    """
    raster = episode.get("surface_block")
    if raster is None:
        return None

    canopy = episode.get("canopy_block")
    if canopy is None or canopy.shape != raster.shape:
        return raster

    top = np.where(canopy != 0, canopy, raster)

    # A trunk stands under its own leaves, so the canopy grid never reports one and the
    # composite above buries it; its footprint is what makes a tree locatable.
    classes = episode.get("meta", {}).get("surface", {}).get("classes")
    if classes:
        trunks = [i for i, k in enumerate(classes) if k == "trunk"]
        if trunks:
            top = np.where(np.isin(raster, trunks), raster, top)

    return top


def _terrain_groups(episode: dict, cell: int, opacity: float) -> list:
    """The terrain layers: walkable surface, canopy over it, then relief shading."""
    raster = _top_raster(episode)
    if raster is None:
        return []

    surface = episode["meta"]["surface"]
    names = list(surface["names"])
    unobserved = int(surface.get("unobserved", 0))

    # Colour by semantic class when the shard stores classes, else by per-block colour.
    classes = surface.get("classes")
    if classes:
        class_rgb = {k: tuple(v) for k, v in surface["class_rgb"].items()}
        key_of = {i: classes[i] for i in range(len(names))}
        colour_of = {i: class_rgb.get(classes[i], (255, 0, 0)) for i in range(len(names))}
    else:
        key_of = {i: names[i].split(":")[-1] for i in range(len(names))}
        colour_of = {i: tuple(c) for i, c in enumerate(surface["rgb"])}

    by_key = {}
    rows, cols = raster.shape
    for r in range(rows):
        for c in range(cols):
            v = int(raster[r, c])
            if v == unobserved:
                continue  # never seen: leave the page showing through rather than invent
            by_key.setdefault(key_of[v], (colour_of[v], []))[1].append(
                '<rect id="block-r{:03d}-c{:03d}" x="{}" y="{}" width="{}" height="{}"/>'.format(
                    r, c, c * cell, r * cell, cell, cell
                )
            )

    if not by_key:
        return []

    # fill-opacity is inherited, so one attribute fades all terrain without touching the
    # per-block fills. crispEdges: neighbours share an edge exactly, and anti-aliasing
    # there shows up as hairline seams.
    out = ['<g id="terrain" shape-rendering="crispEdges" fill-opacity="{}">'.format(_num(opacity))]
    for key in sorted(by_key):
        colour, rects = by_key[key]
        out.append('<g id="terrain-{}" fill="#{:02x}{:02x}{:02x}">'.format(key, *colour))
        out += ["  " + r for r in rects]
        out.append("</g>")

    out.append("</g>")

    # Relief under the canopy: shading the ground, not the leaves above it.
    out += _shade(episode.get("surface_height"), cell)

    return out


def _terrain_legend(episode: dict, raster, cell: int) -> list:
    """Swatch + label per terrain class present, ordered by how much of the map it covers."""
    surface = episode.get("meta", {}).get("surface")
    classes = surface.get("classes") if surface else None
    if raster is None or not classes:
        return []  # no terrain or no class table

    class_rgb = {k: tuple(v) for k, v in surface["class_rgb"].items()}
    unobserved = int(surface.get("unobserved", 0))
    area = {}
    for v, count in zip(*np.unique(raster, return_counts=True)):
        v = int(v)
        if v != unobserved and v < len(classes):
            area[classes[v]] = area.get(classes[v], 0) + int(count)

    return [
        (k, class_rgb.get(k, (255, 0, 0)), area[k])
        for k in sorted(area, key=area.get, reverse=True)
    ]


def _to_px(wx, wz, ox: int, oz: int, cell: int):
    """A world ``(x, z)`` in blocks to pixels. No flip: +x is right, +z is down."""
    return (wx - ox) * cell, (wz - oz) * cell


def _leg_px(leg: str, pose, ox: int, oz: int, cell: int):
    """Every pose of one leg as an ``(N, 2)`` pixel point, with the leg's offset applied.

    One point per pose, in pose order and with nothing dropped, so a caller holding a frame
    index can look up where that frame was drawn.
    """
    p = np.asarray(pose, dtype=np.float64)
    xy = np.stack(_to_px(p[:, 0], p[:, 2], ox, oz, cell), axis=1)
    amount = _LEG_OFFSET.get(leg, 0.0) * cell
    if not amount or len(xy) < 2:
        return xy

    step = np.zeros_like(xy)
    step[1:] = xy[1:] - xy[:-1]
    step[0] = step[1]
    # A frame the agent held still on has no direction of its own; carrying the previous one
    # forward keeps the offset parallel across a stop instead of pinching it back onto the
    # original line.
    moving = np.linalg.norm(step, axis=1) > 1e-9
    source = np.where(moving, np.arange(len(xy)), 0)
    np.maximum.accumulate(source, out=source)
    step = step[source]

    norm = np.linalg.norm(step, axis=1, keepdims=True)
    unit = np.divide(step, norm, out=np.zeros_like(step), where=norm > 1e-9)
    # +x is right and +z is down in the image, so the right-hand normal of (ux, uy) is
    # (-uy, ux) -- the opposite sign to the same rotation on a y-up axis.
    return xy + amount * np.stack([-unit[:, 1], unit[:, 0]], axis=1)


def _markers(leg: str, pose, idx, ox: int, oz: int, cell: int) -> list:
    """A numbered disc at each sampled frame of one leg, matching the written PNG names."""
    r, font = _num(0.6 * cell), 0.75 * cell
    # Placed on the leg's drawn line rather than its true position: a marker in the leg's own
    # colour that floats beside its own line reads as an error in the figure.
    p = _leg_px(leg, pose, ox, oz, cell)
    parts = ['<g id="samples-{}" fill="{}" stroke="none">'.format(leg, LEG_COLORS[leg])]
    for ordinal, i in enumerate(idx, start=1):
        cx, cy = p[i]
        size = font if ordinal < 10 else font * 0.78  # two digits have to fit the same disc
        # Disc and numeral share a group, so dragging a marker in an editor moves both.
        parts += [
            '<g id="sample-{}-{:02d}">'.format(leg, ordinal),
            '<circle id="sample-{}-{:02d}-disc" cx="{}" cy="{}" r="{}"/>'.format(
                leg, ordinal, _num(cx), _num(cy), r
            ),
            '<text id="sample-{}-{:02d}-label" x="{}" y="{}" fill="#ffffff" '
            'text-anchor="middle" font-family="{}" font-size="{}">{}</text>'.format(
                leg, ordinal, _num(cx), _num(cy + 0.35 * size), _FIGURE_FONT, _num(size), ordinal
            ),
            "</g>",
        ]

    parts.append("</g>")
    return parts


def _camera_markers(episode, cameras, ox: int, oz: int, cell: int) -> list:
    """Draw numbered discs for cameras pinned in the orbit viewer.

    Numbered across the episode in pin order and coloured like the camera's frustum, unlike
    the per-leg sample markers of :func:`_markers`.
    """
    r, font = _num(0.6 * cell), 0.75 * cell
    parts = ['<g id="cameras">']
    for cam in cameras:
        pose = episode.get(cam["leg"], {}).get("pose_raw")
        if pose is None or not 0 <= cam["index"] < len(pose):
            continue

        cx, cy = _leg_px(cam["leg"], pose, ox, oz, cell)[cam["index"]]
        order = int(cam["order"])
        size = font if order < 10 else font * 0.78
        parts += [
            '<g id="camera-{:02d}">'.format(order),
            '<circle id="camera-{:02d}-disc" cx="{}" cy="{}" r="{}" fill="{}" '
            'stroke="none"/>'.format(order, _num(cx), _num(cy), r, cam["color"]),
            '<text id="camera-{:02d}-label" x="{}" y="{}" fill="#ffffff" stroke="none" '
            'text-anchor="middle" font-family="{}" font-size="{}">{}</text>'.format(
                order, _num(cx), _num(cy + 0.35 * size), _FIGURE_FONT, _num(size), order
            ),
            "</g>",
        ]

    parts.append("</g>")
    return parts


def _points(leg: str, pose, ox: int, oz: int, cell: int) -> list:
    """Path points in px, offset for the leg, with consecutive duplicates dropped.

    The agent holds still for the brake and hold frames, which would otherwise write
    hundreds of coincident points into the path data.
    """
    pts = []
    for x, y in _leg_px(leg, pose, ox, oz, cell):
        p = (float(x), float(y))
        if not pts or abs(p[0] - pts[-1][0]) > 1e-3 or abs(p[1] - pts[-1][1]) > 1e-3:
            pts.append(p)

    return pts


def _trim(pts, back: float) -> list:
    """The path with every point within ``back`` px of its tip dropped.

    The head occupies that stretch. Moving only the final point back along the heading
    would overshoot the points before it whenever the last steps are shorter than
    ``back``, drawing a spur that doubles back past the head.
    """
    tip = pts[-1]
    for k in range(len(pts) - 2, -1, -1):
        if math.dist(pts[k], tip) >= back:
            return pts[: k + 1]

    return []


def _heading(line, tip, pose):
    """Unit direction from the drawn line's last point to ``tip``.

    Taken from the drawn line rather than the raw path, which makes the head exactly
    parallel to the segment running into it: that segment ends at the notch, which sits
    on this very ray. Reading it off the raw path instead leaves the head visibly askew,
    because a leg's last stored steps can be a fraction of a pixel of jitter.
    """
    if line:
        dx, dy = tip[0] - line[-1][0], tip[1] - line[-1][1]
        norm = math.hypot(dx, dy)
        if norm > 1e-9:
            return dx / norm, dy / norm

    # A leg that never leaves the head's own length (an in-place spin): fall back to the
    # stored yaw. Minecraft yaw 0 faces +z and a left turn decreases it, so the heading is
    # (-sin, cos) in world (x, z) -- and +z is down in the image, so cos is not negated.
    yaw = math.radians(float(np.asarray(pose, dtype=np.float64)[-1, 3]))
    return -math.sin(yaw), math.cos(yaw)


def _arrow(tip, u, width: float):
    """Arrow-head path at ``tip`` pointing along unit vector ``u``, and where the line ends.

    A concave chevron rather than a plain triangle: the return leg is drawn dashed in its
    own colour, and a triangle only two stroke-widths across is indistinguishable from one
    more dash.
    """
    ux, uy = u
    length, half, waist = _HEAD_LEN * width, _HEAD_HALF * width, _HEAD_WAIST * width
    back = (tip[0] - ux * length, tip[1] - uy * length)
    notch = (tip[0] - ux * waist, tip[1] - uy * waist)
    d = " ".join(
        "{} {} {}".format(c, _num(x), _num(y))
        for c, (x, y) in (
            ("M", tip),
            ("L", (back[0] - uy * half, back[1] + ux * half)),
            ("L", notch),
            ("L", (back[0] + uy * half, back[1] - ux * half)),
        )
    )
    return d + " Z", notch


def _leg_group(leg, pose, ox, oz, cell, width, start_dot: bool) -> list:
    """One leg's ``<g>``: the polyline, the arrow head at its end, and maybe a start dot."""
    pts = _points(leg, pose, ox, oz, cell)
    color = LEG_COLORS[leg]
    width *= _LEG_WIDTH.get(leg, 1.0)
    line = _trim(pts, _HEAD_WAIST * width)
    u = _heading(line, pts[-1], pose)
    arrow, notch = _arrow(pts[-1], u, width)
    line = line + [notch]

    d = " ".join(
        "{} {} {}".format("M" if k == 0 else "L", _num(x), _num(y)) for k, (x, y) in enumerate(line)
    )
    dash = _LEG_DASH.get(leg)
    dash_attr = (
        'stroke-dasharray="{} {}" '.format(_num(dash[0] * width), _num(dash[1] * width))
        if dash
        else ""
    )

    out = [
        '<g id="trajectory-{}" fill="{}" stroke="{}">'.format(leg, color, color),
        '<path id="trajectory-{}-line" fill="none" stroke-width="{}" '
        'stroke-linecap="round" stroke-linejoin="round" {}d="{}"/>'.format(
            leg, _num(width), dash_attr, d
        ),
        '<path id="trajectory-{}-arrow" stroke="none" d="{}"/>'.format(leg, arrow),
    ]
    if start_dot:
        out.append(
            '<circle id="trajectory-{}-start" cx="{}" cy="{}" r="{}" stroke="none"/>'.format(
                leg, _num(pts[0][0]), _num(pts[0][1]), _num(width * 0.9)
            )
        )

    out.append("</g>")
    return out


def _legend_height(legs, cell: int, terrain=()) -> int:
    """Pixel height of the legend band: a row per leg, then the terrain classes in columns."""
    rows = len(legs) + int(math.ceil(len(terrain) / float(_LEGEND_COLS)))
    return int(round((2 * _LEGEND_PAD + _LEGEND_ROW * rows) * cell))


def _terrain_legend_rows(terrain, top: float, cell: int, total: int) -> list:
    """Swatch, name and share for each terrain class, laid out in columns."""
    font = 0.95 * cell
    side = 1.15 * cell
    parts = []
    for k, (name, colour, count) in enumerate(terrain):
        col, row_i = k % _LEGEND_COLS, k // _LEGEND_COLS
        x = (0.6 + col * _LEGEND_COL_W) * cell
        row = top + (_LEGEND_PAD + _LEGEND_ROW * (row_i + 0.5)) * cell
        pct = 100.0 * count / total if total else 0.0
        # A class that is present but rare should not read as "0%", which looks like a bug.
        # Escaped: a bare "<" in text content makes the document malformed XML.
        share = html.escape("<1%") if 0 < pct < 0.5 else "{:.0f}%".format(pct)
        parts += [
            '<g id="legend-terrain-{}">'.format(name),
            '<rect id="legend-terrain-{}-swatch" x="{}" y="{}" width="{}" height="{}" '
            'fill="#{:02x}{:02x}{:02x}"/>'.format(
                name, _num(x), _num(row - side / 2), _num(side), _num(side), *colour
            ),
            '<text id="legend-terrain-{}-label" x="{}" y="{}" font-family="{}" '
            'font-size="{}" fill="#222222">{} {}</text>'.format(
                name,
                _num(x + side + 0.3 * cell),
                _num(row + 0.34 * font),
                _FIGURE_FONT,
                _num(font),
                name,
                share,
            ),
            "</g>",
        ]

    return parts


def _legend(legs, top: float, cell: int, width: float, terrain=(), labels=None) -> list:
    """A legend band below the map: one row per leg, then the terrain classes."""
    labels = {**_LEG_LABELS, **(labels or {})}
    font = 1.05 * cell
    parts = ['<g id="legend">']
    for k, leg in enumerate(legs):
        w = width * _LEG_WIDTH.get(leg, 1.0)
        row = top + (_LEGEND_PAD + _LEGEND_ROW * (k + 0.5)) * cell
        tip = (3.6 * cell, row)
        arrow, notch = _arrow(tip, (1.0, 0.0), w)
        dash = _LEG_DASH.get(leg)
        dash_attr = (
            'stroke-dasharray="{} {}" '.format(_num(dash[0] * w), _num(dash[1] * w)) if dash else ""
        )
        parts += [
            '<g id="legend-{}" fill="{}" stroke="{}">'.format(
                leg, LEG_COLORS[leg], LEG_COLORS[leg]
            ),
            '<path id="legend-{}-line" fill="none" stroke-width="{}" stroke-linecap="round" '
            '{}d="M {} {} L {} {}"/>'.format(
                leg, _num(w), dash_attr, _num(0.6 * cell), _num(row), _num(notch[0]), _num(row)
            ),
            '<path id="legend-{}-arrow" stroke="none" d="{}"/>'.format(leg, arrow),
            '<text id="legend-{}-label" x="{}" y="{}" stroke="none" '
            'font-family="{}" font-size="{}">{}</text>'.format(
                leg,
                _num(tip[0] + 0.5 * cell),
                _num(row + 0.35 * font),
                _FIGURE_FONT,
                _num(font),
                labels[leg],
            ),
            "</g>",
        ]

    if terrain:
        total = sum(c for _, _, c in terrain)
        parts += _terrain_legend_rows(terrain, top + _LEGEND_ROW * len(legs) * cell, cell, total)

    parts.append("</g>")
    return parts


def _terrain_source(surface) -> str:
    """Where the terrain raster came from, for the figure's description.

    Grid-captured rasters have a radius; ones derived from a captured world save cover
    whatever box was read and have none, so neither key is assumed.
    """
    if not surface:
        return "not captured"

    if surface.get("source") == "world_save":
        return "from the world save"

    radius = surface.get("radius")
    return "captured radius {}".format(radius) if radius is not None else "captured"


def topdown_svg(
    episode: dict,
    cell: int = 10,
    legs=("fwd", "bwd"),
    line_width: float = 0.3,
    terrain_opacity: float = 0.85,
    legend: bool = True,
    samples=None,
    cameras=None,
    labels=None,
) -> str:
    """Render one episode as a top-down SVG figure.

    Args:
        episode: An episode dict from :func:`visualization.episodes.iter_episodes`.
        cell: Pixel side length of one world block.
        legs: Legs to draw the trajectory for, in draw order; empty draws the map alone.
        line_width: Trajectory stroke width, in blocks.
        terrain_opacity: Fill opacity of the terrain, so the path reads over it.
        legend: Add a key for the drawn legs in a band below the map.
        cameras: Cameras pinned in the orbit viewer, as
            ``[{order, leg, index, color}]`` with ``index`` local to the leg. Drawn as
            numbered discs in each camera's own colour, so the map, the frusta in the
            3-D view and the exported view borders all agree.
        samples: Frame indices per leg (from
            :func:`visualization.frames.sample_indices`) to mark on the map, so each
            written first-person PNG can be placed. Markers follow the path, and the PNG
            names number them in that same order.
        labels: Legend text per leg, overriding the defaults -- e.g. to put the frame
            range a split was made at next to "context".

    Returns:
        The SVG document as a string.
    """
    legs = [leg for leg in legs if len(episode.get(leg, {}).get("pose_raw", [])) > 0]
    ox, oz, cols, rows = _extent(episode, legs or LEG_COLORS.keys())
    map_px_w, map_px_h = cols * cell, rows * cell
    show_legend = bool(legend and legs)
    terrain = _terrain_legend(episode, _top_raster(episode), cell) if show_legend else []
    height_px = map_px_h + (_legend_height(legs, cell, terrain) if show_legend else 0)

    meta = episode.get("meta", {})
    surface = meta.get("surface")
    title = "{} (seed {})".format(episode["key"], meta.get("seed", "?"))
    desc = "{}x{} blocks at world (x={}, z={}), {}+{}+{} frames; terrain {}".format(
        cols,
        rows,
        ox,
        oz,
        meta.get("n_forward", "?"),
        meta.get("n_turn", "?"),
        meta.get("n_return", "?"),
        _terrain_source(surface),
    )

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}">'.format(map_px_w, height_px, map_px_w, height_px),
        "<title>{}</title>".format(html.escape(title)),
        "<desc>{}</desc>".format(html.escape(desc)),
        # A ground plate under everything, so unobserved columns and the terrain-free
        # fallback both read as "no data" rather than as a hole in the page.
        '<rect id="ground" x="0" y="0" width="{}" height="{}" fill="{}"/>'.format(
            map_px_w, map_px_h, _NO_TERRAIN
        ),
    ]
    parts += _terrain_groups(episode, cell, terrain_opacity)

    if legs:
        parts.append('<g id="trajectory">')
        for k, leg in enumerate(legs):
            # Only the first leg gets a start dot: each later leg begins exactly where the
            # previous one ended, so its dot would land on that leg's arrow head.
            parts += _leg_group(
                leg, episode[leg]["pose_raw"], ox, oz, cell, line_width * cell, start_dot=k == 0
            )
        parts.append("</g>")

    if samples:
        # After the trajectory, so a marker is never buried under the line it sits on.
        parts.append('<g id="samples">')
        for leg in legs:
            if samples.get(leg):
                parts += _markers(leg, episode[leg]["pose_raw"], samples[leg], ox, oz, cell)
        parts.append("</g>")

    if cameras:
        # After the samples, so a pinned camera is never buried under a sample marker.
        parts += _camera_markers(episode, cameras, ox, oz, cell)

    if show_legend:
        parts += _legend(legs, map_px_h, cell, line_width * cell, terrain, labels)

    parts.append("</svg>")
    return "\n".join(parts) + "\n"

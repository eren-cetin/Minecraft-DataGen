"""MineRL env spec for retrieval collection.

The TECO ``SimpleExplore`` setup (``external/collect-minecraft/env.py``) extended
with the two capabilities the there-and-back rollout needs:

- ``ObservationFromCurrentLocation`` -- ground-truth per-frame
  ``location_stats/{xpos, ypos, zpos, yaw, pitch}``;
- ``AbsoluteMovementCommands`` actionables (``tp`` / ``setYaw`` / ``setPitch``)
  driving the teleport-replay return leg.

World generation, keyboard actions, camera, time freeze and spawning are copied
verbatim from TECO so the forward leg matches the training distribution.
"""

import logging
import random
from typing import List

import numpy as np
from minerl.herobraine.env_specs.simple_embodiment import (
    SIMPLE_KEYBOARD_ACTION,
    SimpleEmbodimentEnvSpec,
)
from minerl.herobraine.hero import handlers, spaces
from minerl.herobraine.hero.handler import Handler
from minerl.herobraine.hero.handlers.agent.action import Action
from minerl.herobraine.hero.handlers.agent.observations.location_stats import (
    ObservationFromCurrentLocation,
)
from minerl.herobraine.hero.handlers.translation import TranslationHandler
from minerl.herobraine.hero.mc import INVERSE_KEYMAP

from .blocks import NO_HEIGHT, UNOBSERVED, block_id

log = logging.getLogger(__name__)

# Verbatim from TECO's env.py: amplified-terrain generator with a fixed biome slot.
WORLD_GENERATOR_OPTIONS = """{
    "coordinateScale": 684.412,
    "heightScale": 684.412,
    "lowerLimitScale": 512.0,
    "upperLimitScale": 512.0,
    "depthNoiseScaleX": 200.0,
    "depthNoiseScaleZ": 200.0,
    "depthNoiseScaleExponent": 0.5,
    "mainNoiseScaleX": 80.0,
    "mainNoiseScaleY": 160.0,
    "mainNoiseScaleZ": 80.0,
    "baseSize": 8.5,
    "stretchY": 12.0,
    "biomeDepthWeight": 1.0,
    "biomeDepthOffset": 0.0,
    "biomeScaleWeight": 1.0,
    "biomeScaleOffset": 0.0,
    "seaLevel": 1,
    "useCaves": true,
    "useDungeons": false,
    "dungeonChance": 8,
    "useStrongholds": false,
    "useVillages": false,
    "useMineShafts": false,
    "useTemples": false,
    "useMonuments": false,
    "useMansions": false,
    "useRavines": false,
    "useWaterLakes": false,
    "waterLakeChance": 4,
    "useLavaLakes": false,
    "lavaLakeChance": 80,
    "useLavaOceans": false,
    "fixedBiome": %d,
    "biomeSize": 8,
    "riverSize": 1,
    "dirtSize": 33,
    "dirtCount": 10,
    "dirtMinHeight": 0,
    "dirtMaxHeight": 256,
    "gravelSize": 33,
    "gravelCount": 8,
    "gravelMinHeight": 0,
    "gravelMaxHeight": 256,
    "graniteSize": 33,
    "graniteCount": 10,
    "graniteMinHeight": 0,
    "graniteMaxHeight": 80,
    "dioriteSize": 33,
    "dioriteCount": 10,
    "dioriteMinHeight": 0,
    "dioriteMaxHeight": 80,
    "andesiteSize": 33,
    "andesiteCount": 10,
    "andesiteMinHeight": 0,
    "andesiteMaxHeight": 80,
    "coalSize": 17,
    "coalCount": 20,
    "coalMinHeight": 0,
    "coalMaxHeight": 128,
    "ironSize": 9,
    "ironCount": 20,
    "ironMinHeight": 0,
    "ironMaxHeight": 64,
    "goldSize": 9,
    "goldCount": 2,
    "goldMinHeight": 0,
    "goldMaxHeight": 32,
    "redstoneSize": 8,
    "redstoneCount": 8,
    "redstoneMinHeight": 0,
    "redstoneMaxHeight": 16,
    "diamondSize": 8,
    "diamondCount": 1,
    "diamondMinHeight": 0,
    "diamondMaxHeight": 16,
    "lapisSize": 7,
    "lapisCount": 1,
    "lapisCenterHeight": 16,
    "lapisSpread": 16
}"""


class AbsoluteMoveAction(Action):
    """One ``AbsoluteMovementCommands`` verb (``tp`` / ``setYaw`` / ``setPitch``).

    MineRL only sends commands for keys present in the action dict, so physics
    steps must simply omit these keys.

    Warning:
        ``action_space.no_op()`` zero-fills every key, which here means
        "teleport to the origin" -- never step this spec with ``no_op()``;
        build action dicts with :func:`minecraft_datagen.control.policy.env_action`.
    """

    def __init__(self, command, size):
        super().__init__(
            command, spaces.Box(low=-640000.0, high=640000.0, shape=[size], dtype=np.float32)
        )

    def xml_template(self) -> str:
        """The Malmo element enabling tp/setYaw/setPitch commands."""
        return str("<AbsoluteMovementCommands/>")

    def from_universal(self, x):
        """No dataset translation; absolute moves never appear in recorded data."""
        return np.zeros(self.space.shape, dtype=np.float32)


class PersistentWorldGenerator(handlers.DefaultWorldGenerator):
    """The TECO world generator, minus the automatic teardown of the world folder.

    Malmo names a world ``TEMP_<port>_<uuid>`` when ``destroyAfterUse`` is true -- the
    default, and MineRL's own handler never emits the attribute at all -- and
    ``MapFileHelper.cleanupTemporaryWorlds`` deletes every folder with that prefix each
    time a world is created. Emitting ``destroyAfterUse="false"`` drops the prefix, so the
    folder stops matching and survives.

    Cleanup only runs when the next world is created, so a capture taken before the next
    ``reset()`` succeeds either way; this allows capturing later, at the cost of a world folder
    per episode on disk.
    """

    def xml_template(self) -> str:
        """``DefaultWorldGenerator`` with the world-folder reaper turned off."""
        return str(
            """<DefaultWorldGenerator
                forceReset="{{force_reset | string | lower}}"
                destroyAfterUse="false"
                generatorOptions='{{generator_options}}'/>
            """
        )


class TerrainGridObservation(TranslationHandler):
    """Three terrain grids around the agent, in the one element Malmo allows.

    MineRL 0.4.4 ships no Python handler for ``ObservationFromGrid``, so this supplies one,
    injecting raw Malmo XML like :class:`AbsoluteMoveAction`. ``AgentHandlers`` allows at
    most one ``<ObservationFromGrid>``, so all three are ``<Grid>`` siblings inside it.

    ``surface`` projects down from the agent's feet and so misses anything overhead;
    ``canopy`` projects from ``canopy_up`` above, so trees and hilltops appear. ``height``
    is an unprojected 3-D cuboid (those include ``"air"``; projected grids omit air columns
    and can return a short array) whose top non-air level per column gives elevation.

    Names map to ids here rather than strings: ``spaces.Text`` cannot be flattened and its
    ``contains`` touches ``np.unicode``. Grids follow the agent because the mission XML is
    fixed at reset, before the walk's extent is known.
    """

    # Deep enough that every column finds something: a column that is air throughout is
    # omitted entirely, making the array short and unreshapeable. Costs nothing, since the
    # scan breaks at the first hit.
    Y_DOWN = 128

    def __init__(
        self, radius: int, canopy_up: int = 16, height_radius: int = 10, height_span: int = 8
    ):
        self.radius = int(radius)
        self.canopy_up = int(canopy_up)
        self.height_radius = int(height_radius)
        self.height_span = int(height_span)
        self.side = 2 * self.radius + 1
        self.height_side = 2 * self.height_radius + 1
        self.height_levels = 2 * self.height_span + 1
        self._warned = set()
        flat = spaces.Box(low=0, high=255, shape=(self.side, self.side), dtype=np.uint8)
        super().__init__(
            spaces.Dict(
                {
                    "surface": flat,
                    "canopy": spaces.Box(
                        low=0, high=255, shape=(self.side, self.side), dtype=np.uint8
                    ),
                    "height": spaces.Box(
                        low=-32768,
                        high=32767,
                        shape=(self.height_side, self.height_side),
                        dtype=np.int16,
                    ),
                }
            )
        )

    def to_string(self) -> str:
        """Key this observation lands under in the observation dict."""
        return "terrain_grid"

    def _grid_xml(self, name, radius, y_min, y_max, project) -> str:
        return (
            '<Grid name="{}" absoluteCoords="false" projectDown="{}">'
            '<min x="{}" y="{}" z="{}"/><max x="{}" y="{}" z="{}"/></Grid>'
        ).format(
            name,
            "true" if project else "false",
            -radius,
            y_min,
            -radius,
            radius,
            y_max,
            radius,
        )

    def xml_template(self) -> str:
        """The single Malmo element carrying all three grids."""
        return str(
            "<ObservationFromGrid>"
            + self._grid_xml("surface", self.radius, -self.Y_DOWN, 0, True)
            + self._grid_xml("canopy", self.radius, -self.Y_DOWN, self.canopy_up, True)
            + self._grid_xml(
                "height", self.height_radius, -self.height_span, self.height_span, False
            )
            + "</ObservationFromGrid>"
        )

    def _projected(self, x, name):
        """One projected grid as a ``(side, side)`` id raster; all-unobserved if unusable.

        Malmo emits the cells x-fastest within z, so the reshape puts z on rows: cell
        ``[dz, dx]`` is ``dx - radius`` east and ``dz - radius`` south of the agent.
        """
        cells = x.get(name)
        want = self.side * self.side
        if not isinstance(cells, list) or len(cells) != want:
            # A short array means some column was air through the whole window. Warn once
            # and yield an all-unobserved tick rather than kill a 20-minute episode.
            if name not in self._warned:
                self._warned.add(name)
                log.warning(
                    "%s grid: expected %d cells, got %s; tick dropped",
                    name,
                    want,
                    "missing" if cells is None else len(cells),
                )
            return np.full((self.side, self.side), UNOBSERVED, dtype=np.uint8)

        return np.fromiter((block_id(c) for c in cells), dtype=np.uint8, count=want).reshape(
            self.side, self.side
        )

    def _height(self, x):
        """Top-most non-air level per column, relative to the agent's feet.

        The dense cuboid arrives ordered x fastest, then z, then y, so it reshapes to
        ``(levels, side, side)`` = ``(y, z, x)``.
        """
        cells = x.get("height")
        want = self.height_levels * self.height_side * self.height_side
        if not isinstance(cells, list) or len(cells) != want:
            if "height" not in self._warned:
                self._warned.add("height")
                log.warning(
                    "height grid: expected %d cells, got %s; tick dropped",
                    want,
                    "missing" if cells is None else len(cells),
                )
            return np.full((self.height_side, self.height_side), NO_HEIGHT, dtype=np.int16)

        solid = np.asarray([c != "air" for c in cells], dtype=bool).reshape(
            self.height_levels, self.height_side, self.height_side
        )
        # Highest level index that is solid, per column; -span is the window's floor.
        levels = np.arange(self.height_levels, dtype=np.int16)[:, None, None] - self.height_span
        top = np.where(solid, levels, np.int16(NO_HEIGHT)).max(axis=0)
        return top.astype(np.int16)

    def from_hero(self, x):
        """The three grids, keyed by layer."""
        return {
            "surface": self._projected(x, "surface"),
            "canopy": self._projected(x, "canopy"),
            "height": self._height(x),
        }

    def from_universal(self, x):
        """No dataset translation; the grids never appear in recorded MineRL data."""
        return {
            "surface": np.full((self.side, self.side), UNOBSERVED, dtype=np.uint8),
            "canopy": np.full((self.side, self.side), UNOBSERVED, dtype=np.uint8),
            "height": np.full((self.height_side, self.height_side), NO_HEIGHT, dtype=np.int16),
        }


class LineOfSightObservation(TranslationHandler):
    """Metric distance from the eye to the first surface along the view-centre ray.

    Computed server-side against the world rather than read off the rasterizer, which makes
    it the one independent reference for validating a depth map against.

    Two limits are baked into the mod: the ray is capped at 50 blocks and the key is absent
    when nothing is hit, so "no hit" and "beyond 50" are indistinguishable; and it uses the
    tick-boundary camera while frames are rendered interpolated, so expect a small
    motion-dependent offset rather than exact equality.
    """

    MISS = -1.0

    def __init__(self):
        super().__init__(spaces.Box(low=-1.0, high=1e4, shape=(), dtype=np.float32))

    def to_string(self) -> str:
        """Key this observation lands under in the observation dict."""
        return "line_of_sight"

    def xml_template(self) -> str:
        """The Malmo element enabling the view-centre ray probe."""
        return str("<ObservationFromRay/>")

    def from_hero(self, x):
        """Distance in blocks, or ``MISS`` when the ray hit nothing within its cap."""
        los = x.get("LineOfSight")
        if not isinstance(los, dict) or "distance" not in los:
            return np.float32(self.MISS)

        return np.float32(los["distance"])

    def from_universal(self, x):
        """No dataset translation; the probe never appears in recorded MineRL data."""
        return np.float32(self.MISS)


class _DepthFrameHandler(TranslationHandler):
    """Shared plumbing for the two halves of a depth-carrying frame.

    Requires this repo's patched Malmo mod, where ``want_depth`` makes a frame ``W*H*4``
    bytes of RGBA followed by ``W*H*4`` bytes of float32 linear depth in blocks. Stock Malmo
    autoscales depth per frame into the alpha byte and never sends the scaling window, so it
    cannot be inverted.

    Split into two handlers rather than one returning a dict because MineRL requires an
    observable literally named ``pov``. Both emit the same ``<VideoProducer>``, which is
    deduped by tag. Both planes arrive bottom-up from ``glReadPixels`` and are flipped here.
    """

    def __init__(self, video_resolution, space):
        self.video_resolution = tuple(video_resolution)
        self.width, self.height = int(video_resolution[0]), int(video_resolution[1])
        super().__init__(space)

    def xml_template(self) -> str:
        """The Malmo element requesting frames with the depth plane attached."""
        return str(
            '<VideoProducer want_depth="true">'
            "<Width>{{ width }}</Width><Height>{{ height }}</Height>"
            "</VideoProducer>"
        )

    def _planes(self, x):
        """``(rgb, depth)`` from the frame buffer, or ``(None, None)`` if it is unusable."""
        raw = x.get("pov")
        n = self.height * self.width
        if raw is None or len(raw) < n * 8:
            return None, None

        buf = np.frombuffer(raw, dtype=np.uint8)
        rgba = buf[: n * 4].reshape(self.height, self.width, 4)[::-1, :, :]
        # Explicit little-endian: LWJGL allocates the buffer in native order, which is
        # little-endian on x86.
        depth = np.frombuffer(buf[n * 4 : n * 8].tobytes(), dtype="<f4").reshape(
            self.height, self.width
        )[::-1, :]
        return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(depth)


class POVWithDepthObservation(_DepthFrameHandler):
    """The RGB half of a depth-carrying frame; named ``pov`` so MineRL is unaffected."""

    def __init__(self, video_resolution):
        w, h = int(video_resolution[0]), int(video_resolution[1])
        super().__init__(
            video_resolution, spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8)
        )

    def to_string(self) -> str:
        """MineRL requires this exact key; see the base class."""
        return "pov"

    def from_hero(self, x):
        """The RGB plane."""
        rgb, _ = self._planes(x)
        return np.zeros(self.space.shape, dtype=np.uint8) if rgb is None else rgb

    def from_universal(self, x):
        """No dataset translation; recorded MineRL data carries no depth frames."""
        return np.zeros(self.space.shape, dtype=np.uint8)


class DepthObservation(_DepthFrameHandler):
    """The depth half: per-pixel eye-space z in blocks, saturating at the far plane.

    Same convention Memory Maze stores (z along the view axis, not ray range), but the far
    plane is ``renderDistanceChunks * 16 * sqrt(2)`` -- a client setting, so it must be
    pinned and recorded with the data or stored depth silently changes meaning.
    """

    def __init__(self, video_resolution):
        w, h = int(video_resolution[0]), int(video_resolution[1])
        super().__init__(
            video_resolution, spaces.Box(low=0.0, high=np.inf, shape=(h, w), dtype=np.float32)
        )

    def to_string(self) -> str:
        """Key this observation lands under in the observation dict."""
        return "depth"

    def from_hero(self, x):
        """The float32 depth plane, in blocks."""
        _, depth = self._planes(x)
        return np.zeros(self.space.shape, dtype=np.float32) if depth is None else depth

    def from_universal(self, x):
        """No dataset translation; recorded MineRL data carries no depth frames."""
        return np.zeros(self.space.shape, dtype=np.float32)


class RetrievalExplore(SimpleEmbodimentEnvSpec):
    """TECO ``SimpleExplore`` + ground-truth poses + absolute-movement commands."""

    def __init__(
        self,
        *args,
        biomes=None,
        grid_radius=0,
        canopy_up=16,
        height_radius=10,
        height_span=8,
        line_of_sight=False,
        include_depth=False,
        keep_world=False,
        **kwargs,
    ):
        # Read by create_observables and create_actionables, which the base __init__ calls.
        self.grid_radius = int(grid_radius)
        self.canopy_up = int(canopy_up)
        self.height_radius = int(height_radius)
        self.height_span = int(height_span)
        self.line_of_sight = bool(line_of_sight)
        self.include_depth = bool(include_depth)
        self.keep_world = bool(keep_world)
        if "name" not in kwargs:
            # The gym registry keys on this name and gym.make() reuses whatever spec was
            # registered under it, so it has to encode the observation space: otherwise a
            # second spec with a different radius silently gets the first one's obs.
            kwargs["name"] = (
                "RetrievalExplore-v0"
                if self.grid_radius <= 0
                else "RetrievalExplore-g{}-v0".format(self.grid_radius)
            )
            if self.line_of_sight:
                kwargs["name"] = kwargs["name"].replace("-v0", "-los-v0")
            if self.include_depth:
                kwargs["name"] = kwargs["name"].replace("-v0", "-d-v0")
            if self.keep_world:
                kwargs["name"] = kwargs["name"].replace("-v0", "-w-v0")
        self.biomes = biomes
        super().__init__(*args, **kwargs)

    def create_observables(self) -> List[handlers.TranslationHandler]:
        """POV frames, ground-truth location_stats, and optionally the terrain grids."""
        # Only one <VideoProducer> may exist -- get_consolidated_xml dedups by tag -- so the
        # depth-carrying handler replaces the stock POV rather than joining it.
        obs = [
            POVWithDepthObservation(self.resolution)
            if self.include_depth
            else handlers.POVObservation(self.resolution),
            ObservationFromCurrentLocation(),
        ]
        if self.include_depth:
            obs.append(DepthObservation(self.resolution))
        if self.grid_radius > 0:
            obs.append(
                TerrainGridObservation(
                    self.grid_radius,
                    canopy_up=self.canopy_up,
                    height_radius=self.height_radius,
                    height_span=self.height_span,
                )
            )
        if self.line_of_sight:
            obs.append(LineOfSightObservation())

        return obs

    def create_actionables(self) -> List[Handler]:
        """TECO keyboard + camera actions plus the absolute-movement verbs."""
        return (
            [
                handlers.KeybasedCommandAction(k, v)
                for k, v in INVERSE_KEYMAP.items()
                if k in SIMPLE_KEYBOARD_ACTION
            ]
            + [handlers.CameraAction()]
            + [
                AbsoluteMoveAction("tp", 3),
                AbsoluteMoveAction("setYaw", 1),
                AbsoluteMoveAction("setPitch", 1),
            ]
        )

    def create_rewardables(self) -> List[Handler]:
        """No rewards."""
        return []

    def create_agent_start(self) -> List[Handler]:
        """Default spawn."""
        return []

    def create_agent_handlers(self) -> List[Handler]:
        """No extra agent handlers."""
        return []

    def create_server_world_generators(self) -> List[Handler]:
        """The TECO amplified-terrain generator with a fixed random biome."""
        generator = PersistentWorldGenerator if self.keep_world else handlers.DefaultWorldGenerator
        if self.biomes is not None:
            biome = random.choice(self.biomes)
            return [
                generator(force_reset="true", generator_options=WORLD_GENERATOR_OPTIONS % biome)
            ]

        return [generator(force_reset=True)]

    def create_server_quit_producers(self) -> List[Handler]:
        """No server-side episode timeout."""
        return []

    def create_server_decorators(self) -> List[Handler]:
        """No decorators."""
        return []

    def create_server_initial_conditions(self) -> List[Handler]:
        """Frozen daytime, mob spawning on (as in TECO)."""
        return [
            handlers.TimeInitialCondition(allow_passage_of_time=False),
            handlers.SpawningInitialCondition(allow_spawning=True),
        ]

    def determine_success_from_rewards(self, rewards: list) -> bool:
        """Never 'successful'; episodes are fixed-length rollouts."""
        return False

    def is_from_folder(self, folder: str) -> bool:
        """Not loadable from a dataset folder."""
        return False

    def get_docstring(self):
        """No docstring payload."""
        return """"""

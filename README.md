# Minecraft-DataGen

Minecraft datasets for SMART in the [MemoryMaze-DataGen](https://github.com/eren-cetin/MemoryMaze-DataGen)
shard layout (`shard-*.tar` / `train-*.tar` + `dataset.json`), so the same streaming
dataloaders work on both. Two pipelines share one `minecraft_datagen` package:

- **Convert** (`mc-convert-teco`): re-store the raw [TECO](https://github.com/wilson1yan/teco)
  **Minecraft dataset** as WebDataset shards, with dead-reckoned poses and a
  video-estimated height track.
- **Collect** (`mc-build-retrieval`): generate **there-and-back retrieval episodes** with
  MineRL 0.4.4 (the TECO `SimpleExplore` setup: swampland biome, hop policy, 128x128 POV),
  extended with ground-truth pose observations and an absolute-movement (teleport)
  return leg:
  - *forward* -- genuine physics under the TECO random hop policy, per-frame
    ground-truth `(x, y, z, yaw, pitch)` recorded from the simulator;
  - *rotation* -- brake noops + real +-20 deg camera steps summing to exactly 180;
  - *return* -- the forward pose track replayed backwards (yaw+180) via per-tick
    `tp`/`setYaw` commands, so it retraces the forward path exactly on any terrain
    (jumps become descents; no physics drift, no impossible climbs).

  Output shards use the Memory Maze retrieval legs layout (`fwd|turn|bwd`) with the
  Minecraft fields (`<leg>.mp4` or `<leg>.image.npy`, `<leg>.action.npy`,
  `<leg>.agent_pos.npy`, `<leg>.agent_dir.npy`, `<leg>.pose_raw.npy`, `json`).

## SMART data

SMART trains on the LoopCraft dataset of MilliVid (`charatan/loopcraft` on Hugging Face) and is
evaluated on 2048-frame LoopCraft test walks. `<smart>` below is the SMART checkout, which expects
the converted training shards in `data/loopcraft/train` and the test set in
`data/loopcraft/eval/2048x256x256`. Install first (see [Install](#install)).

**Training set.** Download the `train_videos` folder (200k episodes, ~745 GB) into
`data/loopcraft`, then convert it (writes `<smart>/data/loopcraft/train`; resumable):

```bash
hf download charatan/loopcraft --repo-type dataset --include "train_videos/*" --local-dir data/loopcraft
RAW_ROOT=data/loopcraft OUT_ROOT=<smart>/data/loopcraft JOBS=32 ./scripts/convert_loopcraft.sh
```

The Hub limits file resolutions per account, so a download of this many files may need
reruns. Shards hold the source mp4 bytes, so the output is as large as the input; run
`scripts/reap_loopcraft_raw.py` alongside the converter (see its header) to delete the raw
episodes shard by shard. SMART's `scripts/data/encode_loopcraft.sh` then encodes frames 0-600
of every episode.

**Test set.** The released evaluation set is the reference: Minecraft worlds are not seeded,
so a rebuild draws new walks. It was built with the LoopCraft generator in
`external/loopcraft-datagen` (test split, 2048 frames, Chamfer selection over the whole tail,
tail at least 15 blocks from the first 256 frames, and every 512-frame stretch of the tail
within 4 blocks of them), then the released walk-length filter (123.65 blocks over the first
1024 frames), which keeps about 1 in 10 walks (240 of 2500):

```bash
git submodule update --init external/loopcraft-datagen
MINERL_HEADLESS=1 PYTHONPATH=external/loopcraft-datagen bash scripts/run_headless.sh -m source.worker --path data/loopcraft-test-raw --num-examples 2500 --num-frames 2048 --split test --chamfer-window 2048 --min-drift 15 --touch-every 512 --touch-radius 4 --num-candidates 300 --num-workers 1 --worker-id 0
.venv/bin/python scripts/filter_loopcraft_raw.py data/loopcraft-test-raw data/loopcraft-test-kept --cut 123.65
PYTHONPATH=. .venv/bin/python -m minecraft_datagen.cli.convert_loopcraft 'inputs=[data/loopcraft-test-kept]' output_dir=<smart>/data/loopcraft/eval/2048x256x256 jobs=5 samples_per_shard=32
.venv/bin/python scripts/loopcraft_scene_keys.py <smart>/data/loopcraft/eval/2048x256x256 --frames 2048
```

The generator splits work with `--num-workers W --worker-id k` (one Minecraft instance each)
and skips episodes already on disk, so it can be rerun to resume.

## Raw input format (convert pipeline)

The TECO release (Internet Archive, `minecraft_marsh_dataset_*`) unpacks to:

```
minecraft/
  train/<chunk>/<episode>.mp4   # 128x128x3 uint8 egocentric video, 301 frames
  train/<chunk>/<episode>.npz   # {"actions": (301,) int32} discrete action ids
  test/...
```

There are no camera poses in the raw data; poses are dead-reckoned from the actions
(the collect pipeline records real ones instead).

## Install

One Python 3.9 venv serves both pipelines:

```bash
bash scripts/install_minerl.sh   # needs internet + java 8, ~20 min first run
```

MineRL 0.4.4 needs the legacy `gym==0.19` stack, which caps the venv at Python 3.9 and cannot
be built by `uv sync`. The script pins pip 23 + setuptools 65 in the venv, patches the minerl
sdist's Malmo `build.gradle` to use the mirrored `vendor/maven_repo` (for `MixinGradle:dcfaf61`),
runs the gradle Minecraft build, and installs this package editable so the `mc-*` console
scripts work. It is idempotent; rerun it to repair.

Do not run `uv sync`. `uv run <cmd>` works because `pyproject.toml` sets
`[tool.uv] managed = false`; `.venv/bin/mc-*` and `.venv/bin/python -m
minecraft_datagen.cli.<name>` work too.

```bash
uv run mc-render-svg dataset=<shard dir>
```

## Convert

```bash
./scripts/convert_minecraft.sh eval          # or train / both; JOBS=48 to scale
```

Verify pose/video alignment after converting: `mc-verify-sample dataset_dir=out/train
num_samples=4` renders `[RGB | plucker moment | plucker direction]` panels -- the
direction panel's hue field must pan exactly when (and the way) the camera turns.

## Collect retrieval episodes

Run headless through `scripts/run_headless.sh` (it handles java 8, xvfb, and the headless
traps below); generation is parallel and resumable (present shards are skipped on rerun).
On GPU nodes the wrapper auto-enables **VirtualGL's EGL backend** (the MineRL docs'
recipe: `vglrun` renders the client's GLX on the GPU while Xvfb serves the 2D side).
`NO_VGL=1` forces the CPU path; `VGL_DEVICE=eglN` picks the GPU. Each instance wants
~2 GB RAM:

```bash
bash scripts/run_headless.sh -m minecraft_datagen.cli.build_retrieval n_samples=10 jobs=2 local_dir=<out dir>
```

To spread a build over machines, give each process `num_workers=<W> worker_id=<k>`; worker `k`
builds the shards `s` with `s % W == k`.

### LoopCraft-aligned episodes

`configs/build_retrieval.yaml` is the TECO Minecraft recipe. `configs/build_retrieval_loopcraft.yaml`
is the same there-and-back structure with the hyperparameters of the LoopCraft generator, so an
eval episode matches the distribution a LoopCraft-trained model saw. Select it with
`--config-name`; `n_forward` drives `n_return` and the output directory by interpolation:

```bash
bash scripts/run_headless.sh -m minecraft_datagen.cli.build_retrieval --config-name build_retrieval_loopcraft n_samples=4 samples_per_shard=4 jobs=1 base_seed=100000 n_forward=128
```

What differs from the TECO recipe (matched to the released LoopCraft data):

| knob | TECO | LoopCraft | note |
|---|---|---|---|
| `env.resolution` / `env.store_resolution` | 128 / none | 512 / 256 | LoopCraft renders 512 and box-reduces |
| `policy.kind` | `hop` | `loopwalk` | LoopCraft's bundle walk instead of the TECO hop policy |
| `policy.turn_deg` / `action_repeat` | 20.0 / 5 | 10.0 / 9 | |
| `n_turn` | 21 (6 brake + 9 spin + 6 hold) | 18 (pure spin) | 18 x 10 deg is two of LoopCraft's 9-frame turn units, and emits no noop |
| `init_action_id` | 0 | 1 | with the pure spin, one-hot channel 0 goes unused, so dropping it gives LoopCraft's 3-wide one-hot |
| `min_fwd_displacement` | 8.0 | 3.0 | LoopCraft walks curl more and cover less ground |
| `video_crf` | 15 | 23 | libx264's default, as LoopCraft's PyAV encoder uses |

`env.store_resolution` reduces frames (PIL `BOX`) and depth (2x2 block minimum) at ingest, so
the seen mask, computed from the reduced depth, matches the stored depth pixel for pixel.
`video_crf` sets the libx264 CRF; match the training data (23 for LoopCraft). The seen mask
costs `O(n_forward * T * H * W)`; run it on a GPU node.

#### LoopCraft test-split walks, with the world kept

`configs/build_manual_loopcraft.yaml` collects LoopCraft's own episode shape through this
collector: one 2048-frame walk, no spin, no return (`n_turn: 0`, `n_return: 0`; the shard
carries `fwd.*` alone). The walk is planned by the released test generator --
`policy.kind: lowchamfer` ports `agent.make_low_chamfer_trajectory`: 100 bundle walks are
turtle-simulated, the 10% whose frames `[cutoff, window)` best revisit frames `[0, cutoff)`
are kept, one is replayed -- and an episode is kept only when the agent walked
`min_walk_length` blocks over its first `walk_frames` frames, the released `index.json`
criterion (123.65 over 1024). About 1 in 10 walks pass, so budget ~10 rollouts per kept
episode; `max_retries` is sized for it.
What the LoopCraft generator does not do, this does: `env.keep_world: true` ships the world
save, the walk is seeded, and frame 0 is a settled spawn view.

```bash
bash scripts/run_headless.sh -m minecraft_datagen.cli.build_retrieval --config-name build_manual_loopcraft n_samples=64 jobs=4
```

`configs/build_retrieval_loopcraft_world.yaml` is the there-and-back recipe above with the
world kept and the seen mask skipped: the same walks (same env spec, same seeds), collected
so `mc-orbit-ui` and `mc-render-svg` have the map.

Probing and checks:

- `minecraft_datagen.cli.probe_env` -- smoke-tests the env and measures pose/teleport
  alignment (its argmin render offset is the `frame_lag` value in
  `configs/build_retrieval.yaml`).
- `python -m minecraft_datagen.data.retrieval_webdataset <shard.tar>` -- structural
  check of built shards (leg frame counts, decodability, retrace consistency).

## Top-down maps

Draw an episode's world from above with the agent's path on it:

```bash
.venv/bin/python -m minecraft_datagen.cli.render_topdown_svg dataset=<shard dir> n_samples=4
```

Reads the absolute `pose_raw` track (never `agent_pos`, which is rotated into a
per-episode frame and cannot be joined to world terrain) and, when the episode has one,
the `surface_block.npy` raster. An episode that carries `world.tar` instead (collected with
`env.keep_world` and `grid_radius: 0`) gets its map derived from the save (`world=true`,
the default; `map_margin` blocks of context around the walk) -- the better map anyway,
since it is complete rather than a band along the walk and names every block variant.
Writes `topdown_<key>.svg` per episode into `out_dir`.
Every block is its own `<rect>` with a stable id, grouped by block type, so the figure
stays editable in Affinity Designer / Illustrator / Inkscape. World `x` runs right and
world `z` runs down (north up, the usual Minecraft map orientation). Knobs: `cell_px=10`,
`legs=[fwd,turn,bwd]` (`[]` for the map alone), `line_width`, `terrain_opacity`,
`legend=false`, and `frame_stride=100` to also write the agent's own view at every 100th
frame as PNGs, marked on the map where they were taken.

### Split views: context vs continuation

For figures of what a model was shown and what came after -- one orbit PNG from a fixed
elevated viewpoint and one top-down SVG per episode, the walk split at `context_frames`
(near-black / white for the context, red for the continuation) -- run the batch counterpart
of pinning a view in `mc-orbit-ui`:

```bash
.venv/bin/python -m minecraft_datagen.cli.render_views dataset=<shard dir> context_frames=256 out_dir=outputs/views
```

Needs shards with `world.tar` and a GPU, no Minecraft. `configs/render_views.yaml` holds the
viewpoint (`view.azimuth` / `view.elevation` / `view.distance`, 0 = fit the walk plus
`frame_margin`), `px`, `sky` (the episode's own sun and fog instead of flat blue) and the
map knobs. A there-and-back episode splits on the flat frame axis the same way.

## Browser apps

Two local web servers: one to fly over a collected episode's world, one to author episodes.

### `mc-orbit-ui` -- fly a free camera over an episode's world

```bash
uv run mc-orbit-ui dataset=<shard dir>          # then open the URL it logs
```

Browse a dataset, scrub the frame slider, pin cameras, and export figures: an orbit PNG, the
top-down SVG, and one bordered SVG per pinned camera plus a `pov_renders/*_cameras.json`
manifest tying colour, frame index and count order together. Drag to orbit, wheel to zoom,
WASD to pan, Q/E for height, arrows to turn in place.

**Needs shards collected with `env.keep_world=true`** (see [World capture](#world-capture));
a shard without a world says so rather than rendering an empty box.

### `mc-ui` -- generate episodes and keep the good ones

```bash
bash scripts/run_headless.sh -m minecraft_datagen.ui.app
```

Hosts a live Minecraft, so it needs the headless wrapper. Two workflows:

- **Generate** -- set the seed and the trajectory knobs, roll out a whole episode with the
  hop policy, look at the walk from above, through the agent's eye and from a free camera,
  then keep it or reroll. The seed is the only steering.
- **Drive manually** -- open a world and walk the forward leg yourself, one Minecraft tick
  per keypress: `W` forward, `A`/`Left` and `D`/`Right` to turn, `S` to stand still. Hold a
  key to keep walking. Finish when the walk is the shape you want.

Either way the episode is appended to `train-000000.tar` in the same layout
`mc-build-retrieval` writes.

While you drive, the top-down map is fused live from Malmo's per-tick terrain windows
(`rollout/surface.py`), so `configs/ui.yaml` sets `env.grid_radius: 16`; at 0 the live map
shows the trajectory alone. Once the walk is finished the map is redrawn from the captured
world.

A driven walk retraces all of itself: the form's `Return` box sizes only a generated leg (pass
`n_return` to `/api/drive/start` for a partial return). Only the outbound leg is hand-driven;
the turn block, the teleport-replay return, the retrace check and the world capture stay
automatic. `A`/`D` turn rather than strafe, because the stored action (`N_ACTIONS = 4`: noop,
forward, turn left, turn right) has no id for strafing.

**Keep -> shard** appends the episode to `out_dir/shard` and, unless the env captured depth
live, ray-marches per-frame depth from the episode's world save (see [Depth](#depth)); no
patched jar is needed.

Environment knobs (resolution, live depth, world capture) are fixed when the instance
launches, so changing them means restarting the server. The offline depth block is read per
keep.

### Sky

`mc-orbit-ui`'s **Minecraft sky** checkbox adds the game's sky to offline renders
(`render/sky.py`): gradient, distance fog, sun and moon, and the cloud layer, at the episode's
own time of day. **Move view to this frame** turns it on. It is off otherwise, because fog
ends at the client's render distance (64 blocks), well inside a whole-walk framing. The sky
colours and celestial angle are ported from the game; the horizon gradient, sunrise band and
cloud reach are approximated. Renders use ambient face shading without skylight, so terrain
reads darker than a recorded frame, and entities are not rendered.

## World capture

Minecraft worldgen lives in the Java client: the seed rides the Malmo token, and
`create_server_world_generators` picks the biome with `random.choice` at spec-construction
time. Nothing in a shard could rebuild the world, which is why `mc-orbit-ui` does not try --
it keeps the world instead.

`env.keep_world: true` stores the episode's Anvil save in the shard as `world.tar`
(`level.dat` + `region/*.mca`, ~2-3 MB), and `minecraft_datagen.world` reads it back offline
with a pure-numpy NBT/Anvil reader. That is the exact map, block for block, including
geometry the agent never looked at.

Malmo writes the world only when the integrated server stops, at the next `reset()`, so world
capture costs one extra world generation (~20 s per episode) and is opt-in. The folder survives
that reset because `PersistentWorldGenerator` sets `destroyAfterUse="false"`.

Rendering is a GPU voxel ray-march (`render/voxel.py`) textured from the real 1.11.2 block
textures, models and blockstates inside the Forge jar in the venv, with Minecraft's own
ambient face shading and the swampland grass/foliage tint. Nothing proprietary is vendored;
the atlas is built from the jar at run time and cached.

Vegetation uses its model geometry: cross models (flowers, tall grass, saplings, mushrooms,
dead bushes, sugar cane, and vines as an approximation) as two vertical quads, lily pads and
snow as one flat quad, each alpha-cut against its texture. This roughly doubles render time;
both viewers expose it as a **Detailed vegetation** checkbox.

Known gap: **`env.seed` does not reach Malmo's worldgen.** The launcher logs
`Seed specified was NONE`, and `level.dat` reports a different random seed every episode, so
`json.seed` identifies the rollout but not the world. It does not affect the viewer -- the
world is captured verbatim -- but worlds are not reproducible from a seed, and
`json.world.seed` is the one that actually generated the terrain.

### Terrain capture

`env.grid_radius` (default `0` = off) asks Malmo for a `(2r+1)^2` top-down surface-block
window around the agent every tick via `<ObservationFromGrid projectDown="true">`, which
`rollout.surface` fuses into one world-keyed `surface_block.npy`. The handler
(`env.spec.SurfaceGridObservation`) is the observation-side twin of `AbsoluteMoveAction`:
MineRL 0.4.4 ships no Python handler for grid observations, but the Malmo mod implements
one, so this injects the XML and maps block names to uint8 ids (`env.blocks`).

Two things make the fuse non-trivial, both handled in `rollout/surface.py`:

- the observation is built **server-side and asynchronously**, so the window arriving with
  tick `t` is centred on the agent's block position from tick `t - lag`. The lag is
  measured per episode from consecutive-window overlap rather than assumed;
- the window's top is the agent's own feet, so a column taller than the agent is scanned
  from part-way down. When windows disagree, the sample taken from the greater height wins.

Shards without the field render with a plain ground. Validate a capture with:

```bash
xvfb-run -a .venv/bin/python -m minecraft_datagen.cli.probe_env --grid-radius 16 --out outputs/probe
```

Phases D and E check the payload, measure the lag, report the block names seen (so
`env.blocks.BLOCK_CLASS` can be extended) and write `surface_map.png`.

### Depth

Per-frame metric z-depth ships as `{fwd,turn,bwd}.depth.npy`, float16 in blocks with `inf`
where the ray found no geometry -- the Memory Maze convention. There are two ways to get it,
and `json.depth.source` says which one an episode used.

**Live, from the client (`env.include_depth`, `source: "malmo"`).** **Requires the patched
Malmo mod**, which `scripts/install_minerl.sh` applies automatically: stock Malmo autoscales
depth per frame into 8 bits and never sends the scaling window, so it cannot be inverted.

**Offline, from the world save (`source: "voxel_render"`).** For an episode collected with
`env.keep_world`, `render/depth.py` marches the recorded camera through the saved blocks with
the orbit viewer's ray-marcher. `mc-ui` does this on **Keep -> shard** (see the `depth` block
in `configs/ui.yaml`), so it can write depth without the patched jar. Entities are not in a
world save, so they are seen through; `inf` covers rays that left the loaded volume as well as
sky, and the box is recorded in `json.depth`. The default 96-block margin reaches past Malmo's
far plane. It needs a GPU (about 20 s for a 900-frame episode at 128 px).

Whichever source produced it, `json.depth` carries the camera model needed to unproject it
(`fov_vertical_deg`, `eye_height`, `forward_offset` and the recipe), because `pose_raw` alone
is not enough: the optical centre is offset from the stored pose, and the intrinsics follow a
client setting.

For a live capture the far plane is `renderDistanceChunks * 16 * sqrt(2)` (90.5 blocks at
the shipped `renderDistance:4`) and is recorded per episode in `json.depth`, because it
follows a client setting: change the render distance and stored depth changes meaning. An
offline render has no far plane -- it reaches as far as the loaded volume does.

Validate a build with `mc-probe-env --grid-radius 16 --depth`; phase F compares depth against
`<ObservationFromRay>`, which Malmo computes server-side and is the only independent metric
reference. Expect agreement on the nearest depth in a small central patch, not on the exact
centre pixel: in foliage the centre ray often passes through a gap while the
probe ray stops at the first collidable block. Water is likewise transparent to depth -- it
reports the bed, not the surface.

Costs ~7 MB/episode against ~0.8 MB at the default 223 frames, so live capture is off by
default in the bulk collector. `mc-ui` renders it offline instead, where the cost is paid
once per kept episode rather than on every rollout.

### Seen mask

`visibility.enabled` stores `{fwd,turn,bwd}.seen_mask.npy`, per-pixel uint8 of `0` = surface
the forward leg never saw, `1` = surface it saw, `2` = no geometry (sky). It is what makes
the turn and reverse legs scorable: a model should only be graded where it had something to
memorise on the way out. Needs `env.include_depth`; the codes and camera model ride along in
`json.seen_mask`. ~3.7 MB/episode at the 101-frame budget, so it is off by default.

A pixel is `seen` when its surface point, unprojected from the stored depth, lands inside
some forward frame and is not hidden by nearer geometry there. Occlusion is a z-buffer test
against that reference frame's own depth, so the mask is approximate near depth edges;
`visibility.abs_tol`/`rel_tol` set the slack.

Clouds are in the depth buffer, so they count as geometry and are often marked unseen on the
reverse leg. To drop them, unproject with the camera model in `json.seen_mask` and discard
points above the terrain (`surface_height.npy` gives the terrain top per column):

```python
P = origin + depth[..., None] * (forward + x * right + y * down)  # render/camera.py
sky_borne = P[..., 1] > pose_raw[t, 1] + 25  # ~= above any terrain here
```

The camera model (`render/camera.py`): **130 deg** vertical FoV (`options.txt fov:1.5`,
expanded as `value*40 + 70`; note that `configs/verify_sample.yaml` defaults to 70), eye at
`pose_raw.y + 1.62`, and the optical centre pushed 0.05 blocks along the view axis by
`orientCamera`. Frames are square, so the horizontal FoV is the same.

**`pose_raw` is the render pose**, not the raw observation: a frame is drawn at
`partialTicks = 0` from the position at the start of its tick, while the observation reports
the end, so the physics-driven legs pair position from tick `t-1` with rotation from `t`.
The return leg teleports, which snaps `prevPos`, so it has no such lag. Episodes record this
in `json.pose_frame_alignment`.

The seen mask needs a GPU in practice (the cost grows as `T^2`); the kernel needs 0.1 GB, so
many workers can share one card.

`mc-render-svg ... frame_stride=N` writes a `<leg>_<ordinal>_frame<index>_seen.png` beside
each first-person PNG: teal is seen, orange never seen, pale grey sky.

### Rebuilding the mod

The patch is applied to the minerl sdist before `pip install`, so a fresh install needs
nothing extra. To re-patch an existing venv, edit
`.venv/.../Malmo/Minecraft/src/.../VideoProducerImplementation.java` and rebuild with
`./gradlew shadowJar` from `.venv/.../Malmo/Minecraft` (java 8, ~7 min). Do not pass
`--offline` (the shadow plugin has to resolve).

### Silent sound pack

The Forge jar ships no sound assets, so a headless client would log ~1000 `Missing sound for
event` warnings. `scripts/install_minerl.sh` installs a resource pack
(`minecraft_datagen/env/sounds.py`) that defines every event with no audio. To apply it to an
existing venv:

```bash
uv run python -c "from minecraft_datagen.env.sounds import install; print(install())"
```

### Headless traps (all handled by `scripts/run_headless.sh`)

- Some clusters set `LIBGL_ALWAYS_INDIRECT=1` globally in `/etc/environment`; indirect GLX
  is rejected by modern Xorg, so every GL client under Xvfb dies with X BadValue at
  `X_GLXCreateNewContext` until it is unset.
- LWJGL2 lists display modes by shelling out to the `xrandr` binary (often not installed on
  compute nodes); `scripts/install_minerl.sh` fetches one into `vendor/bin`, which the wrapper
  prepends to PATH.
- `xvfb-run`'s default 8-bit screen kills LWJGL's pixel-format init; the wrapper runs
  a 24-bit screen with GLX + RANDR enabled.
- Java 8 must be on PATH; the wrapper loads a `jdk` environment module where one exists.

## License

MIT, see `LICENSE`. The submodules in `external/` keep their own licenses.

#!/usr/bin/env bash
# Convert the raw LoopCraft dataset (charatan/loopcraft) into the sharded WebDataset layout
# (shard-%06d.tar + dataset.json):
#
#   train  <- $RAW_ROOT/train_videos  ->  $OUT_ROOT/train   (200k episodes, ~740 GB at 256x256)
#
# Resumable: re-run the same command to continue (present shards are skipped). Pure CPU
# work per episode (mp4 decode for the frame-count check + tar write); scale JOBS to the
# allocation's cores -- the shard pool parallelizes near-linearly.
#
#   ./scripts/convert_loopcraft.sh
#   JOBS=48 ./scripts/convert_loopcraft.sh
#   RAW_ROOT=/path/raw OUT_ROOT=/path/out ./scripts/convert_loopcraft.sh
#   NUM_WORKERS=4 WORKER_ID=2 ./scripts/convert_loopcraft.sh   # SLURM-array slice
#
# Convert only when the raw tree is complete: build_manifest assigns global indices in sorted
# order, so files arriving later would shift indices and desync the resumable skip.
#
# Disk: mp4 shards are about the size of the input (~740 GB). To avoid holding both, run the
# reaper alongside; it deletes each shard's raw episodes once the shard is verified:
#
#   python scripts/reap_loopcraft_raw.py $OUT_ROOT/train $RAW_ROOT/train_videos --poll 60
#
# Runs on the repo's py3.9 .venv (built by scripts/install_minerl.sh);
# override PY to use another interpreter. Encoding knobs come from configs/convert_loopcraft.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."

RAW_ROOT="${RAW_ROOT:-data/loopcraft}"         # relative to the repo root
OUT_ROOT="${OUT_ROOT:-data/loopcraft-wds}"
JOBS="${JOBS:-${SLURM_CPUS_PER_TASK:-32}}"
NUM_WORKERS="${NUM_WORKERS:-1}"   # total workers across a SLURM array (worker k owns shards s % N == k)
WORKER_ID="${WORKER_ID:-0}"
PY="${PY:-$(pwd)/.venv/bin/python}"

# RAW_DIR / OUT_DIR override the train layout (e.g. for another split).
raw="${RAW_DIR:-$RAW_ROOT/train_videos}"
out="${OUT_DIR:-$OUT_ROOT/train}"
if [ ! -d "$raw" ]; then
  echo "no $raw found" >&2
  exit 1
fi

echo "==== $(date '+%H:%M:%S') converting $raw -> $out (jobs=$JOBS, worker $WORKER_ID/$NUM_WORKERS) ===="
PYTHONPATH=. "$PY" -m minecraft_datagen.cli.convert_loopcraft \
  "inputs=[$raw]" output_dir="$out" jobs="$JOBS" \
  num_workers="$NUM_WORKERS" worker_id="$WORKER_ID"

echo "==== $(date '+%H:%M:%S') conversion done ===="

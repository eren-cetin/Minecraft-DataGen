#!/usr/bin/env bash
# Convert the raw TECO Minecraft dataset into the sharded WebDataset layout
# (shard-%06d.tar + dataset.json), one dataset per split:
#
#   train  <- $RAW_ROOT/train  ->  $OUT_ROOT/train   (~194k episodes, ~215 GB in mp4 mode)
#   eval   <- $RAW_ROOT/test   ->  $OUT_ROOT/eval    (~2.1k episodes, ~8 GB)
#
# Resumable: re-run the same command to continue (present shards are skipped). Pure CPU
# work per episode (mp4 decode + LANCZOS resize + subpixel height estimate + tar write);
# scale JOBS to the allocation's cores -- the shard pool parallelizes near-linearly.
#
#   ./scripts/convert_minecraft.sh [eval|train|both]        # default: both (eval first)
#   JOBS=48 ./scripts/convert_minecraft.sh train
#   RAW_ROOT=/path/raw OUT_ROOT=/path/out ./scripts/convert_minecraft.sh eval
#   NUM_WORKERS=4 WORKER_ID=2 ./scripts/convert_minecraft.sh train   # SLURM-array slice
#
# Convert a split only when its raw tree is complete: build_manifest assigns global indices
# in sorted order, so files arriving later would shift indices and desync the resumable skip.
#
# Runs on the repo's py3.9 .venv (built by scripts/install_minerl.sh);
# override PY to use another interpreter. Encoding knobs (image_hw, turn_deg,
# forward_step, height_*) come from configs/convert_teco.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."

SPLIT="${1:-both}"
RAW_ROOT="${RAW_ROOT:-data/minecraft}"         # relative to the repo root
OUT_ROOT="${OUT_ROOT:-data/minecraft-teco}"
JOBS="${JOBS:-${SLURM_CPUS_PER_TASK:-32}}"
NUM_WORKERS="${NUM_WORKERS:-1}"   # total workers across a SLURM array (worker k owns shards s % N == k)
WORKER_ID="${WORKER_ID:-0}"
PY="${PY:-$(pwd)/.venv/bin/python}"

convert_split() {  # $1 = raw subdir, $2 = output split name
  local raw="$RAW_ROOT/$1" out="$OUT_ROOT/$2"
  if [ ! -d "$raw" ]; then
    echo "no $raw found; skipping $2 split"
    return
  fi
  echo "==== $(date '+%H:%M:%S') converting $2 ($raw) -> $out (jobs=$JOBS, worker $WORKER_ID/$NUM_WORKERS) ===="
  PYTHONPATH=. "$PY" -m minecraft_datagen.cli.convert_teco \
    "inputs=[$raw]" output_dir="$out" jobs="$JOBS" \
    num_workers="$NUM_WORKERS" worker_id="$WORKER_ID"
}

case "$SPLIT" in
  eval)  convert_split test eval ;;
  train) convert_split train train ;;
  both)  convert_split test eval; convert_split train train ;;
  *) echo "usage: $0 [eval|train|both]" >&2; exit 1 ;;
esac

echo "==== $(date '+%H:%M:%S') conversion ($SPLIT) done ===="

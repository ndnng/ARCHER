#!/bin/bash
#SBATCH --job-name=cesped_eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#
# Score predicted poses with CESPED's own evaluator.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
PRED=${PRED:-$ARCHER_BENCH_ROOT/archer/$TGT/poses.star}
OUT=$ARCHER_BENCH_ROOT/cesped_official/$TGT
mkdirp "$OUT"

need "$PRED" "predicted poses (run benchmarks/archer/01_run.sh, or point PRED at any star file)"
activate "$ARCHER_ENV"
say "CESPED official metrics: $TGT"
run python scripts/cesped_official_eval.py \
  --target "$TGT" \
  --predictions "$PRED" \
  --mask_cache "${MASK_CACHE:-$ARCHER_BENCH_ROOT/masks}" \
  --relion_bin "$ARCHER_RELION_BIN" \
  --out "$OUT/metrics.json"
say "done: $OUT/metrics.json"

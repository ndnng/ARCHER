#!/bin/bash
#SBATCH --job-name=archer_bench
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#
# ARCHER on one CESPED target: reference from half 1, pose half 0.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
OUT=$ARCHER_BENCH_ROOT/archer/$TGT
CD=$ARCHER_CESPED_ROOT/$TGT
mkdirp "$OUT"

need "$CD/particles_0.star" "CESPED particles for $TGT"
activate "$ARCHER_ENV"

say "reference from half 1 of $TGT"
run python scripts/make_reference.py \
  --star "$CD/particles_1.star" --particles_dir "$CD" \
  --n "${N_REF:-20000}" --out "$OUT/ref_half1.mrc"

say "pose half 0 of $TGT"
run python scripts/infer.py \
  --star "$CD/particles_0.star" --particles_dir "$CD" \
  --ref_map "$OUT/ref_half1.mrc" \
  --n "${N:-8000}" --iters "${ITERS:-3}" --refine --shuffled_control \
  --reconstruct "$OUT/recon.mrc" --out "$OUT/poses.star"
say "done: $OUT/poses.star"

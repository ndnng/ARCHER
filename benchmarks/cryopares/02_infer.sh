#!/bin/bash
#SBATCH --job-name=cp_infer
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --gres=gpu:1
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#
# cryoPARES pose inference on one target, both halves.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
OUT=$ARCHER_BENCH_ROOT/cryopares/$TGT
mkdirp "$OUT"

need "$CRYOPARES_REPO/runs/prod_${TGT}/version_0" "cryoPARES checkpoint for $TGT"
activate "$CRYOPARES_ENV"

for H in 0 1; do
  say "cryoPARES infer: $TGT half $H"
  run cryopares_infer \
    --particles_star_fname "$ARCHER_CESPED_ROOT/$TGT/particles_${H}.star" \
    --particles_dir "$ARCHER_CESPED_ROOT/$TGT" \
    --checkpoint_dir "$CRYOPARES_REPO/runs/prod_${TGT}/version_0" \
    --results_dir "$OUT/infer_half${H}" \
    --data_halfset allParticles \
    --model_halfset matchingHalf \
    --config "cachedir=$CRYOPARES_REPO/data/cache"
done
say "cryoPARES inference done: $OUT"

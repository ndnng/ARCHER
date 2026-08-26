#!/bin/bash
#SBATCH --job-name=cp_xfer
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-15
#
# cryoPARES model trained on one target applied to another (4x4).
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

# 4x4 over the targets that have trained cryoPARES models; index = model*4 + data
XT=(10166 10280 10409 10648)
I=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${1:-${XT[$((I / 4))]}}
DATA=${2:-${XT[$((I % 4))]}}
OUT=$ARCHER_BENCH_ROOT/cryopares_transfer/${MODEL}_on_${DATA}
mkdirp "$OUT"

need "$CRYOPARES_REPO/runs/prod_${MODEL}/version_0" "cryoPARES model trained on $MODEL"
activate "$CRYOPARES_ENV"
say "cryoPARES model=$MODEL applied to particles=$DATA (network only, no refinement)"
run cryopares_infer \
  --particles_star_fname "$ARCHER_CESPED_ROOT/$DATA/particles_0.star" \
  --particles_dir "$ARCHER_CESPED_ROOT/$DATA" \
  --checkpoint_dir "$CRYOPARES_REPO/runs/prod_${MODEL}/version_0" \
  --results_dir "$OUT" \
  --data_halfset allParticles \
  --model_halfset matchingHalf \
  --n_first_particles "${N:-8000}" \
  --skip_localrefinement \
  --config "cachedir=$CRYOPARES_REPO/data/cache"
say "done: $OUT   (score with 05_score.py --sym from the DATA target)"

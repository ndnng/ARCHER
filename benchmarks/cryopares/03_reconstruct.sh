#!/bin/bash
#SBATCH --job-name=cp_recon
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#
# Reconstruct maps from cryoPARES poses, per half.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
OUT=$ARCHER_BENCH_ROOT/cryopares/$TGT
SYM=${SYM:-c1}

activate "$CRYOPARES_ENV"
for H in 0 1; do
  # `|| true`: under `set -e -o pipefail` a failed glob here would abort the script silently,
  # swallowing the "run 02_infer.sh first" message that `need` is about to print.
  S=$(ls "$OUT/infer_half${H}"/*.star 2>/dev/null | head -1) || true
  if [ "$DRY_RUN" = "1" ]; then S="$OUT/infer_half${H}/predictions.star"; fi
  # Name the directory we looked in when the glob found nothing, so the error is actionable.
  [ -n "$S" ] || S="$OUT/infer_half${H}/*.star"
  need "$S" "cryoPARES predictions for half $H (run 02_infer.sh first)"
  say "reconstruct half $H of $TGT (sym $SYM)"
  run mpirun -np 12 "$ARCHER_RELION_BIN/relion_reconstruct_mpi" \
    --i "$S" --o "$OUT/pred_${H}.mrc" --ctf --sym "$SYM" --pad 2.0
done
say "cryoPARES maps done: $OUT/pred_{0,1}.mrc"

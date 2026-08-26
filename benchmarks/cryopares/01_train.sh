#!/bin/bash
#SBATCH --job-name=cp_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --array=0-4
#
# Train cryoPARES on one target. Wall clock is the cost-table number.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
OUT=$CRYOPARES_REPO/runs/prod_${TGT}
STAR=$ARCHER_BENCH_ROOT/cryopares/$TGT/merged.star
SYM=$(python - "$TGT" <<'PY' 2>/dev/null || echo C1
import json, os, sys
p = os.path.join(os.environ.get("ARCHER_CESPED_ROOT", ""), sys.argv[1], "info_0.json")
print(json.load(open(p))["symmetry"] if os.path.exists(p) else "C1")
PY
)
mkdirp "$(dirname "$STAR")" "$OUT"

activate "$ARCHER_ENV"
say "merge CESPED halves for $TGT (symmetry $SYM)"
run python benchmarks/cryopares/00_prepare.py --target "$TGT" --out "$STAR"

activate "$CRYOPARES_ENV"
CONTINUE_ARG=""
[ -d "$OUT/version_0" ] && CONTINUE_ARG="--continue_checkpoint_dir $OUT/version_0"

say "cryopares_train $TGT  (start $(date))"
START=$SECONDS
run cryopares_train \
  --symmetry "$SYM" \
  --particles_star_fname "$STAR" \
  --particles_dir "$ARCHER_CESPED_ROOT/$TGT" \
  --train_save_dir "$OUT" \
  --n_epochs "${EPOCHS:-40}" \
  --sampling_rate_angs_for_nnet 1.5 \
  --image_size_px_for_nnet 128 \
  $CONTINUE_ARG \
  --config "cachedir=$CRYOPARES_REPO/data/cache"
say "cryoPARES training wall clock for $TGT: $((SECONDS - START)) s   <- the cost table's number"

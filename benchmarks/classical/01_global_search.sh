#!/bin/bash
#SBATCH --job-name=classical
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#
# Classical matched-filter global search on one target.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
OUT=$ARCHER_BENCH_ROOT/classical/$TGT
REF=${REF:-$ARCHER_BENCH_ROOT/archer/$TGT/ref_half1.mrc}
mkdirp "$OUT"

need "$ARCHER_CESPED_ROOT/$TGT/particles_0.star" "CESPED particles for $TGT"
need "$REF" "reference map (build one with scripts/make_reference.py)"
activate "$ARCHER_ENV"
say "classical global search: $TGT"
run python scripts/classical_global_search.py \
  --star "$ARCHER_CESPED_ROOT/$TGT/particles_0.star" \
  --particles_dir "$ARCHER_CESPED_ROOT/$TGT" \
  --ref_map "$REF" \
  --n "${N:-8000}" --D "${D:-64}" --hp_order "${HP:-3}" \
  --out "$OUT/classical.json"
say "done: $OUT/classical.json"

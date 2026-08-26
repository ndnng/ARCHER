#!/bin/bash
#SBATCH --job-name=cfar_ctrl
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#
# CryoFastAR on 10028 and 10076 at matched particle count.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

N=${N:-20000}      # the count 10076 was run at; the control matches it exactly
for TGT in 10028 10076; do
  STAGE=$ARCHER_BENCH_ROOT/cryofastar_ctrl/${TGT}_n${N}
  say "CryoFastAR $TGT at N=$N (matched set size)"
  activate "$ARCHER_ENV"
  run python benchmarks/cryofastar/01_stage.py --target "$TGT" --out "$STAGE" --n "$N"
  need "$CRYOFASTAR_REPO" "CryoFastAR checkout"
  run python "$CRYOFASTAR_REPO/inference.py" \
    --data_dir "$STAGE" --output_dir "$STAGE/out" --device cuda
  run python benchmarks/cryofastar/03_score.py \
    --stage "$STAGE" --pred "$STAGE/out" --out "$STAGE/score.json"
done
say "compare the two score.json files: matched N is the whole point"

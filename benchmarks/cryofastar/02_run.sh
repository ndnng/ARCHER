#!/bin/bash
#SBATCH --job-name=cfar
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#
# CryoFastAR on 10076 (heterogeneous) and 10028 (homogeneous).
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

# Targets here are NOT the five CESPED ones. The paper's ab-initio comparison is on
# EMPIAR-10076 (heterogeneous) with EMPIAR-10028 (homogeneous) as the control -- see
# 04_setsize_control.sh for why the pair is what makes either number mean anything.
CFAR_TARGETS=(10076 10028)
TGT=${1:-${CFAR_TARGETS[${SLURM_ARRAY_TASK_ID:-0}]}}
STAGE=$ARCHER_BENCH_ROOT/cryofastar/$TGT
OUT=$STAGE/out
mkdirp "$OUT"

activate "$ARCHER_ENV"
say "stage $TGT into CryoFastAR layout"
run python benchmarks/cryofastar/01_stage.py --target "$TGT" --out "$STAGE" --n "${N:-8000}"

need "$CRYOFASTAR_REPO" "CryoFastAR checkout"
say "CryoFastAR inference on $TGT"
run python "$CRYOFASTAR_REPO/inference.py" \
  --data_dir "$STAGE" --output_dir "$OUT" --device cuda

say "score against the deposited poses"
run python benchmarks/cryofastar/03_score.py --stage "$STAGE" --pred "$OUT" \
  --out "$OUT/score.json"

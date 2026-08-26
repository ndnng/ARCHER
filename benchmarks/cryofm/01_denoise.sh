#!/bin/bash
#SBATCH --job-name=cryofm
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#
# cryoFM map restoration from a pair of half-maps.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

IN=${1:?usage: 01_denoise.sh <dir with pred_0.mrc and pred_1.mrc> [outdir]}
OUT=${2:-$IN/cryofm}
need "$IN/pred_0.mrc" "half-map 0"
need "$IN/pred_1.mrc" "half-map 1"
need "$CRYOFM_MODEL_DIR" "cryoFM pretrained weights"
mkdirp "$OUT"

activate "$CRYOPARES_ENV"
say "cryoFM denoise: $IN"
run cfm denoise \
  -i1 "$IN/pred_0.mrc" -i2 "$IN/pred_1.mrc" \
  -o "$OUT" \
  --model-dir "$CRYOFM_MODEL_DIR" \
  --op denoise --norm-grad --use-lamb-w --bf16
say "cryoFM done: $OUT"

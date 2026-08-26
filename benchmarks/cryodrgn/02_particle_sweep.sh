#!/bin/bash
#SBATCH --job-name=drgn_sweep
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --array=0-7
#
# cryoDRGN over particle count: 4 targets x {8k, 100k}.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

XT=(10166 10280 10409 10648)
NS=(8000 100000)
I=${SLURM_ARRAY_TASK_ID:-0}
TGT=${1:-${XT[$((I % 4))]}}
N=${2:-${NS[$((I / 4))]}}

say "cryoDRGN sweep cell: target=$TGT  N=$N"
export N
bash benchmarks/cryodrgn/01_abinitio.sh "$TGT"

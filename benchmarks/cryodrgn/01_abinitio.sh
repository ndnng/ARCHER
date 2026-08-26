#!/bin/bash
#SBATCH --job-name=drgn_ab
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#
# cryoDRGN ab-initio homogeneous reconstruction, one (target, N) cell.
# Paths and helpers: benchmarks/common/env.sh.  DRY_RUN=1 prints instead of running.
set -eo pipefail
cd "$(dirname "$0")/../.." || exit 1
source benchmarks/common/env.sh

# PARTICLE COUNT IS THE VARIABLE, not an incidental setting. cryoDRGN's ab-initio schedule
# sits at chance on the 8,000 particles the other arms are scored on, and becomes competitive
# at ~100,000. Reporting only one of those would misrepresent the method in either direction,
# so the sweep is the deliverable -- see 02_particle_sweep.sh.
TGT=${1:-${ARCHER_TARGETS[${SLURM_ARRAY_TASK_ID:-2}]}}
N=${N:-8000}
STAGE=$ARCHER_BENCH_ROOT/cryofastar/${TGT}_n${N}
OUT=$ARCHER_BENCH_ROOT/cryodrgn/${TGT}_n${N}
mkdirp "$OUT"

activate "$ARCHER_ENV"
# defocus.npy, not the directory: a stage dir written before per-particle defocus was
# persisted would otherwise be reused and convert.py would abort.
[ -f "$STAGE/defocus.npy" ] || run python benchmarks/cryofastar/01_stage.py --target "$TGT" --out "$STAGE" --n "$N"
need "$STAGE/particle_stack.npy" "staged particles (run cryofastar/01_stage.py)"

say "convert staged arrays to cryoDRGN inputs"
run python benchmarks/cryodrgn/convert.py --stage "$STAGE" --out "$OUT"

say "cryoDRGN abinit_homo on $TGT at N=$N"
run cryodrgn abinit_homo "$OUT/particles.mrcs" \
  --ctf "$OUT/ctf.pkl" -o "$OUT/abinit" --num-epochs "${EPOCHS:-30}"
say "cryoDRGN done: $OUT/abinit"

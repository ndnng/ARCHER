# Shared configuration for every baseline script in this directory.
#
# Each script sources this instead of hardcoding a path, so adapting the whole benchmark suite
# to another machine is one file. Everything is an environment variable with the value we used
# as the default -- the defaults are a RECORD of our runs, not something that will work on your
# cluster. Override what you need before calling, or edit here.
#
#   ARCHER_BENCH_ROOT     where benchmark outputs are written
#   ARCHER_CESPED_ROOT    CESPED targets, one directory per EMPIAR id
#   ARCHER_RELION_BIN     directory holding relion_reconstruct / relion_reconstruct_mpi
#   ARCHER_CONDA_SH       conda's profile.d/conda.sh
#   ARCHER_ENV            conda env with torch + this repo's requirements
#   CRYOPARES_ENV         conda env with cryoPARES installed
#   CRYOPARES_REPO        cryoPARES checkpoints/cache produced by its own training
#   CRYOFM_ENV            conda env with cryoFM installed (provides the `cfm` CLI)
#   CRYOFM_MODEL_DIR      cryoFM pretrained weights
#   CRYOFASTAR_REPO       CryoFastAR checkout
#
# DRY_RUN=1 makes every script print the commands it would run and exit 0. That is how
# `benchmarks/smoke.sh` checks all of them without the external tools installed.

: "${ARCHER_BENCH_ROOT:=$PWD/benchmark_runs}"
: "${ARCHER_CESPED_ROOT:=$PWD/data/cesped}"
: "${ARCHER_RELION_BIN:=/usr/local/relion/bin}"
: "${ARCHER_CONDA_SH:=$HOME/miniconda3/etc/profile.d/conda.sh}"
: "${ARCHER_ENV:=archer}"
: "${CRYOPARES_ENV:=cryopares}"
: "${CRYOPARES_REPO:=$ARCHER_BENCH_ROOT/cryopares_repro}"
: "${CRYOFM_ENV:=cryofm}"
: "${CRYOFM_MODEL_DIR:=$ARCHER_BENCH_ROOT/cryofm/cryofm2-pretrain}"
: "${CRYOFASTAR_REPO:=$ARCHER_BENCH_ROOT/CryoFastAR}"

# The five CESPED targets every figure in the paper is built on.
ARCHER_TARGETS=(10166 10280 10409 10648 11120)

: "${DRY_RUN:=0}"

# say <words...> -- echo a step banner
say() { echo "=== $*"; }

# run <cmd...> -- execute, or print it under DRY_RUN
run() {
  if [ "$DRY_RUN" = "1" ]; then printf '  [dry-run]'; printf ' %q' "$@"; printf '\n'; return 0; fi
  "$@"
}

# activate <env> -- conda activate, tolerating `set -u` (conda's own scripts read unbound vars)
activate() {
  if [ "$DRY_RUN" = "1" ]; then echo "  [dry-run] conda activate $1"; return 0; fi
  if [ ! -f "$ARCHER_CONDA_SH" ]; then
    echo "FATAL: conda not found at ARCHER_CONDA_SH=$ARCHER_CONDA_SH" >&2
    echo "  Set it to your conda profile script, e.g." >&2
    echo "    export ARCHER_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh" >&2
    echo "  See benchmarks/common/env.sh for every path this suite needs." >&2
    exit 1
  fi
  set +u
  # shellcheck disable=SC1090
  source "$ARCHER_CONDA_SH"
  conda activate "$1" || { echo "FATAL: no conda env named '$1'" >&2; exit 1; }
  set -u
}

# mkdirp <dir...> -- create output directories, but not during a dry run. A dry run that
# litters the repo with empty directory trees is not a dry run.
mkdirp() {
  if [ "$DRY_RUN" = "1" ]; then echo "  [dry-run] mkdir -p $*"; return 0; fi
  mkdir -p "$@"
}

# need <path> <what> -- fail early and legibly on a missing input
need() {
  if [ "$DRY_RUN" = "1" ]; then echo "  [dry-run] would require $2: $1"; return 0; fi
  [ -e "$1" ] || { echo "FATAL: $2 not found at $1" >&2; exit 1; }
}

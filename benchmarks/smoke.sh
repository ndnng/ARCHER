#!/bin/bash
# Check every benchmark script runs, without needing the external tools or the datasets.
#
#     bash benchmarks/smoke.sh
#
# Three levels, because a script can be broken in three different ways:
#   1. shell syntax          bash -n
#   2. python syntax/imports python -m py_compile, then --help
#   3. control flow          DRY_RUN=1, which walks the whole script and prints every command
#                            it would run instead of running it. This is the level that catches
#                            an unset variable, a bad path expansion, or a step whose arguments
#                            were reordered -- the failures that only appear at runtime.
#
# It does NOT check that cryoPARES/cryoFM/CryoFastAR/cryoDRGN themselves work. Those are other
# people's tools with their own environments; what this verifies is that OUR side of each
# comparison is intact.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PASS=0; FAIL=0
ok(){ echo "  [PASS] $1"; PASS=$((PASS+1)); }
no(){ echo "  [FAIL] $1"; shift; sed 's/^/         /' <<<"$*" | head -6; FAIL=$((FAIL+1)); }

echo "=== 1. shell syntax"
for f in $(find benchmarks -name "*.sh" | sort); do
  out=$(bash -n "$f" 2>&1) && ok "$f" || no "$f" "$out"
done

echo
echo "=== 2. python syntax + --help"
for f in $(find benchmarks -name "*.py" | sort); do
  out=$(python -m py_compile "$f" 2>&1) || { no "$f (compile)" "$out"; continue; }
  out=$(python "$f" --help 2>&1) && ok "$f --help" || no "$f --help" "$out"
done

echo
echo "=== 3. DRY_RUN walk-through (every step, no external tools needed)"
export DRY_RUN=1
for f in $(find benchmarks -name "*.sh" ! -name "smoke.sh" | sort); do
  out=$(bash "$f" 10409 2>&1) && ok "DRY_RUN $f" || no "DRY_RUN $f" "$out"
done

echo
echo "=== 4. helpers under DRY_RUN=0 (level 3 only ever walks the dry-run branch)"
tmp=$(mktemp -d)
out=$(DRY_RUN=0 bash -c 'source benchmarks/common/env.sh; mkdirp "$1/a/b"' _ "$tmp" 2>&1) \
  && [ -d "$tmp/a/b" ] && ok "mkdirp creates directories" || no "mkdirp creates directories" "$out"
out=$(DRY_RUN=0 bash -c 'source benchmarks/common/env.sh; run true && run echo ran' 2>&1) \
  && [ "$out" = "ran" ] && ok "run executes its command" || no "run executes its command" "$out"
out=$(DRY_RUN=0 bash -c 'source benchmarks/common/env.sh; need "$1/nope" thing' _ "$tmp" 2>&1) \
  && no "need fails on a missing path" "$out" || ok "need fails on a missing path"
rm -rf "$tmp"

echo
echo "=== $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] && echo "SMOKE_OK" || echo "SMOKE_FAILED"
exit $((FAIL > 0))

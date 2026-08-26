#!/usr/bin/env python
"""Fetch the datasets ARCHER trains and evaluates on.

    python scripts/download_data.py [list | cesped --targets 10409 | corpus]

`cesped` is the benchmark (evaluation only); `corpus` is the D=64 EMDB training set, rebuilt
locally from source entries rather than shipped.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import CESPED_ROOT, FFT_CACHE, ROOT  # noqa: E402

TARGETS_JSON = osp.join(ROOT, "assets", "cesped_targets.json")


def cmd_list(_a):
    meta = json.load(open(TARGETS_JSON))["targets"]
    print(f"CESPED targets (destination {CESPED_ROOT}):\n")
    print(f"  {'target':<8}{'symmetry':<10}{'particles':>11}{'box':>6}{'A/px':>8}"
          f"{'chance':>9}")
    for t, m in meta.items():
        print(f"  {t:<8}{m['symmetry']:<10}{m['n_particles']:>11,}{m['box']:>6}"
              f"{m['apix']:>8.4f}{m['chance_deg']:>8.0f}d")
    print(f"\nTraining corpus destination: {FFT_CACHE}")
    print("\nOverride either with $ARCHER_CESPED_ROOT / $ARCHER_FFT_CACHE.")


def cmd_cesped(a):
    """Download CESPED targets via the `cesped` package."""
    try:
        from cesped.particlesDataset import ParticlesDataset
    except ImportError:
        raise SystemExit(
            "FATAL: the `cesped` package is not installed.\n"
            "  pip install cesped\n"
            "  (see https://github.com/rsanchezgarc/cesped)")

    meta = json.load(open(TARGETS_JSON))["targets"]
    unknown = [t for t in a.targets if t not in meta]
    if unknown:
        raise SystemExit(f"FATAL: unknown target(s) {unknown}; known: {sorted(meta)}")

    os.makedirs(a.out, exist_ok=True)
    for t in a.targets:
        m = meta[t]
        print(f"\n=== {t} ({m['empiar']}, {m['symmetry']}, {m['n_particles']:,} particles) ===",
              flush=True)
        for half in (0, 1):
            print(f"  half {half} ...", flush=True)
            ParticlesDataset(targetName=t, halfset=half, benchmarkDir=a.out)
        print(f"  -> {osp.join(a.out, t)}", flush=True)

    print("\nDone. Verify with:  python scripts/download_data.py verify")


def cmd_corpus(a):
    """Build the D=64 FFT volume cache from the EMDB ids in a metatable CSV."""
    import subprocess
    script = osp.join(ROOT, "scripts", "prepare_corpus.py")
    csv = a.data_list or osp.join(ROOT, "data", "archer_train.csv")
    cmd = [sys.executable, script, "--data-list-path", csv, "--save-dir", a.out]
    print("  " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def cmd_verify(a):
    """Report what is present, without downloading anything."""
    meta = json.load(open(TARGETS_JSON))["targets"]
    print(f"CESPED root: {CESPED_ROOT}")
    any_found = False
    for t, m in meta.items():
        d = osp.join(CESPED_ROOT, t)
        files = [f"particles_{h}.{ext}" for h in (0, 1) for ext in ("star", "mrcs")]
        have = [f for f in files if osp.exists(osp.join(d, f))]
        if have:
            any_found = True
            mark = "complete" if len(have) == len(files) else f"partial ({len(have)}/{len(files)})"
            print(f"  {t}: {mark}")
        else:
            print(f"  {t}: missing")
    if not any_found:
        print("  (nothing downloaded yet -- run `download_data.py cesped --targets 10409`)")

    print(f"\nTraining corpus: {FFT_CACHE}")
    try:
        from archer.episodes import list_structures
        n = len(list_structures())
        print(f"  {n} cached structures" if n else "  empty -- see `download_data.py corpus`")
    except Exception as e:
        print(f"  unreadable: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="show the targets and where they would go")
    sub.add_parser("verify", help="report which datasets are already present")

    c = sub.add_parser("cesped", help="download CESPED benchmark targets")
    c.add_argument("--targets", nargs="+", default=["10409"],
                   help="target ids; default is 10409, the smallest and most-quoted")
    c.add_argument("--out", default=CESPED_ROOT)

    p = sub.add_parser("corpus", help="build the D=64 training corpus from EMDB")
    p.add_argument("--out", default=FFT_CACHE)
    p.add_argument("--data-list", default=None,
                   help="metatable CSV with an id column (default: data/archer_train.csv)")

    a = ap.parse_args()
    return {"list": cmd_list, "verify": cmd_verify,
            "cesped": cmd_cesped, "corpus": cmd_corpus}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

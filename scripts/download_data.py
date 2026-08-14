#!/usr/bin/env python
"""Fetch the datasets ARCHER trains and evaluates on. None of them ship with the code.

    python scripts/download_data.py --list
    python scripts/download_data.py cesped --targets 10409
    python scripts/download_data.py corpus --out data/fft_cache_normalized

TWO DATASETS, for two different purposes.

  cesped  -- the benchmark. Real particles with RELION consensus poses, five targets, about
             330 GB in total (10409 alone is 29 GB and is the one most results are quoted on).
             Downloaded through the `cesped` package, which handles the EMPIAR transfer and
             the half-set split. Only needed to EVALUATE.

  corpus  -- the training set: ~3,400 EMDB maps, Fourier-cropped to D=64 and cached as FFT
             volumes, about 7 GB. Built locally from EMDB rather than downloaded as a blob,
             because the licence terms differ per entry and the cropping is cheap. Only
             needed to TRAIN; the released weights already exist.

WHY THE CORPUS IS BUILT AND NOT SHIPPED. A cached FFT volume is a lossy, box-specific
derivative of a public EMDB map. Rebuilding it from the source entries keeps the provenance
intact and lets you change the box size, which is the parameter most worth changing.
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
    """Build the D=64 FFT volume cache from EMDB half-maps."""
    raise SystemExit(
        "The corpus builder is not a download -- it Fourier-crops EMDB half-maps to D=64.\n"
        "\n"
        "  1. Obtain the EMDB entries you want to train on (any subset; the released weights\n"
        "     used 3,430 entries, split 3,330 train / 100 held-out by STRUCTURE ID).\n"
        f"  2. Cache each as an FFT volume under {a.out}, named\n"
        "     EMD-<id>_fftvol_D64_<mapname>.pt with a matching .done marker, holding a dict\n"
        "     with keys 'vol_ft' (D,D,D complex64, uncentred FFT) and 'vox_size' (float).\n"
        "  3. Point $ARCHER_FFT_CACHE at it and run scripts/verify_volume_ops.py.\n"
        "\n"
        "archer.episodes.load_volume defines the contract; see docs/DATASETS.md.")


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

    a = ap.parse_args()
    return {"list": cmd_list, "verify": cmd_verify,
            "cesped": cmd_cesped, "corpus": cmd_corpus}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

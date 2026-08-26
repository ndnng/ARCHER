#!/usr/bin/env python
"""Merge a CESPED target's two half-set star files into one RELION 3.1 star file."""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))

from archer.paths import CESPED_ROOT, require  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd
    import starfile as sf

    pdir = osp.join(a.cesped_root, a.target)
    parts, optics = [], None
    for h in (0, 1):
        star = require(osp.join(pdir, f"particles_{h}.star"), f"CESPED half {h} of {a.target}")
        d = sf.read(star)
        p, o = (d["particles"], d["optics"]) if isinstance(d, dict) else (d, None)
        parts.append(p)
        optics = optics if optics is not None else o
    merged = pd.concat(parts, ignore_index=True)

    if "rlnRandomSubset" not in merged:
        raise SystemExit(
            "FATAL: no rlnRandomSubset column -- cryoPARES derives its gold-standard halves "
            "from it, and without it the halves it trains on are arbitrary.")
    counts = merged["rlnRandomSubset"].value_counts().to_dict()

    os.makedirs(osp.dirname(osp.abspath(a.out)) or ".", exist_ok=True)
    sf.write({"optics": optics, "particles": merged} if optics is not None else merged,
             a.out, overwrite=True)
    print(f"wrote {a.out}: {len(merged)} particles from {len(parts)} CESPED halves")
    print(f"  rlnRandomSubset split (the gold-standard halves cryoPARES will use): {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

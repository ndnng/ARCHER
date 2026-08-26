#!/usr/bin/env python
"""Convert staged benchmark arrays into cryoDRGN inputs (.mrcs + CTF pickle)."""
from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--apix", type=float, default=None, help="default: read from meta.txt")
    ap.add_argument("--kv", type=float, default=300.0)
    ap.add_argument("--cs", type=float, default=2.7)
    ap.add_argument("--w", type=float, default=0.1, help="amplitude contrast")
    a = ap.parse_args()

    import mrcfile
    os.makedirs(a.out, exist_ok=True)
    s = np.load(osp.join(a.stage, "particle_stack.npy")).astype(np.float32)
    with mrcfile.new(osp.join(a.out, "particles.mrcs"), overwrite=True) as m:
        m.set_data(s)

    apix = a.apix
    meta = osp.join(a.stage, "meta.txt")
    if apix is None and osp.exists(meta):
        for ln in open(meta):
            if ln.startswith("apix"):
                apix = float(ln.split()[1])
    if apix is None:
        raise SystemExit("FATAL: no --apix given and none recorded in meta.txt")

    n, D = s.shape[0], s.shape[-1]
    # cryoDRGN's CTF array is POSITIONAL: D, apix, dfu, dfv, dfang, kv, cs, w, phase-shift.
    ctf = np.zeros((n, 9), dtype=np.float32)
    ctf[:, 0], ctf[:, 1] = D, apix
    ctf[:, 5], ctf[:, 6], ctf[:, 7] = a.kv, a.cs, a.w
    with open(osp.join(a.out, "ctf.pkl"), "wb") as f:
        pickle.dump(ctf, f)
    print(f"wrote {a.out}/particles.mrcs  ({n} x {D}^2 at {apix:.3f} A/px)")
    print(f"wrote {a.out}/ctf.pkl         ({ctf.shape} positional columns)")
    print("  NOTE: defocus columns are left at 0 here -- fill them from your star file if the "
          "run is meant to be CTF-corrected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

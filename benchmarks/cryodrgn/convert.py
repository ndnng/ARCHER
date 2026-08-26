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
    ap.add_argument("--kv", type=float, default=None, help="default: read from meta.txt")
    ap.add_argument("--cs", type=float, default=None, help="default: read from meta.txt")
    ap.add_argument("--w", type=float, default=None,
                    help="amplitude contrast; default: read from meta.txt")
    a = ap.parse_args()

    import mrcfile
    os.makedirs(a.out, exist_ok=True)
    s = np.load(osp.join(a.stage, "particle_stack.npy")).astype(np.float32)
    with mrcfile.new(osp.join(a.out, "particles.mrcs"), overwrite=True) as m:
        m.set_data(s)

    meta_vals = {}
    meta = osp.join(a.stage, "meta.txt")
    if osp.exists(meta):
        for ln in open(meta):
            parts = ln.split()
            if len(parts) == 2:
                try:
                    meta_vals[parts[0]] = float(parts[1])
                except ValueError:
                    pass

    def pick(cli, key, what):
        if cli is not None:
            return cli
        if key in meta_vals:
            return meta_vals[key]
        raise SystemExit(f"FATAL: no --{key} given and no '{key}' in {meta}. {what}")

    apix = pick(a.apix, "apix", "Re-run 01_stage.py, or pass it.")
    # Optics come from the staged star file. Defaulting them silently builds the wrong CTF on
    # any target that is not 300 kV / Cs 2.7 -- and two of the five benchmark targets are not.
    kv = pick(a.kv, "kv", "Re-run 01_stage.py to record the optics.")
    cs = pick(a.cs, "cs", "Re-run 01_stage.py to record the optics.")
    w = pick(a.w, "w", "Re-run 01_stage.py to record the optics.")

    n, D = s.shape[0], s.shape[-1]
    # cryoDRGN's CTF array is POSITIONAL: D, apix, dfu, dfv, dfang, kv, cs, w, phase-shift.
    ctf = np.zeros((n, 9), dtype=np.float32)
    ctf[:, 0], ctf[:, 1] = D, apix
    ctf[:, 5], ctf[:, 6], ctf[:, 7] = kv, cs, w

    # Defocus is not optional. At dfu=dfv=0 cryoDRGN's CTF has no Thon rings and no phase
    # reversals, so `abinit_homo --ctf` silently runs with the correction disabled and the
    # baseline is handicapped. 01_stage.py writes these in particle_stack.npy row order.
    dfp = osp.join(a.stage, "defocus.npy")
    if not osp.exists(dfp):
        raise SystemExit(f"FATAL: no {dfp}; re-run benchmarks/cryofastar/01_stage.py to write "
                         f"per-particle defocus. A cryoDRGN run with defocus=0 is not "
                         f"CTF-corrected and is not a fair baseline.")
    df = np.load(dfp).astype(np.float32)
    if df.shape != (n, 3):
        raise SystemExit(f"FATAL: {dfp} has shape {df.shape}, expected ({n}, 3) to match "
                         f"particle_stack.npy")
    ctf[:, 2:5] = df

    with open(osp.join(a.out, "ctf.pkl"), "wb") as f:
        pickle.dump(ctf, f)
    print(f"wrote {a.out}/particles.mrcs  ({n} x {D}^2 at {apix:.3f} A/px)")
    print(f"wrote {a.out}/ctf.pkl         ({ctf.shape} positional columns)")
    print(f"  defocus U/V mean {df[:, :2].mean():.0f} A "
          f"(range {df[:, :2].min():.0f}-{df[:, :2].max():.0f}), "
          f"kV {kv:g}, Cs {cs:g}, w {w:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

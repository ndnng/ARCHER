#!/usr/bin/env python
"""Build a reference map by backprojecting particles at the poses they already carry.

    python scripts/make_reference.py --star p.star --particles_dir <dir> --out ref.mrc

Build from one half and pose the other, or any resolution you quote is circular.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer import conventions as CV  # noqa: E402
from archer.paths import require  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--star", required=True, help="particles WITH rlnAngleRot/Tilt/Psi")
    ap.add_argument("--particles_dir", required=True)
    ap.add_argument("--out", required=True, help="output .mrc")
    ap.add_argument("--D", type=int, default=64, help="box after Fourier cropping")
    ap.add_argument("--n", type=int, default=20000,
                    help="particles to use -- a reproducible random subset, not the first n")
    ap.add_argument("--half", default=None, help="restrict to this rlnRandomSubset")
    ap.add_argument("--recon_snr", type=float, default=1.0, help="Wiener constant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    require(a.star, "particle star file")

    p = CV.load_real_particles(a.star, a.particles_dir, a.D, n=a.n, half=a.half,
                               seed=a.seed, device=dev)
    if p["R"] is None:
        raise SystemExit(
            f"FATAL: {a.star} has no rlnAngleRot/Tilt/Psi columns.\n"
            "  This script backprojects particles at poses they already have. To pose\n"
            "  particles that have none, you need a reference map from somewhere else --\n"
            "  a published EMDB entry, or a map from a previous run.")

    print(f"{p['n']} particles at {p['apix']:.2f} A/px -> {a.D}^3", flush=True)
    vol = centered_backproject(p["img_ft"], p["R"], p["ctf"], a.D, a.recon_snr, dev)
    vol = (vol.real if torch.is_complex(vol) else vol).cpu().numpy().astype(np.float32)

    import mrcfile
    os.makedirs(osp.dirname(osp.abspath(a.out)) or ".", exist_ok=True)
    with mrcfile.new(a.out, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = p["apix"]
    print(f"wrote {a.out}  ({a.D}^3 at {p['apix']:.2f} A/px, "
          f"Nyquist {2 * p['apix']:.2f} A)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

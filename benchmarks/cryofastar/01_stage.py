#!/usr/bin/env python
"""Stage CESPED particles into CryoFastAR's array layout.

Uses the shared seeded draw and verifies written poses against conventions.pose_from_star.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))

from archer import conventions as CV  # noqa: E402
from archer.paths import CESPED_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--half", default="0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pdir = osp.join(a.cesped_root, a.target)
    star = osp.join(pdir, f"particles_{a.half}.star")
    p = CV.load_real_particles(star, pdir, a.D, n=a.n, seed=a.seed, device="cpu")
    if p["R"] is None:
        raise SystemExit(f"FATAL: {star} carries no poses; nothing to verify a baseline against")

    imgs = torch.fft.ifft2(p["img_ft"]).real.numpy().astype(np.float32)
    R = p["R"].numpy().astype(np.float32)

    # The check that makes this a benchmark rather than a guess.
    R_star = CV.pose_from_star(p["star_rows"]).numpy()
    err = float(np.abs(R - R_star).max())
    if err > 1e-4:
        raise SystemExit(f"FATAL: staged poses disagree with pose_from_star by {err:.3e}")

    os.makedirs(a.out, exist_ok=True)
    np.save(osp.join(a.out, "particle_stack.npy"), imgs)
    np.save(osp.join(a.out, "rotmats.npy"), R)
    np.save(osp.join(a.out, "ctf.npy"), p["ctf"].numpy().astype(np.float32))
    # Per-particle defocus scalars, in the SAME row order as particle_stack.npy. ctf.npy above
    # is a rendered 2D map; tools that build their own CTF (cryoDRGN) need the parameters.
    np.save(osp.join(a.out, "defocus.npy"),
            p["star_rows"][["rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle"]]
            .to_numpy(np.float32))
    # Optics from the star file, not assumed: 10648 is 200 kV and 11120 has Cs 0.01 mm, so a
    # tool that defaults to 300 kV / 2.7 mm builds the wrong CTF on those targets.
    import starfile as _sf
    _d = _sf.read(star)
    _opt = _d["optics"] if isinstance(_d, dict) else None
    kv = float(_opt["rlnVoltage"].iloc[0]) if _opt is not None else 300.0
    cs = float(_opt["rlnSphericalAberration"].iloc[0]) if _opt is not None else 2.7
    w = float(_opt["rlnAmplitudeContrast"].iloc[0]) if _opt is not None else 0.1

    with open(osp.join(a.out, "meta.txt"), "w") as f:
        f.write(f"target {a.target}\nhalf {a.half}\nn {p['n']}\nD {a.D}\n"
                f"apix {p['apix']:.6f}\nseed {a.seed}\npose_check_max_abs_err {err:.3e}\n"
                f"kv {kv:.4f}\ncs {cs:.4f}\nw {w:.4f}\n")
    print(f"staged {p['n']} particles of {a.target} at {p['apix']:.3f} A/px -> {a.out}")
    print(f"  pose verification against pose_from_star: max abs err {err:.3e}  OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

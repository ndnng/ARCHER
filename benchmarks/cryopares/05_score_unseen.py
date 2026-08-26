#!/usr/bin/env python
"""Score every arm on only the particles cryoPARES did not train on."""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "scripts"))

from archer import conventions as CV  # noqa: E402
from archer.paths import CESPED_ROOT  # noqa: E402
from eval_arms_cesped import geo_sym, sym_ops  # noqa: E402


def train_names(ckpt_dir: str) -> set:
    """Every rlnImageName cryoPARES saw during training, read from its own split files."""
    import starfile as sf
    seen = set()
    found = False
    for h in (0, 1):
        for sp in ("train",):
            p = osp.join(ckpt_dir, f"half{h}", "data_splits", sp, "0-particles.star")
            if not osp.exists(p):
                continue
            found = True
            d = sf.read(p)
            rows = d["particles"] if isinstance(d, dict) else d
            seen.update(rows["rlnImageName"].tolist())
    if not found:
        raise SystemExit(
            f"FATAL: no data_splits under {ckpt_dir}.\n"
            "  Without cryoPARES's own split there is no way to know which particles it "
            "trained on, and the restriction cannot be applied honestly.")
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--checkpoint_dir", required=True,
                    help="cryoPARES <...>/prod_<target>/version_0")
    ap.add_argument("--preds", nargs="+", required=True,
                    help="arm=path/to/poses.star, one per arm (all scored on the same subset)")
    ap.add_argument("--n", type=int, default=8000, help="the shared seeded draw size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import starfile as sf

    pdir = osp.join(a.cesped_root, a.target)
    sym = "C1"
    info = osp.join(pdir, "info_0.json")
    if osp.exists(info):
        sym = json.load(open(info)).get("symmetry", "C1")
    G = sym_ops(sym, torch.device("cpu"))

    # the shared seeded draw -- identical to what every arm was run on
    p = CV.load_real_particles(osp.join(pdir, "particles_0.star"), pdir, a.D,
                               n=a.n, seed=a.seed, device="cpu")
    names = np.array(p["star_rows"]["rlnImageName"].tolist())
    gt = p["R"]
    if gt is None:
        raise SystemExit("FATAL: the CESPED star file carries no poses to score against")

    seen = train_names(a.checkpoint_dir)
    keep = np.array([n not in seen for n in names])
    print(f"[{a.target}] symmetry {sym} -> {G.shape[0]} op(s); "
          f"{keep.sum()}/{len(names)} particles unseen by cryoPARES "
          f"({100 * (1 - keep.mean()):.1f}% of the draw was in its training set)")
    if keep.sum() < 100:
        raise SystemExit("FATAL: too few unseen particles to score")

    out = {"target": a.target, "symmetry": sym, "n_total": int(len(names)),
           "n_unseen": int(keep.sum()), "arms": {}}
    for spec in a.preds:
        if "=" not in spec:
            raise SystemExit(f"FATAL: --preds takes arm=path, got {spec!r}")
        arm, path = spec.split("=", 1)
        d = sf.read(path)
        rows = d["particles"] if isinstance(d, dict) else d
        if len(rows) != len(names):
            raise SystemExit(f"FATAL: {arm} has {len(rows)} rows, the shared draw has {len(names)}")
        Rp = CV.pose_from_star(rows)
        e = geo_sym(Rp[keep], gt[keep], G)
        out["arms"][arm] = {
            "median_deg": float(e.median()), "mean_deg": float(e.mean()),
            **{f"frac_within_{t}deg": float((e < t).float().mean()) for t in (5, 10, 15, 30)}}
        print(f"  {arm:<22} median {out['arms'][arm]['median_deg']:7.3f} deg   "
              f"<15deg {out['arms'][arm]['frac_within_15deg']:.4f}")

    json.dump(out, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

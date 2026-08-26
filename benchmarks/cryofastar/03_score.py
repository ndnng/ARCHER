#!/usr/bin/env python
"""Score predicted rotations against deposited poses, symmetry-aware, with a chance anchor."""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))


# The symmetry-aware error lives with the CESPED evaluation script, and this scorer MUST use it:
# on a C2 or D2 target an unsymmetrised geodesic charges a correct answer as a ~180 deg error,
# which reads as a total method failure and is purely a metric artifact.
sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "scripts"))
from eval_arms_cesped import geo_sym, sym_ops  # noqa: E402


def load_rot(d: str, *names) -> np.ndarray:
    for n in names:
        p = osp.join(d, n)
        if osp.exists(p):
            return np.load(p)
    raise SystemExit(f"FATAL: none of {names} found in {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="staging dir holding rotmats.npy (truth)")
    ap.add_argument("--pred", required=True, help="dir holding the method's predicted rotations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sym", default="C1")
    a = ap.parse_args()

    gt = torch.from_numpy(load_rot(a.stage, "rotmats.npy")).float()
    pr = torch.from_numpy(load_rot(a.pred, "pred_rotmats.npy", "rotmats.npy")).float()
    if len(pr) != len(gt):
        raise SystemExit(f"FATAL: {len(pr)} predictions vs {len(gt)} ground-truth poses")

    G = sym_ops(a.sym, torch.device("cpu"))
    d = geo_sym(pr, gt, G)
    perm = torch.randperm(len(gt), generator=torch.Generator().manual_seed(0))
    dc = geo_sym(pr, gt[perm], G)

    def summ(x):
        return {"median_deg": float(x.median()), "mean_deg": float(x.mean()),
                **{f"frac_within_{t}deg": float((x < t).float().mean()) for t in (5, 10, 15, 30)}}

    res = {"n": len(gt), "sym": a.sym, "n_sym_ops": int(G.shape[0]),
           "result": summ(d), "chance": summ(dc)}
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"n={len(gt)}  sym={a.sym} -> {G.shape[0]} equivalent orientation(s)")
    print(f"  result  median {res['result']['median_deg']:8.3f} deg   "
          f"<15deg {res['result']['frac_within_15deg']:.4f}")
    print(f"  chance  median {res['chance']['median_deg']:8.3f} deg   "
          f"<15deg {res['chance']['frac_within_15deg']:.4f}")
    if res["result"]["median_deg"] > 0.5 * res["chance"]["median_deg"]:
        print("  WARNING: result is not clearly separated from chance -- suspect the pipeline, "
              "not the method, until a convention check says otherwise")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

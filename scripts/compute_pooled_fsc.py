#!/usr/bin/env python
"""Pool the shell correlation across CESPED targets.

    python scripts/compute_pooled_fsc.py --targets 10166 10280 10409 10648

Separated from plotting because the correlations are the expensive part (full-box FFTs per
target) and figures are rebuilt far more often than the numbers change.

Targets differ in pixel size and box, so shell index k maps to a different spatial frequency
in each. Curves are resampled onto a common axis of FRACTION OF EACH TARGET'S OWN NYQUIST
before averaging; pooling raw k would mix incompatible scales. The reported band is one
standard deviation ACROSS targets -- spread between specimens, not an uncertainty on any
single curve.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402
from archer.conventions import read_mrc as rd  # noqa: E402

TARGETS = [10166, 10280, 10409, 10648]
NB = 44


def fsc(a, b, mask):
    m = mask > 0.5
    A = np.fft.fftshift(np.fft.fftn(np.where(m, a, 0)))
    B = np.fft.fftshift(np.fft.fftn(np.where(m, b, 0)))
    D = a.shape[0]; c = D // 2
    z, y, x = np.mgrid[:D, :D, :D]
    r = np.sqrt((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2).astype(int)
    out = np.full(c, np.nan)
    for k in range(1, c):
        s = r == k
        if s.sum() < 4:
            continue
        out[k] = np.real(np.sum(A[s] * np.conj(B[s]))) / max(
            np.sqrt(np.sum(np.abs(A[s]) ** 2) * np.sum(np.abs(B[s]) ** 2)), 1e-20)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=int, nargs="+", default=TARGETS)
    ap.add_argument("--runs_dir", default=osp.join(ROOT, "runs"),
                    help="directory holding the per-target evaluation outputs")
    ap.add_argument("--out", default=osp.join(ROOT, "data/fig3_pooled_fsc.json"))
    a = ap.parse_args()
    globals()["TARGETS"] = a.targets

    xs = np.linspace(0.05, 0.98, NB)
    acc = {k: [] for k in ("ours", "classical", "cryofm", "cryopares", "half")}
    for t in a.targets:
        base = osp.join(ROOT, f"runs/cesped_eval_iterated_{t}")
        cfm = osp.join(ROOT, f"runs/cryofm_iterated_{t}")
        # Prefer the COUNT-MATCHED cryoPARES reconstruction, built from the same number of
        # particles per half as our arm (60,000 on 10166/10280 where cryoPARES had the surplus;
        # our 203,000/117,478 on 10409/10648 where it had fewer). Falling back to the unmatched
        # build would let a particle-count difference read as a pose-quality difference.
        cprN = osp.join(ROOT, f"runs/cesped_eval_cryoparesN_{t}")
        cpr = cprN if osp.isfile(osp.join(cprN, "pred.mrc")) else \
            osp.join(ROOT, f"runs/cesped_eval_cryopares_{t}")
        cls = osp.join(ROOT, f"runs/cesped_eval_class_newton_{t}")
        mask = rd(osp.join(base, "mask.mrc")); gt = rd(osp.join(base, "gt.mrc"))
        pred = rd(osp.join(base, "pred.mrc"))
        rest = rd(osp.join(cfm, "avg_external_reconstruct.mrc"))
        h0 = rd(osp.join(base, "pred_0.mrc")); h1 = rd(osp.join(base, "pred_1.mrc"))
        # cryoPARES is reconstructed from ITS poses through the identical protocol, so the
        # curves differ only in the orientations that fed them.
        cp = rd(osp.join(cpr, "pred.mrc")) if osp.isfile(osp.join(cpr, "pred.mrc")) else None
        # classical: no learned component, scored on the SAME particles our arm used, so this
        # curve isolates the pose method from the sample
        cl = rd(osp.join(cls, "pred.mrc")) if osp.isfile(osp.join(cls, "pred.mrc")) else None
        D = gt.shape[0]
        kk = np.arange(1, D // 2) / (D / 2.0)
        pairs = [("ours", fsc(pred, gt, mask)[1:]),
                 ("cryofm", fsc(rest, gt, mask)[1:]),
                 ("half", fsc(h0, h1, mask)[1:])]
        if cp is not None and cp.shape == gt.shape:
            pairs.append(("cryopares", fsc(cp, gt, mask)[1:]))
        if cl is not None and cl.shape == gt.shape:
            pairs.append(("classical", fsc(cl, gt, mask)[1:]))
        for key, y in pairs:
            ok = np.isfinite(y)
            acc[key].append(np.interp(xs, kk[ok], y[ok]))
        print(f"  {t}: pooled (box {D})", flush=True)

    out = {"x": xs.tolist(), "targets": a.targets,
           "note": "x is fraction of each target's own Nyquist; band is std ACROSS targets"}
    for k, v in acc.items():
        M = np.vstack(v)
        out[k] = {"mean": np.nanmean(M, 0).tolist(), "std": np.nanstd(M, 0).tolist(),
                  "n": int(M.shape[0])}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

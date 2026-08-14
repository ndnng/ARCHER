#!/usr/bin/env python
"""Top-k curvature refinement: how much of the failure tail does search alone recover?

Takes the top-k grid candidates, runs the curvature (Newton) step on EACH independently so
every candidate reaches its own local optimum, re-scores the refined poses, and keeps the
winner.

    python scripts/topk_refine.py --ckpt weights/archer_base_2M.pt --k 50 --out topk.json

Refinement is what makes this more than re-ranking: the coarse grid score compares cell
centres, several of which may sit on the flank of the same basin, whereas after refinement
each candidate sits at the top of its own basin and the comparison is between basins.

The motivating measurement: for particles the argmax gets wrong, the cell nearest the true
pose still ranks high (median rank 41 of 36,864; inside the top 50 for 52.75% of failures).

AN ORACLE ARM IS REPORTED AT EVERY k, and it is the point of the experiment. It separates two
failure modes that call for different fixes: if even perfect selection among the k refined
candidates stays bad, the tail is not a search problem; if the oracle is good while the
score-selected result is not, that gap is the headroom available to a learned re-ranker. The
oracle uses the deposited poses to choose and is therefore not a claimable result -- it is the
measurement that says whether a selector has anything to win.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402

from archer import conventions as CV  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.cryodrgn_io import load_cryodrgn_particles  # noqa: E402
from predict_cesped_starfile import classical_diag_score, classical_newton  # noqa: E402
from archer.so3_grid import geodesic_deg, so3_grid_rotmats  # noqa: E402


def stats(e):
    return {"median": float(np.median(e)), "mean": float(e.mean()),
            "lt5": float((e < 5).mean()), "lt10": float((e < 10).mean()),
            "lt15": float((e < 15).mean())}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=osp.join(ROOT, "runs/cryodrgn_10076"))
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=8000)
    ap.add_argument("--n_ref", type=int, default=40000)
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--report_k", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    ap.add_argument("--refine_steps", type=int, default=4)
    ap.add_argument("--probe_eps_deg", type=float, default=1.0)
    ap.add_argument("--shell_max", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", default=osp.join(ROOT, "data/topk_refine.json"))
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: GPU-only by project policy.")
    dev = torch.device("cuda")
    from archer.scoring import score_against

    grid = so3_grid_rotmats(3).to(dev)

    o = load_cryodrgn_particles(a.src, a.D, idx=np.arange(0, a.n_ref), shift_sign=-1.0,
                                invert=True, device="cpu")
    p = load_cryodrgn_particles(a.src, a.D, idx=np.arange(a.n_ref, a.n_ref + a.n_eval),
                                shift_sign=-1.0, invert=True, device="cpu")
    v = centered_backproject(o["img_ft"].to(dev), o["R"].to(dev), o["ctf"].to(dev),
                             a.D, 1.0, dev)
    ref_ft = torch.fft.fftn((v.real if torch.is_complex(v) else v).float())
    del o, v
    torch.cuda.empty_cache()

    img = p["img_ft"].to(dev); ctf = p["ctf"].to(dev); Rt = p["R"].to(dev)
    N = img.shape[0]
    print(f"{N} particles | reference {a.n_ref} | grid {grid.shape[0]} | D={a.D} "
          f"apix={p['apix']:.4f}", flush=True)

    # --- top-k candidates from the coarse grid ------------------------------------------------
    cand = torch.empty(N, a.kmax, dtype=torch.long, device=dev)
    for s in range(0, N, a.chunk):
        e = slice(s, min(s + a.chunk, N))
        sc = score_against(ref_ft, img[e], ctf[e], grid, a.D, dev, shell_max=a.shell_max)
        cand[e] = sc.topk(a.kmax, dim=1).indices
        del sc
        torch.cuda.empty_cache()
    e0 = geodesic_deg(grid[cand[:, 0]], Rt).cpu().numpy()
    print(f"\nbaseline (grid argmax, no refinement): {stats(e0)}", flush=True)

    # --- refine EACH candidate to its own local optimum, then re-score -------------------------
    # done candidate-by-candidate over all particles rather than by flattening (N*k), which keeps
    # peak memory at one pass regardless of k
    Rref = torch.empty(N, a.kmax, 3, 3, device=dev)
    Sref = torch.empty(N, a.kmax, device=dev)
    for j in range(a.kmax):
        Rj = grid[cand[:, j]].clone()
        for s in range(0, N, a.chunk):
            e = slice(s, min(s + a.chunk, N))
            Rj[e] = classical_newton(ref_ft, img[e], ctf[e], Rj[e], a.D, dev,
                                     n_steps=a.refine_steps, eps_deg=a.probe_eps_deg,
                                     shell_max=a.shell_max)
            Sref[e, j] = classical_diag_score(ref_ft, img[e], ctf[e], Rj[e], a.D, dev,
                                              shell_max=a.shell_max)
            torch.cuda.empty_cache()
        Rref[:, j] = Rj
        if (j + 1) % 10 == 0 or j == 0:
            print(f"  refined candidate {j+1}/{a.kmax}", flush=True)

    # --- evaluate at each k: what the SCORE picks, and what an ORACLE could have picked ---------
    err = torch.empty(N, a.kmax, device=dev)
    for j in range(a.kmax):
        err[:, j] = geodesic_deg(Rref[:, j], Rt)
    err_np = err.cpu().numpy()

    res = {"n": int(N), "D": a.D, "kmax": a.kmax, "baseline_argmax": stats(e0), "by_k": {}}
    print(f"\n{'k':>4} | {'SCORE-SELECTED':^38} | {'ORACLE':^38}")
    print(f"{'':>4} | {'median':>8} {'<5':>8} {'<10':>8} {'<15':>8} | "
          f"{'median':>8} {'<5':>8} {'<10':>8} {'<15':>8}")
    print("-" * 88)
    for k in a.report_k:
        if k > a.kmax:
            continue
        pick = Sref[:, :k].argmax(1)
        es = err_np[np.arange(N), pick.cpu().numpy()]
        eo = err_np[:, :k].min(1)
        ss, so = stats(es), stats(eo)
        res["by_k"][str(k)] = {"score": ss, "oracle": so}
        print(f"{k:>4} | {ss['median']:>8.3f} {ss['lt5']:>8.4f} {ss['lt10']:>8.4f} "
              f"{ss['lt15']:>8.4f} | {so['median']:>8.3f} {so['lt5']:>8.4f} "
              f"{so['lt10']:>8.4f} {so['lt15']:>8.4f}")
    print("-" * 88)

    b = res["by_k"][str(max(a.report_k))]
    k = max(a.report_k)
    print(f"\n  ceiling from the rank study at k={k}: <15deg ~ 0.962 (k=50)")
    print(f"  search alone reaches                : <15deg = {b['score']['lt15']:.4f}")
    print(f"  refinement could reach (oracle)     : <15deg = {b['oracle']['lt15']:.4f}")
    gap = b["oracle"]["lt15"] - b["score"]["lt15"]
    res["selector_headroom_lt15"] = float(gap)
    print(f"\n  HEADROOM FOR A LEARNED SELECTOR     : {gap:+.4f} on <15deg")
    if gap > 0.01:
        print("  -> refinement reaches the right basin more often than the score picks it.\n"
              "     That gap is what a model over candidate poses would be competing for, and it\n"
              "     does not require creating information -- only choosing better among candidates\n"
              "     the data already contains.")
    else:
        print("  -> the score is already picking about as well as refinement allows. A learned\n"
              "     selector has nothing to win here; the remaining tail is not a selection problem.")

    json.dump(res, open(a.out, "w"), indent=1)
    print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()

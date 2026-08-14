#!/usr/bin/env python
"""Per-particle angular errors for the learned and classical arms on one CESPED target.

    python scripts/eval_arms_cesped.py --targets 10409 --ckpt weights/archer_base_2M.pt

Both arms score the SAME half-set against the SAME reference, reconstructed from the opposite
half at deposited poses, so no scored particle contributes to the map it is scored against.
The arms differ only in where the starting orientation comes from:

  learned    network argmax over the grid, then classical re-score, then the curvature step
  classical  classical grid argmax, then the curvature step -- no checkpoint consulted

Writes per-particle errors for both arms so the CDFs can be pooled across targets.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer import conventions as CV                                     # noqa: E402
from archer.slicing import centered_backproject            # noqa: E402
from archer.so3_grid import so3_grid_rotmats                        # noqa: E402
from archer.model import (RefConditionedPoseNet, INPUT_MODES, make_input,   # noqa: E402
                   render_templates)

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402


def zscore(x):
    return (x - x.mean(dim=(-2, -1), keepdim=True)) / x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
from predict_cesped_starfile import classical_newton          # noqa: E402


def geo(A, B):
    tr = torch.einsum("nij,nij->n", A, B)
    return torch.rad2deg(torch.arccos(torch.clamp((tr - 1) / 2, -1, 1)))



def sym_ops(sym: str, device):
    """Rotations g with V(g x) = V(x). A particle at R and at R g produce identical projections,
    so the pose is only ever determined up to this set and the geodesic must be minimised over it.
    Scoring D2 or C2 targets without this charges a correct answer as a ~180 deg error."""
    import numpy as _np
    s = (sym or "C1").strip().upper()
    def Rz(t): return _np.array([[_np.cos(t), -_np.sin(t), 0], [_np.sin(t), _np.cos(t), 0], [0, 0, 1]])
    def Rx(t): return _np.array([[1, 0, 0], [0, _np.cos(t), -_np.sin(t)], [0, _np.sin(t), _np.cos(t)]])
    def Ry(t): return _np.array([[_np.cos(t), 0, _np.sin(t)], [0, 1, 0], [-_np.sin(t), 0, _np.cos(t)]])
    ops = [_np.eye(3)]
    if s.startswith("C") and s[1:].isdigit():
        n = int(s[1:])
        ops = [Rz(2 * _np.pi * k / n) for k in range(n)]
    elif s.startswith("D") and s[1:].isdigit():
        n = int(s[1:])
        ops = [Rz(2 * _np.pi * k / n) for k in range(n)]
        ops += [g @ Rx(_np.pi) for g in list(ops)]
    return torch.tensor(_np.stack(ops), dtype=torch.float32, device=device)


def geo_sym(Rp, Rt, G):
    """min over g of geodesic(Rp, Rt g)."""
    best = None
    for i in range(G.shape[0]):
        e = geo(Rp, torch.einsum("nij,jk->nik", Rt, G[i]))
        best = e if best is None else torch.minimum(best, e)
    return best


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=osp.join(ROOT, "weights/archer_base_2M.pt"))
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--target", required=True)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=8000)
    ap.add_argument("--n_ref", type=int, default=20000)
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--refine_steps", type=int, default=4)
    ap.add_argument("--probe_eps_deg", type=float, default=1.0)
    ap.add_argument("--shell_max", type=int, default=16)
    ap.add_argument("--class_chunk", type=int, default=2048)
    ap.add_argument("--pchunk", type=int, default=256)
    ap.add_argument("--tchunk", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. GPU-only by project policy.")
    dev = torch.device("cuda")
    os.makedirs(a.outdir, exist_ok=True)
    from archer.scoring import score_against

    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    net = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev).eval()
    net.load_state_dict(st["model"])
    grid = so3_grid_rotmats(a.hp_order).to(dev)
    pdir = osp.join(a.cesped_root, a.target)
    sym = json.load(open(osp.join(pdir, "info_0.json")))["symmetry"]
    G = sym_ops(sym, dev)
    print(f"[{a.target}] symmetry {sym} -> {G.shape[0]} equivalent orientation(s)", flush=True)

    p = CV.load_real_particles(osp.join(pdir, "particles_1.star"), pdir, a.D,
                               n=a.n_eval, seed=a.seed, device="cpu")
    o = CV.load_real_particles(osp.join(pdir, "particles_0.star"), pdir, a.D,
                               n=a.n_ref, seed=a.seed + 101, device="cpu")
    img_ft = p["img_ft"].to(dev); ctf = p["ctf"].to(dev); R_true = p["R"].to(dev)
    N = img_ft.shape[0]
    obs = zscore(torch.fft.ifft2(img_ft).real)
    print(f"[{a.target}] reference {o['n']} | scored {N} | apix {p['apix']:.3f}", flush=True)

    v = centered_backproject(o["img_ft"].to(dev), o["R"].to(dev), o["ctf"].to(dev),
                             a.D, a.recon_snr, dev)
    ref_ft = torch.fft.fftn(v.real if torch.is_complex(v) else v)
    del o
    torch.cuda.empty_cache()

    out = {}

    def stat(R, tag):
        e = geo(R, R_true)
        es = geo_sym(R, R_true, G)
        d = {"median": float(e.median()), "lt5": float((e < 5).float().mean()),
             "lt15": float((e < 15).float().mean()),
             "median_sym": float(es.median()), "lt5_sym": float((es < 5).float().mean()),
             "lt15_sym": float((es < 15).float().mean()),
             "symmetry": sym, "n": int(N)}
        print(f"  {tag:<22} median {d['median']:7.3f} (sym {d['median_sym']:7.3f})  "
              f"<15 {d['lt15']:.4f} (sym {d['lt15_sym']:.4f})", flush=True)
        out[tag] = d
        np.save(osp.join(a.outdir, f"err_{tag}.npy"), e.cpu().numpy())
        np.save(osp.join(a.outdir, f"errsym_{tag}.npy"), es.cpu().numpy())
        np.save(osp.join(a.outdir, f"R_{tag}.npy"), R.cpu().numpy())
        return e

    # ---- learned arm: network argmax, then the same classical refinement
    embs = []
    for s in range(0, grid.shape[0], a.tchunk):
        t = render_templates(ref_ft, grid[s:s + a.tchunk], centered=True).to(dev)
        embs.append(net.encode_templates(t))
    temb = torch.cat(embs, 0); del embs
    Rl = torch.empty(N, 3, 3, device=dev)
    for s in range(0, N, a.pchunk):
        e = slice(s, min(s + a.pchunk, N))
        u = net.encode_images(make_input(obs[e], ctf[e], imode))
        Rl[e] = grid[net.logits(u, temb).argmax(1)]
    del temb
    torch.cuda.empty_cache()
    stat(Rl, "model_argmax")

    # ---- classical arm: grid argmax with no checkpoint consulted, then curvature
    Rc = torch.empty(N, 3, 3, device=dev)
    for s in range(0, N, a.class_chunk):
        e = slice(s, min(s + a.class_chunk, N))
        sc = score_against(ref_ft, img_ft[e], ctf[e], grid, a.D, dev, shell_max=a.shell_max)
        Rc[e] = grid[sc.argmax(1)]
        del sc
        torch.cuda.empty_cache()
    stat(Rc, "classical_grid")
    for s in range(0, N, a.class_chunk):
        e = slice(s, min(s + a.class_chunk, N))
        Rc[e] = classical_newton(ref_ft, img_ft[e], ctf[e], Rc[e], a.D, dev,
                                 n_steps=a.refine_steps, eps_deg=a.probe_eps_deg,
                                 shell_max=a.shell_max)
        torch.cuda.empty_cache()
    stat(Rc, "classical")

    # ---- our pipeline: the learned start carried through the same refinement
    for s in range(0, N, a.class_chunk):
        e = slice(s, min(s + a.class_chunk, N))
        Rl[e] = classical_newton(ref_ft, img_ft[e], ctf[e], Rl[e], a.D, dev,
                                 n_steps=a.refine_steps, eps_deg=a.probe_eps_deg,
                                 shell_max=a.shell_max)
        torch.cuda.empty_cache()
    stat(Rl, "model_plus_refine")

    np.save(osp.join(a.outdir, "R_true.npy"), R_true.cpu().numpy())
    json.dump(out, open(osp.join(a.outdir, f"arms_{a.target}.json"), "w"), indent=1)
    print(f"-> {a.outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

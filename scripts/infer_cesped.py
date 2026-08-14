#!/usr/bin/env python
"""End-to-end inference on a CESPED target: predict poses, iterate, reconstruct.

Runs the full pipeline unchanged on one or more targets and writes the resulting maps.

    python scripts/infer_cesped.py --targets 10409 --ckpt weights/archer_base_2M.pt

The pipeline is model argmax over the SO(3) grid followed by inference-time iteration
(reconstruct -> re-score -> repeat). Nothing is retrained per target.

Leak-free by construction: the reference is reconstructed from `rlnRandomSubset == 1` at the
deposited poses, and the model is then run on subset 2, so no particle scored here
contributed to the map it is scored against.

Four arms are reported on every target: consensus poses (the ceiling these particles can
reach), model poses at iteration 0, model poses after iteration, and shuffled poses (the
floor). The floor is not optional -- a Wiener reconstruction from arbitrary poses still
produces a compact blob that is easy to mistake for a structure.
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

from archer import conventions as CV  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.scoring import score_against  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.so3_grid import geodesic_deg, so3_grid_rotmats  # noqa: E402


@torch.no_grad()
def recon(img_ft, R, ctf, D, snr, dev):
    v = centered_backproject(img_ft, R, ctf, D, snr, dev)
    return v.real if torch.is_complex(v) else v


def save_mrc(vol, path, apix):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(vol.detach().cpu().numpy(), dtype=np.float32))
        m.voxel_size = apix


@torch.no_grad()
def run_one(name, star, pdir, model, grid, imode, centered, a, dev):
    h1 = CV.load_real_particles(star, pdir, a.D, n=a.n_ref, half="1", seed=0, device="cpu")
    h2 = CV.load_real_particles(star, pdir, a.D, n=a.n_particles, half="2", seed=0, device="cpu")
    apix = h2["apix"]
    print(f"\n=== {name} ===  ref {h1['n']} (half 1) | test {h2['n']} (half 2) | "
          f"D={a.D} @ {apix:.3f} A/px  (Nyquist {2*apix:.2f} A)", flush=True)

    ref = recon(h1["img_ft"].to(dev), h1["R"].to(dev), h1["ctf"].to(dev), a.D, a.snr, dev)
    ref_ft = torch.fft.fftn(ref)

    img_ft, ctf, R_true = (h2["img_ft"].to(dev), h2["ctf"].to(dev), h2["R"].to(dev))
    obs = torch.fft.ifft2(img_ft).real
    obs = (obs - obs.mean(dim=(-2, -1), keepdim=True)) / obs.std(
        dim=(-2, -1), keepdim=True).clamp_min(1e-8)

    embs = []
    for s in range(0, grid.shape[0], 1024):
        embs.append(model.encode_templates(
            render_templates(ref_ft, grid[s:s + 1024], centered=centered).to(dev)))
    temb = torch.cat(embs, 0)
    preds = []
    for s in range(0, obs.shape[0], 256):
        preds.append(model.logits(model.encode_images(
            make_input(obs[s:s + 256], ctf[s:s + 256], imode)), temb).argmax(1))
    k = torch.cat(preds)
    del temb, embs
    torch.cuda.empty_cache()

    def stats(kk):
        e = geodesic_deg(grid[kk], R_true)
        v = recon(img_ft, grid[kk], ctf, a.D, a.snr, dev)
        c = CV.fsc(torch.fft.fftn(v), ref_ft)
        return ({"lt15": float((e < 15).float().mean()),
                 "lt10": float((e < 10).float().mean()),
                 "median": float(e.median()),
                 "meanfsc": float(np.nanmean(c[1:a.D // 2])),
                 "res": CV.fsc_resolution(c, a.D, apix)}, v, c)

    r0, v0, c0 = stats(k)
    print(f"  iter 0: <15 {r0['lt15']:.4f}  <10 {r0['lt10']:.4f}  median {r0['median']:.1f}  "
          f"{r0['res']:.2f} A", flush=True)
    for it in range(1, a.iters + 1):
        newk = torch.empty_like(k)
        v = recon(img_ft, grid[k], ctf, a.D, a.snr, dev)
        vft = torch.fft.fftn(v)
        for s in range(0, img_ft.shape[0], 256):
            sl = slice(s, min(s + 256, img_ft.shape[0]))
            sc = score_against(vft, img_ft[sl], ctf[sl], grid, a.D, dev)
            newk[sl] = sc.argmax(1)
            del sc
        k = newk
        torch.cuda.empty_cache()
        rI, vI, cI = stats(k)
        print(f"  iter {it}: <15 {rI['lt15']:.4f}  <10 {rI['lt10']:.4f}  "
              f"median {rI['median']:.1f}  {rI['res']:.2f} A", flush=True)

    vT, cT = recon(img_ft, R_true, ctf, a.D, a.snr, dev), None
    cT = CV.fsc(torch.fft.fftn(vT), ref_ft)
    perm = torch.randperm(R_true.shape[0], device=dev)
    vS = recon(img_ft, grid[k][perm], ctf, a.D, a.snr, dev)
    cS = CV.fsc(torch.fft.fftn(vS), ref_ft)

    out = {"dataset": name, "apix": apix, "nyquist": 2 * apix,
           "n_ref": h1["n"], "n_test": h2["n"], "iter0": r0, "final": rI,
           "ceiling": {"meanfsc": float(np.nanmean(cT[1:a.D // 2])),
                       "res": CV.fsc_resolution(cT, a.D, apix)},
           "floor": {"meanfsc": float(np.nanmean(cS[1:a.D // 2])),
                     "res": CV.fsc_resolution(cS, a.D, apix)}}
    print(f"  ceiling (consensus poses): meanFSC {out['ceiling']['meanfsc']:.4f} "
          f"{out['ceiling']['res']:.2f} A | floor (shuffled): "
          f"{out['floor']['meanfsc']:.4f}", flush=True)

    d = osp.join(a.outdir, name)
    os.makedirs(d, exist_ok=True)
    for nm, v in (("reference_half1", ref), ("consensus_half2", vT),
                  ("model_iter0", v0), ("model_final", vI), ("shuffled", vS)):
        save_mrc(v, osp.join(d, nm + ".mrc"), apix)
    return out, {"reference (half 1, consensus)": ref, "consensus poses (ceiling)": vT,
                 "model, iteration 0": v0, "model, after iteration": vI,
                 "shuffled poses (floor)": vS}, \
        {"consensus poses (ceiling)": cT, "model, iteration 0": c0,
         "model, after iteration": cI, "shuffled (floor)": cS}, apix


def figure(name, vols, curves, apix, D, outdir, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(vols)
    fig = plt.figure(figsize=(15.5, 3.05 * len(names)))
    gs = fig.add_gridspec(len(names), 5, width_ratios=[1, 1, 1, 1, 1.5])
    c = D // 2
    for r, nm in enumerate(names):
        v = vols[nm].detach().cpu().numpy()
        panes = [("XY", v[c]), ("XZ", v[:, c]), ("YZ", v[:, :, c]), ("Z proj", v.sum(0))]
        lo, hi = np.percentile(np.concatenate([p.ravel() for _, p in panes]), [1, 99])
        for j, (lbl, im) in enumerate(panes):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(lbl, fontsize=10)
            if j == 0:
                ax.set_ylabel(nm, fontsize=8)
    ax = fig.add_subplot(gs[:, 4])
    k = np.arange(1, D // 2)
    for lbl, cc in curves.items():
        ax.plot(k, np.asarray(cc)[k], marker="o", ms=2.5, lw=1.2, label=lbl)
    ax.axhline(0.143, ls="--", c="k", lw=1, label="FSC = 0.143")
    ax.set_xlabel("shell index"); ax.set_ylabel("FSC vs half-1 reference")
    ax.set_ylim(-0.15, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    t = ax.twiny(); t.set_xlim(ax.get_xlim())
    sel = np.arange(4, D // 2, 6)
    t.set_xticks(sel); t.set_xticklabels([f"{D*apix/s:.0f}" for s in sel], fontsize=7)
    fig.suptitle(f"EMPIAR-{name}: {summary}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p = osp.join(outdir, f"cesped_{name}.png")
    fig.savefig(p, dpi=125); plt.close(fig)
    print(f"  wrote {p}", flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cesped_root", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--n_ref", type=int, default=4000)
    ap.add_argument("--n_particles", type=int, default=2500)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--snr", type=float, default=1.0)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    targs = st["args"]
    grid = so3_grid_rotmats(targs["hp_order"]).to(dev)
    imode = targs.get("input_mode", "raw_flip")
    model = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev)
    model.load_state_dict(st["model"]); model.eval()
    centered = not targs.get("uncentered", False)
    print(f"ckpt step {st['step']} | grid {grid.shape[0]} (hp_order {targs['hp_order']}) | "
          f"{len(a.datasets)} datasets, NONE seen in training", flush=True)

    allr = []
    for name in a.datasets:
        d = osp.join(a.cesped_root, name)
        stars = sorted([f for f in os.listdir(d) if f.endswith(".star")])
        if not stars:
            print(f"  {name}: no star file, skipping", flush=True); continue
        try:
            r, vols, curves, apix = run_one(name, osp.join(d, stars[0]), d, model, grid,
                                            imode, centered, a, dev)
        except Exception as e:
            print(f"  {name}: FAILED {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
            continue
        allr.append(r)
        figure(name, vols, curves, apix, a.D,
               a.outdir, f"{r['n_test']} particles @ {apix:.2f} A/px | "
               f"model <15deg {r['iter0']['lt15']:.3f} -> {r['final']['lt15']:.3f} after "
               f"iteration | map {r['iter0']['res']:.2f} -> {r['final']['res']:.2f} A "
               f"(ceiling {r['ceiling']['res']:.2f})")
        del vols
        torch.cuda.empty_cache()

    json.dump(allr, open(a.out, "w"), indent=2)
    print(f"\n{'dataset':<10}{'A/px':>7}{'<15 it0':>9}{'<15 fin':>9}{'med fin':>9}"
          f"{'res it0':>9}{'res fin':>9}{'ceiling':>9}{'floor FSC':>11}")
    for r in allr:
        print(f"{r['dataset']:<10}{r['apix']:>7.2f}{r['iter0']['lt15']:>9.4f}"
              f"{r['final']['lt15']:>9.4f}{r['final']['median']:>9.1f}"
              f"{r['iter0']['res']:>9.2f}{r['final']['res']:>9.2f}"
              f"{r['ceiling']['res']:>9.2f}{r['floor']['meanfsc']:>11.4f}", flush=True)
    if allr:
        g = lambda k, s: np.mean([r[s][k] for r in allr])  # noqa: E731
        print(f"\nmean across {len(allr)} datasets: <15deg {g('lt15','iter0'):.4f} -> "
              f"{g('lt15','final'):.4f} | mean FSC {g('meanfsc','iter0'):.4f} -> "
              f"{g('meanfsc','final'):.4f} (ceiling {g('meanfsc','ceiling'):.4f}, "
              f"floor {g('meanfsc','floor'):.4f})", flush=True)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":
    main()

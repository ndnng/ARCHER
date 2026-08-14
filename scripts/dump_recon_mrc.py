#!/usr/bin/env python
"""Write MRC maps at each arm's predicted poses, for visual inspection.

    python scripts/dump_recon_mrc.py --target 10409 --outdir runs/mrc_viz

All maps are written at the same box and sampling, with the same backprojector and the same
particle subset, so any visible difference is the arm and not the pipeline.

The shuffled-pose arm is the one to look at first. A Wiener reconstruction from RANDOM poses
still produces a compact, protein-looking blob; comparing an arm against its own shuffled
control is what separates recovered particle information from structure the pipeline painted
on. An image-enhancement stage that improves the shuffled map is adding reference structure,
not recovering signal.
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
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402

from archer import conventions as CV  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.so3_grid import geodesic_deg, so3_grid_rotmats  # noqa: E402


def zscore(x):
    return (x - x.mean(dim=(-2, -1), keepdim=True)) / x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def save_mrc(path, vol, apix):
    import mrcfile
    v = vol.detach().float().cpu().numpy()
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.ascontiguousarray(v, dtype=np.float32))
        f.voxel_size = float(apix)
    print(f"    wrote {path}  ({v.shape}, apix {apix:.4f}, "
          f"min {v.min():+.4f} max {v.max():+.4f})", flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", nargs="+", default=["flow", "diffusion"])
    ap.add_argument("--export_dir",
                    default=osp.join(ROOT, "runs/particles_10409"))
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--target", default="10409")
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--D_pose", type=int, default=64, help="box the pose models were trained at")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--n_ref", type=int, default=20000)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--pchunk", type=int, default=256)
    ap.add_argument("--tchunk", type=int, default=2048)
    ap.add_argument("--outdir", default=osp.join(ROOT, "runs/mrc_viz"))
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: GPU-only by project policy.")
    dev = torch.device("cuda")
    os.makedirs(a.outdir, exist_ok=True)
    pdir = osp.join(a.cesped_root, a.target)
    summary = {}

    def recon(img_ft, R, ctf, D):
        v = centered_backproject(img_ft, R, ctf, D, a.recon_snr, dev)
        return (v.real if torch.is_complex(v) else v).float()

    # ------------------------------------------------------------------ FLOW
    if "flow" in a.which:
        print("\n=== FLOW: raw vs enhanced, at true and at shuffled poses", flush=True)
        arms = {}
        for tag in ("raw", "enhanced"):
            star = osp.join(a.export_dir, f"{tag}_half0.star")
            if not osp.isfile(star):
                print(f"  (skip flow: missing {star})")
                arms = {}
                break
            arms[tag] = CV.load_real_particles(star, a.export_dir, a.D, n=a.n, seed=0,
                                               device="cpu")
        if arms:
            R_true = arms["raw"]["R"]
            g = torch.Generator().manual_seed(0)
            R_shuf = R_true[torch.randperm(R_true.shape[0], generator=g)]
            apix = arms["raw"]["apix"]
            for pose_tag, R in (("true", R_true), ("shuffled", R_shuf)):
                for tag in ("raw", "enhanced"):
                    p = arms[tag]
                    v = recon(p["img_ft"].to(dev), R.to(dev), p["ctf"].to(dev), a.D)
                    save_mrc(osp.join(a.outdir, f"flow_{tag}_{pose_tag}.mrc"), v, apix)
                    del v
                    torch.cuda.empty_cache()
            summary["flow"] = {"n": int(R_true.shape[0]), "D": a.D, "apix": float(apix)}
            del arms
            torch.cuda.empty_cache()

    # ------------------------------------------------------------- DIFFUSION
    if "diffusion" in a.which:
        print("\n=== DIFFUSION: maps from each arm's PREDICTED poses, deposited as the ceiling",
              flush=True)
        D = a.D_pose
        p = CV.load_real_particles(osp.join(pdir, "particles_0.star"), pdir, D, n=a.n, seed=0,
                                   device="cpu")
        o = CV.load_real_particles(osp.join(pdir, "particles_1.star"), pdir, D, n=a.n_ref, seed=1,
                                   device="cpu")
        img = p["img_ft"].to(dev); ctf = p["ctf"].to(dev); Rt = p["R"].to(dev)
        obs = zscore(torch.fft.ifft2(img).real)
        N = img.shape[0]
        grid = so3_grid_rotmats(a.hp_order).to(dev)
        ref_ft = torch.fft.fftn(recon(o["img_ft"].to(dev), o["R"].to(dev), o["ctf"].to(dev), D))
        del o
        torch.cuda.empty_cache()

        save_mrc(osp.join(a.outdir, "diff_deposited.mrc"), recon(img, Rt, ctf, D), p["apix"])
        summary["diffusion"] = {"n": int(N), "D": D, "apix": float(p["apix"]), "arms": {}}

        for tag, ck in (("diff", "weights/archer_base_diffusion.pt"),
                        ("ctrl", "weights/archer_base_2M.pt")):
            if not osp.isfile(ck):
                print(f"  (skip {tag}: no {ck})")
                continue
            st = torch.load(ck, map_location="cpu", weights_only=False)
            t = st["args"]
            imode = t.get("input_mode", "raw_flip")
            net = RefConditionedPoseNet(size=t["size"], img_in_ch=INPUT_MODES[imode]).to(dev).eval()
            # the diffusion arms carry an extra head; the pose tower is what reconstructs
            missing = net.load_state_dict(st["model"], strict=False)

            # THE DIFFUSION ARMS NEED THEIR DENOISER REBUILT, not just the pose tower: their input
            # mode raw_flip_diff feeds the denoised image as a third channel, so without it the
            # network is handed the wrong input entirely. The arm's own `null` setting is restored
            # too -- for diffnull that shuffles the denoised channel across the batch, which is
            # exactly the ablation it was trained and evaluated under.
            DEN = None
            if imode == "raw_flip_diff":
                from archer.diffusion_head import DiffusionDenoiseHead
                _Dn = torch.load(t["noise_psd"], map_location="cpu",
                                 weights_only=False)["psd2d_full"].shape[-1]
                DEN = DiffusionDenoiseHead(noise_psd_pt=t["noise_psd"], D=_Dn,
                                           base_ch=t["diff_head_base_ch"],
                                           wiener=t["diff_head_wiener"]).to(dev).eval()
                if st.get("denoiser") is None:
                    print(f"  (skip {tag}: input mode needs a denoiser but the checkpoint has none)")
                    continue
                DEN.load_state_dict(st["denoiser"])
                DEN.null = bool(t.get("diff_head_null", False))
                print(f"  {tag}: denoiser restored (null={DEN.null})", flush=True)
            embs = []
            for s in range(0, grid.shape[0], a.tchunk):
                tt = render_templates(ref_ft, grid[s:s + a.tchunk], centered=True).to(dev)
                embs.append(net.encode_templates(tt))
            temb = torch.cat(embs, 0); del embs
            R = torch.empty(N, 3, 3, device=dev)
            for s in range(0, N, a.pchunk):
                e = slice(s, min(s + a.pchunk, N))
                u = net.encode_images(make_input(obs[e], ctf[e], imode, denoiser=DEN))
                R[e] = grid[net.logits(u, temb).argmax(1)]
            del temb
            torch.cuda.empty_cache()
            err = geodesic_deg(R, Rt)
            st_ = {"median": float(err.median()), "lt15": float((err < 15).float().mean()),
                   "step": int(st.get("step", -1)),
                   "unexpected_keys": len(getattr(missing, "unexpected_keys", []))}
            summary["diffusion"]["arms"][tag] = st_
            print(f"  {tag:>9} @ step {st_['step']}: median {st_['median']:.3f} deg  "
                  f"<15 {st_['lt15']:.4f}", flush=True)
            save_mrc(osp.join(a.outdir, f"diff_{tag}_pred.mrc"), recon(img, R, ctf, D), p["apix"])
            del net, R, DEN
            torch.cuda.empty_cache()

    json.dump(summary, open(osp.join(a.outdir, "mrc_summary.json"), "w"), indent=1)
    print(f"\nwritten maps + mrc_summary.json to {a.outdir}", flush=True)
    if "flow" in summary:
        print("\nThe pair to look at first:\n"
              f"  {a.outdir}/flow_raw_shuffled.mrc   vs   {a.outdir}/flow_enhanced_shuffled.mrc\n"
              "Both are built from particles at RANDOM poses, so any protein-like density in the\n"
              "enhanced one was added by the enhancement, not recovered from the data.", flush=True)


if __name__ == "__main__":
    main()

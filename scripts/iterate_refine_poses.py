#!/usr/bin/env python
"""Iterated self-consistent pose refinement with a curvature step at every round.

Alternates reconstruction and re-scoring: reconstruct from the current poses, re-score every
particle against that reconstruction with the classical matched filter, apply a continuous
curvature (Newton) step, repeat.

    python scripts/iterate_refine_poses.py --target 10409 --ckpt weights/archer_base_2M.pt \
        --iters 3 --out refined.json

The loop targets the SUCCESS FRACTION rather than the median, which is the pose statistic
that best tracks retained conformational signal (corr(CCA, <15deg) = +0.765).

THE LOOP IS SELF-CONSISTENT, AND THAT IS ITS RISK. Reconstructing from the current poses and
then scoring against that reconstruction can converge to a confident wrong answer: a
gold-standard FSC can improve while the poses sit at chance, because both halves agree with
each other rather than with the specimen. Accuracy against the DEPOSITED poses is therefore
printed at every iteration, and the run is only useful while that number is rising. The loop
cannot supply that diagnostic itself.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402

from archer import conventions as CV  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from predict_cesped_starfile import classical_newton, rotmats_to_relion_euler  # noqa: E402
from archer.so3_grid import geodesic_deg, so3_grid_rotmats  # noqa: E402


def zscore(x):
    return (x - x.mean(dim=(-2, -1), keepdim=True)) / x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def report(R, R_true, tag):
    e = geodesic_deg(R, R_true)
    d = {"median": float(e.median()), "lt5": float((e < 5).float().mean()),
         "lt10": float((e < 10).float().mean()), "lt15": float((e < 15).float().mean())}
    print(f"  {tag:<22} median {d['median']:6.2f}  <5 {d['lt5']:.4f}  "
          f"<10 {d['lt10']:.4f}  <15 {d['lt15']:.4f}", flush=True)
    return d


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--target", default="10409")
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--n_per_half", type=int, default=0, help="0 = all")
    ap.add_argument("--n_ref", type=int, default=20000)
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--refine_steps", type=int, default=4)
    ap.add_argument("--probe_eps_deg", type=float, default=1.0)
    ap.add_argument("--shell_max", type=int, default=16)
    ap.add_argument("--class_chunk", type=int, default=8192)
    ap.add_argument("--pchunk", type=int, default=256)
    ap.add_argument("--tchunk", type=int, default=2048)
    ap.add_argument("--no_curvature", action="store_true",
                    help="ABLATION: iterate with the grid re-score only, as the original "
                         "procedure did, so the curvature step's contribution is separable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref_map", default=None,
                    help="external initial reference (MRC). When given, iteration 0 scores against "
                         "THIS map instead of a reconstruction from the opposite half at deposited "
                         "poses -- the deployment setting, where no pose labels exist anywhere.")
    ap.add_argument("--ref_rescale", type=int, default=1,
                    help="put an external --ref_map on the scale a backprojection of these "
                         "particles implies; load_map otherwise forces unit std (default on)")
    ap.add_argument("--ref_lowpass", type=int, default=0,
                    help="optional shell cutoff applied to --ref_map, to test how crude V0 may be")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. This is GPU-only by project policy.")
    dev = torch.device("cuda")
    os.makedirs(a.outdir, exist_ok=True)

    from archer.scoring import score_against
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    net = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev).eval()
    net.load_state_dict(st["model"])

    # A DIFFUSION-HEAD CHECKPOINT CANNOT BE RUN WITHOUT ITS DENOISER. Those arms use input mode
    # raw_flip_diff, whose third channel IS the denoised image; loading only the pose tower would
    # feed the encoder the wrong input entirely rather than fail loudly. The arm's own `null`
    # setting is restored so diffnull reproduces the ablation it was trained under.
    DEN = None
    if imode == "raw_flip_diff":
        from archer.diffusion_head import DiffusionDenoiseHead
        if st.get("denoiser") is None:
            raise SystemExit(f"{a.ckpt} uses {imode} but carries no denoiser state")
        _Dn = torch.load(targs["noise_psd"], map_location="cpu",
                         weights_only=False)["psd2d_full"].shape[-1]
        DEN = DiffusionDenoiseHead(noise_psd_pt=targs["noise_psd"], D=_Dn,
                                   base_ch=targs["diff_head_base_ch"],
                                   wiener=targs["diff_head_wiener"]).to(dev).eval()
        DEN.load_state_dict(st["denoiser"])
        DEN.null = bool(targs.get("diff_head_null", False))
        print(f"  diffusion denoiser restored (null={DEN.null})", flush=True)
    grid = so3_grid_rotmats(a.hp_order).to(dev)
    pdir = osp.join(a.cesped_root, a.target)
    print(f"scorer {a.ckpt} @ step {st['step']}   curvature={'OFF' if a.no_curvature else 'ON'}",
          flush=True)

    import starfile as sf
    summary = {}
    for hid in (0, 1):
        p = CV.load_real_particles(osp.join(pdir, f"particles_{hid}.star"), pdir, a.D,
                                   n=(a.n_per_half or None), seed=a.seed, device="cpu")
        o = CV.load_real_particles(osp.join(pdir, f"particles_{1 - hid}.star"), pdir, a.D,
                                   n=a.n_ref, seed=a.seed + 101, device="cpu")
        img_ft = p["img_ft"].to(dev); ctf = p["ctf"].to(dev); R_true = p["R"].to(dev)
        N = img_ft.shape[0]
        obs = zscore(torch.fft.ifft2(img_ft).real)
        print(f"\nhalfset {hid}: {N} particles", flush=True)

        def recon(R):
            v = centered_backproject(img_ft, R, ctf, a.D, a.recon_snr, dev)
            return torch.fft.fftn(v.real if torch.is_complex(v) else v)

        # iteration 0: the LEARNED scorer against an initial reference.
        # With --ref_map the reference is supplied externally and NO pose label is used anywhere in
        # the run; without it the reference is rebuilt from the opposite half at deposited poses.
        if a.ref_map:
            ref_ft, ref_apix = CV.load_map(a.ref_map, a.D, device=dev)
            if a.ref_lowpass:
                f = torch.fft.fftfreq(a.D, device=dev) * a.D
                fz, fy, fx = torch.meshgrid(f, f, f, indexing="ij")
                ref_ft = ref_ft * (torch.sqrt(fx**2 + fy**2 + fz**2) <= a.ref_lowpass)
            # SCALE. `load_map` normalises an external map to unit real-space std, but a Wiener
            # backprojection has a std ~26x smaller, and `encode_templates` is not scale
            # invariant (a ReLU stack precedes the l2 step). An external map therefore arrives
            # far off the scale the encoder expects and its templates encode to nonsense. The
            # fix is to measure the scale the data implies -- a backprojection from these very
            # particles, whose std is set by the images and CTF, not by whether the poses are
            # right -- and put the external map on it.
            if a.ref_rescale:
                _probe = centered_backproject(img_ft[:min(N, 2000)],
                                              grid[torch.randint(0, grid.shape[0], (min(N, 2000),),
                                                                 device=dev)],
                                              ctf[:min(N, 2000)], a.D, a.recon_snr, dev)
                _probe = _probe.real if torch.is_complex(_probe) else _probe
                _cur = torch.fft.ifftn(ref_ft).real.std()
                ref_ft = ref_ft * (_probe.std() / _cur.clamp_min(1e-20))
                print(f"  reference rescaled to the data's own scale "
                      f"(std {float(_cur):.4g} -> {float(_probe.std()):.4g})", flush=True)
            print(f"  external reference {osp.basename(a.ref_map)} "
                  f"(apix {ref_apix:.3f}"
                  + (f", low-passed to shell {a.ref_lowpass}" if a.ref_lowpass else "") + ")",
                  flush=True)
        else:
            ref_ft = torch.fft.fftn(
                (lambda v: v.real if torch.is_complex(v) else v)(
                    centered_backproject(o["img_ft"].to(dev), o["R"].to(dev),
                                         o["ctf"].to(dev), a.D, a.recon_snr, dev)))
        embs = []
        for s in range(0, grid.shape[0], a.tchunk):
            t = render_templates(ref_ft, grid[s:s + a.tchunk], centered=True).to(dev)
            embs.append(net.encode_templates(t))
        temb = torch.cat(embs, 0); del embs
        R = torch.empty(N, 3, 3, device=dev)
        for s in range(0, N, a.pchunk):
            e = slice(s, min(s + a.pchunk, N))
            u = net.encode_images(make_input(obs[e], ctf[e], imode, denoiser=DEN))
            R[e] = grid[net.logits(u, temb).argmax(1)]
        del temb
        torch.cuda.empty_cache()
        hist = [report(R, R_true, "iter 0 (model)")]

        for it in range(1, a.iters + 1):
            vft = recon(R)
            newR = torch.empty_like(R)
            for s in range(0, N, a.class_chunk):
                e = slice(s, min(s + a.class_chunk, N))
                sc = score_against(vft, img_ft[e], ctf[e], grid, a.D, dev, shell_max=a.shell_max)
                newR[e] = grid[sc.argmax(1)]
                del sc
                torch.cuda.empty_cache()
            R = newR
            hist.append(report(R, R_true, f"iter {it} (grid)"))
            if not a.no_curvature:
                for s in range(0, N, a.class_chunk):
                    e = slice(s, min(s + a.class_chunk, N))
                    R[e] = classical_newton(vft, img_ft[e], ctf[e], R[e], a.D, dev,
                                            n_steps=a.refine_steps, eps_deg=a.probe_eps_deg,
                                            shell_max=a.shell_max)
                    torch.cuda.empty_cache()
                hist.append(report(R, R_true, f"iter {it} (+curvature)"))

        rows = p["star_rows"].copy()
        eul = rotmats_to_relion_euler(R)
        rows["rlnAngleRot"], rows["rlnAngleTilt"], rows["rlnAnglePsi"] = eul[:, 0], eul[:, 1], eul[:, 2]
        d0 = sf.read(osp.join(pdir, f"particles_{hid}.star"))
        out = osp.join(a.outdir, f"iterated_half{hid}.star")
        sf.write({"optics": d0["optics"], "particles": rows} if isinstance(d0, dict) else rows,
                 out, overwrite=True)
        print(f"  wrote {out}", flush=True)
        summary[f"half{hid}"] = {"n": int(N), "history": hist}
        del img_ft, ctf, obs, R
        torch.cuda.empty_cache()

    json.dump(summary, open(osp.join(a.outdir, "iteration_summary.json"), "w"),
              indent=1, default=float)
    print(f"\nwritten {a.outdir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Track pose accuracy as noise rises, for the 2-channel and 3-channel models.

    python scripts/noise_sweep_denoiser.py --target 10409 --betas 0 0.5 1 2 4 --out sweep.json

A denoiser should pay where there is noise to remove, so the informative axis is a sweep
rather than a single SNR. If the denoising channel buys robustness the gap between the arms
widens as noise rises; if the arms track each other, it does not.

Added noise is coloured by the particles' own measured shell amplitude, so it degrades every
shell in proportion. White noise would be an unrealistically easy target for a denoiser
trained on coloured noise. `beta` is the amplitude of the added noise as a fraction of the
measured per-shell amplitude; beta = 0 is the native stack.

TWO CONFOUNDS, STATED RATHER THAN HIDDEN:
  1. The arms are not step-matched -- the 3-channel checkpoint stopped at 1,348,797 steps
     against 2,000,000 for the 2-channel model, so the denoiser runs with 650k fewer steps.
     A win for it under that handicap is conservative; a loss is confounded.
  2. D is fixed at 64 because the denoiser's noise model is built at that box. Running at 128
     would silently mismatch the shell profile it was trained against.
"""
from __future__ import annotations
import argparse, json, os.path as osp, sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402
from archer import conventions as CV                                              # noqa: E402
from archer.slicing import centered_backproject                     # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.so3_grid import so3_grid_rotmats, geodesic_deg                   # noqa: E402

ARMS = (("3-channel (denoiser)", "weights/archer_base_diffusion.pt"),
        ("2-channel (reported)", "weights/archer_base_2M.pt"))


def load_arm(ck, dev):
    """Returns (net, denoiser, input_mode). raw_flip_diff REQUIRES its denoiser module."""
    st = torch.load(osp.join(ROOT, ck), map_location="cpu", weights_only=False)
    a = st["args"]; imode = a.get("input_mode", "raw_flip")
    net = RefConditionedPoseNet(size=a["size"], img_in_ch=INPUT_MODES[imode]).to(dev).eval()
    net.load_state_dict(st["model"])
    dn = None
    if imode == "raw_flip_diff":
        from archer.diffusion_head import DiffusionDenoiseHead
        psd = a["noise_psd"]
        _D = torch.load(psd, map_location="cpu", weights_only=False)["psd2d_full"].shape[-1]
        dn = DiffusionDenoiseHead(noise_psd_pt=psd, D=_D, base_ch=a["diff_head_base_ch"],
                                  wiener=a["diff_head_wiener"]).to(dev).eval()
        dn.load_state_dict(st["denoiser"])
        dn.null = False
    return net, dn, imode, int(st.get("step", -1)), _D if imode == "raw_flip_diff" else None


def shell_amplitude(ft):
    """Mean |F| per integer shell of the uncentred FFT grid, as a (D,D) map."""
    D = ft.shape[-1]
    fy = torch.fft.fftfreq(D).view(-1, 1) * D
    fx = torch.fft.fftfreq(D).view(1, -1) * D
    r = torch.sqrt(fy ** 2 + fx ** 2).round().long().clamp(max=D // 2)
    amp = ft.abs().mean(0)
    prof = torch.zeros(D // 2 + 1)
    cnt = torch.zeros(D // 2 + 1)
    prof.index_add_(0, r.flatten(), amp.flatten())
    cnt.index_add_(0, r.flatten(), torch.ones_like(amp.flatten()))
    prof = prof / cnt.clamp_min(1)
    return prof[r]                                    # (D,D) coloured amplitude template


@torch.no_grad()
def pose_error(net, dn, imode, ft, ctf, Rgt, ref_ft, grid, dev, tchunk=2048, pchunk=256):
    embs = []
    for s in range(0, grid.shape[0], tchunk):
        t = render_templates(ref_ft, grid[s:s + tchunk], centered=True).to(dev)
        embs.append(net.encode_templates(t))
    temb = torch.cat(embs, 0); del embs
    img = torch.fft.ifft2(ft.to(dev)).real
    N = img.shape[0]
    Rp = torch.empty(N, 3, 3, device=dev)
    for s in range(0, N, pchunk):
        e = slice(s, min(s + pchunk, N))
        x = make_input(img[e], ctf[e].to(dev), imode, denoiser=dn)
        lg = net.logits(net.encode_images(x), temb)
        Rp[e] = grid[lg.argmax(1)]
    return geodesic_deg(Rp, Rgt.to(dev)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="10409")
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n_ref", type=int, default=20000)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=osp.join(ROOT, "data/noise_sweep_denoiser.json"))
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. GPU-only by project policy.")
    dev = torch.device("cuda")
    pdir = osp.join(a.cesped_root, a.target)
    sc = CV.load_real_particles(osp.join(pdir, "particles_0.star"), pdir, a.D,
                                n=a.n, seed=a.seed, device="cpu")
    ref = CV.load_real_particles(osp.join(pdir, "particles_1.star"), pdir, a.D,
                                 n=a.n_ref, seed=a.seed + 101, device="cpu")
    grid = so3_grid_rotmats(a.hp_order).to(dev)
    v = centered_backproject(ref["img_ft"].to(dev), ref["R"].to(dev),
                             ref["ctf"].to(dev), a.D, a.recon_snr, dev)
    ref_ft = torch.fft.fftn(v.real if torch.is_complex(v) else v)
    print(f"D={a.D}  scoring {sc['img_ft'].shape[0]} particles, reference from "
          f"{ref['img_ft'].shape[0]} of the other half", flush=True)

    amp = shell_amplitude(sc["img_ft"])               # (D,D) coloured template
    rng = np.random.default_rng(a.seed + 7)
    stacks = {}
    for b in a.betas:
        if b == 0.0:
            stacks[b] = sc["img_ft"]; continue
        sh = tuple(sc["img_ft"].shape)
        re = torch.from_numpy(rng.normal(0, 1, sh)).float()
        im = torch.from_numpy(rng.normal(0, 1, sh)).float()
        stacks[b] = sc["img_ft"] + (b / np.sqrt(2)) * amp * torch.complex(re, im)

    out = {"target": a.target, "D": a.D, "n": int(sc["img_ft"].shape[0]),
           "betas": a.betas, "arms": {}}
    for name, ck in ARMS:
        if not osp.isfile(osp.join(ROOT, ck)):
            raise SystemExit(f"FATAL: {name} checkpoint not found at {osp.join(ROOT, ck)}\n"
                             "  Run scripts/download_weights.py first.")
        net, dn, imode, step, dD = load_arm(ck, dev)
        if dn is not None and dD != a.D:
            raise SystemExit(f"FATAL: denoiser noise model is D={dD} but running at D={a.D}. "
                             "The shell profile would not match what it was trained against.")
        rec = {"ckpt": ck, "input_mode": imode, "step": step, "levels": {}}
        for b in a.betas:
            e = pose_error(net, dn, imode, stacks[b], sc["ctf"], sc["R"], ref_ft, grid, dev)
            rec["levels"][str(b)] = {"median": float(np.median(e)),
                                     "lt15": float(np.mean(e < 15)),
                                     "lt30": float(np.mean(e < 30))}
            print(f"  {name:<22} beta={b:<4} median {np.median(e):7.2f} deg   "
                  f"<15 {np.mean(e<15):.4f}", flush=True)
        out["arms"][name] = rec
        del net, dn; torch.cuda.empty_cache()

    if len(out["arms"]) == 2:
        (n1, r1), (n2, r2) = list(out["arms"].items())
        print(f"\n{'beta':>6}{'  3-ch <15':>12}{'  2-ch <15':>12}{'  gap':>9}")
        for b in a.betas:
            g1 = r1["levels"][str(b)]["lt15"]; g2 = r2["levels"][str(b)]["lt15"]
            print(f"{b:>6}{g1:>12.4f}{g2:>12.4f}{g1-g2:>+9.4f}")
        print("\n(3-channel arm has 650k FEWER training steps; a positive gap is conservative)")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

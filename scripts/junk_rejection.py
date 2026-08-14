#!/usr/bin/env python
"""Reject junk particles using the pose confidence, scored as AUROC.

    python scripts/junk_rejection.py --target 10409 --n 2000 --out junk.json

CONFIDENCE is the normalised negative entropy of the pose posterior,
`conf = 1 + sum p log p / log M`, which the refinement stage already computes -- so this
measures the shipped quantity rather than one invented for the test. A particle whose
posterior is spread over the grid scores near 0.

WHAT COUNTS AS JUNK. Curated benchmark particles contain none, so junk is constructed, and
the construction is what the test means:

  phase_scramble  randomised Fourier phases at the EXACT measured amplitude spectrum. The
                  strongest control: identical power in every shell, so only structure
                  distinguishes it, and a variance threshold cannot pass this test.
  pure_noise      amplitudes redrawn from the mean shell profile, phases random.
  shifted         a real particle translated 25-45% of the box off centre -- a bad pick
                  rather than a bad image, which is the failure mode that populates real
                  datasets.

The reference is built from one half-set and the scored particles come from the other, so the
confidence cannot be reading back its own map. Both the 2- and 3-channel models are run
through an identical protocol.
"""
from __future__ import annotations
import argparse, json, os.path as osp, sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from archer import conventions as CV                                              # noqa: E402
from archer.slicing import centered_backproject                     # noqa: E402
from archer.model import make_input, render_templates                        # noqa: E402
from archer.so3_grid import so3_grid_rotmats                                 # noqa: E402

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402
from noise_sweep_denoiser import load_arm                             # noqa: E402



def auroc(pos, neg):
    """P(conf(real) > conf(junk)), ties at half. 0.5 = no separation, 1.0 = perfect."""
    a = np.concatenate([pos, neg]); order = np.argsort(a, kind="mergesort"); sa = a[order]
    r = np.empty(len(a), float); i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n1 = len(pos)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def make_junk(ft, kind, rng, D):
    x = ft.clone()
    if kind == "phase_scramble":
        ph = torch.from_numpy(rng.uniform(-np.pi, np.pi, tuple(x.shape))).float()
        return torch.polar(x.abs().float(), ph).to(x.dtype)
    if kind == "pure_noise":
        amp = x.abs().float().mean(0, keepdim=True).expand(x.shape[0], -1, -1)
        ray = torch.from_numpy(rng.rayleigh(1.0, tuple(x.shape))).float() / np.sqrt(np.pi / 2)
        ph = torch.from_numpy(rng.uniform(-np.pi, np.pi, tuple(x.shape))).float()
        return torch.polar(amp * ray, ph).to(x.dtype)
    if kind == "shifted":
        fy = torch.fft.fftfreq(D).view(-1, 1); fx = torch.fft.fftfreq(D).view(1, -1)
        out = torch.empty_like(x)
        for i in range(x.shape[0]):
            dy, dx = rng.uniform(0.25 * D, 0.45 * D, 2) * rng.choice([-1, 1], 2)
            out[i] = x[i] * torch.exp(-2j * np.pi * (fy * dy + fx * dx)).to(x.dtype)
        return out
    raise ValueError(kind)


@torch.no_grad()
def confidence(net, dn, imode, ft, ctf, ref_ft, grid, device, tchunk=2048, pchunk=256):
    embs = []
    for s in range(0, grid.shape[0], tchunk):
        t = render_templates(ref_ft, grid[s:s + tchunk], centered=True).to(device)
        embs.append(net.encode_templates(t))
    temb = torch.cat(embs, 0); del embs
    img = torch.fft.ifft2(ft.to(device)).real
    logM = float(np.log(grid.shape[0]))
    out = torch.empty(img.shape[0], device=device)
    for s in range(0, img.shape[0], pchunk):
        e = slice(s, min(s + pchunk, img.shape[0]))
        u = net.encode_images(make_input(img[e], ctf[e].to(device), imode, denoiser=dn))
        p = torch.softmax(net.logits(u, temb), dim=1)
        out[e] = 1.0 + (p * torch.log(p.clamp_min(1e-12))).sum(1) / logM
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="10409")
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n_ref", type=int, default=20000)
    # D=64, not 128: the 3-channel arm's denoiser carries a D=64 noise model
    # (data/noise_model_D64.pt) and its shell profile would not match at any other box.
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="weights/archer_base_2M.pt",
                   help="the reported 2-channel model")
    ap.add_argument("--ckpt_diff", default="weights/archer_base_diffusion.pt",
                   help="the 3-channel ablation; pass '' to score only the reported model")
    ap.add_argument("--out", default=osp.join(ROOT, "data/junk_rejection.json"))
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. GPU-only by project policy.")
    dev = torch.device("cuda")
    pdir = osp.join(a.cesped_root, a.target)

    # Reference from half 1, particles from half 0: the reference must not be built from the
    # particles being scored, or the confidence is measuring memorisation of its own map.
    score = CV.load_real_particles(osp.join(pdir, "particles_0.star"), pdir, a.D,
                                   n=a.n, seed=a.seed, device="cpu")
    ref = CV.load_real_particles(osp.join(pdir, "particles_1.star"), pdir, a.D,
                                 n=a.n_ref, seed=a.seed + 101, device="cpu")
    grid = so3_grid_rotmats(a.hp_order).to(dev)
    v = centered_backproject(ref["img_ft"].to(dev), ref["R"].to(dev),
                             ref["ctf"].to(dev), a.D, a.recon_snr, dev)
    ref_ft = torch.fft.fftn(v.real if torch.is_complex(v) else v)
    print(f"reference built from {ref['img_ft'].shape[0]} particles of half 1", flush=True)

    kinds = ("phase_scramble", "pure_noise", "shifted")
    junk = {k: make_junk(score["img_ft"], k, np.random.default_rng(a.seed + 7), a.D)
            for k in kinds}
    out = {"target": a.target, "n": int(score["img_ft"].shape[0]), "arms": {}}

    for name, ck in (("3-channel (denoiser)", a.ckpt_diff),
                     ("2-channel (reported)", a.ckpt)):
        if not ck:
            continue
        p = ck if osp.isabs(ck) else osp.join(ROOT, ck)
        if not osp.isfile(p):
            raise SystemExit(
                f"FATAL: {name} checkpoint not found at {p}\n"
                "  Run scripts/download_weights.py, or pass --ckpt / --ckpt_diff.")
        ck = p
        net, dn, imode, step, dD = load_arm(ck, dev)
        if dn is not None and dD != a.D:
            raise SystemExit(f"FATAL: denoiser noise model is D={dD} but running at D={a.D}.")
        real = confidence(net, dn, imode, score["img_ft"], score["ctf"], ref_ft, grid, dev)
        rec = {"ckpt": ck, "input_mode": imode, "step": step,
               "real_median": float(np.median(real))}
        for k in kinds:
            cj = confidence(net, dn, imode, junk[k], score["ctf"], ref_ft, grid, dev)
            rec[k] = {"junk_median": float(np.median(cj)), "auroc": auroc(real, cj)}
            print(f"  {name:<22} {k:<15} AUROC {rec[k]['auroc']:.4f}"
                  f"   real {np.median(real):.4f}  junk {np.median(cj):.4f}", flush=True)
        out["arms"][name] = rec
        del net; torch.cuda.empty_cache()

    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Time amortised learned scoring against exhaustive analytic scoring.

    python scripts/benchmark_throughput.py --out throughput.json

The asymmetry is structural:

  analytic  every particle is correlated against every candidate template in the Fourier
            domain, per shell: O(N x M x P) complex work with P = D^2. The template bank
            cannot be compressed, because the scorer needs raw coefficients to normalise
            within each shell.
  learned   templates are embedded ONCE per volume into d = 512 real dimensions, each particle
            is embedded once, and scoring is a single (N x d) x (d x M) real matmul.

Reported per stage -- template preparation (paid once per volume) and per-particle scoring
(paid N times) -- so the amortisation is visible rather than hidden in a total.

BOTH PATHS MUST RUN ON THE SAME DEVICE. Slicing analytic templates on the CPU while the
learned path slices on the GPU measures device placement, not method, and inverts the result.
Timings use CUDA synchronisation and a warm-up pass; without those a GPU benchmark measures
queueing.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys
import time

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.slicing import centered_slice_batch  # noqa: E402
from archer.episodes import list_structures, load_volume, split_structures  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.so3_grid import so3_grid_rotmats  # noqa: E402


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timeit(fn, repeats=3):
    fn()                                    # warm-up: kernel autotuning, allocator, cudnn
    _sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_particles", type=int, default=4096)
    ap.add_argument("--max_shell", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from scipy.spatial.transform import Rotation as Rot
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    targs = st["args"]
    grid = so3_grid_rotmats(targs["hp_order"]).to(dev)
    M = grid.shape[0]
    imode = targs.get("input_mode", "raw_flip")
    model = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev)
    model.load_state_dict(st["model"]); model.eval()
    centered = not targs.get("uncentered", False)

    _, held = split_structures(list_structures(), targs["n_heldout"], seed=targs["seed"])
    vol_ft, vox = load_volume(held[0])
    vol_ft = vol_ft.to(dev)
    D = vol_ft.shape[-1]
    N = a.n_particles
    P = D * D

    obs = torch.randn(N, D, D, device=dev)
    ctf = torch.randn(N, D, D, device=dev).sign()
    y_ft = torch.fft.fft2(obs)
    f = torch.fft.fftfreq(D, device=dev) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    sidx = torch.sqrt(fx ** 2 + fy ** 2).round().long().reshape(-1)

    # ---------------- learned: templates once, then a dot product per particle ----------------
    @torch.no_grad()
    def learned_templates():
        embs = []
        for s in range(0, M, 2048):
            t = render_templates(vol_ft, grid[s:s + 2048], centered=centered).to(dev)
            embs.append(model.encode_templates(t))
        return torch.cat(embs, 0)

    t_tmpl_learned = timeit(learned_templates)
    temb = learned_templates()
    d = temb.shape[1]

    @torch.no_grad()
    def learned_score():
        for s in range(0, N, 512):
            e = model.encode_images(make_input(obs[s:s + 512], ctf[s:s + 512], imode))
            model.logits(e, temb)

    t_score_learned = timeit(learned_score)

    # ---------------- analytic: raw Fourier templates, per-shell correlation -----------------
    @torch.no_grad()
    def analytic_templates():
        # BOTH paths must slice on the SAME device. A first version of this benchmark forced
        # the analytic path onto the CPU (`vol_ft.cpu()`, copied from a memory-constrained
        # script) while the learned path sliced on the GPU, and reported a 13.69x "speedup"
        # that was pure device placement. The learned path's ONLY extra step over this one is
        # the template encoder, so that is what the comparison must isolate.
        tm = []
        for s in range(0, M, 1024):
            tm.append(centered_slice_batch(vol_ft, grid[s:s + 1024], D))
        return torch.cat(tm, 0)

    t_tmpl_analytic = timeit(analytic_templates)
    tmpl = analytic_templates().reshape(M, -1)

    @torch.no_grad()
    def analytic_score():
        for k in range(1, a.max_shell + 1):
            m = sidx == k
            if m.sum() < 4:
                continue
            t = tmpl[:, m]
            tn = t.abs().pow(2).sum(1).sqrt().clamp_min(1e-20)
            for s in range(0, N, 512):
                yk = (y_ft[s:s + 512].reshape(-1, P)[:, m]
                      * ctf[s:s + 512].reshape(-1, P)[:, m].to(torch.complex64))
                yn = yk.abs().pow(2).sum(1).sqrt().clamp_min(1e-20)
                num = (yk.real @ t.real.T) + (yk.imag @ t.imag.T)
                _ = num / (yn[:, None] * tn[None, :])

    t_score_analytic = timeit(analytic_score)

    out = {"n_particles": N, "n_candidates": M, "D": D, "embed_dim": d,
           "template_prep_s": {"learned": t_tmpl_learned, "analytic": t_tmpl_analytic},
           "scoring_s": {"learned": t_score_learned, "analytic": t_score_analytic},
           "total_s": {"learned": t_tmpl_learned + t_score_learned,
                       "analytic": t_tmpl_analytic + t_score_analytic}}
    json.dump(out, open(a.out, "w"), indent=2)

    print(f"\nD={D}  candidates={M}  particles={N}  embed_dim={d}", flush=True)
    print(f"{'stage':<34}{'learned':>12}{'analytic':>12}{'speedup':>10}", flush=True)
    for nm, key in (("template prep (once per volume)", "template_prep_s"),
                    ("scoring (per particle set)", "scoring_s"),
                    ("TOTAL", "total_s")):
        L, A = out[key]["learned"], out[key]["analytic"]
        print(f"{nm:<34}{L:>11.3f}s{A:>11.3f}s{A / max(L, 1e-9):>9.2f}x", flush=True)
    print(f"\nper-particle scoring: learned {1e6 * t_score_learned / N:.1f} us, "
          f"analytic {1e6 * t_score_analytic / N:.1f} us", flush=True)
    print(f"scoring speedup is the amortised claim: {t_score_analytic / max(t_score_learned,1e-9):.2f}x"
          f"  (theoretical P/d = {P / d:.0f}x)", flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Measure where the learned scorer beats the analytic matched filter, as a function of scale.

    python scripts/benchmark_amortization.py --out amortization.json

THE COST MODEL. Both methods pay a once-per-reference template cost that amortises over
particles, and a per-particle-per-candidate cost that does not:

    learned    one CNN encode per particle, then a 512-dim dot product per candidate
    analytic   a P_shell-dimensional COMPLEX correlation per candidate (~2 P_shell mults)

So the learned per-candidate cost is CONSTANT in box size while the analytic one grows with
it, and the learned method carries a fixed per-particle encoder overhead the analytic one does
not. That predicts a crossover in both variables -- the learned method wins at many candidates
and large boxes, loses at few candidates and small boxes. This sweeps both rather than quoting
a single operating point, which cannot settle a scaling claim in either direction.

Timing only. A speed advantage at equal accuracy is a method contribution; a speed advantage
at worse accuracy is a much weaker statement, and the two should not be blurred together.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys
import time

import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.slicing import centered_slice_batch  # noqa: E402
from archer.episodes import list_structures, load_volume, split_structures  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.so3_grid import so3_grid_rotmats  # noqa: E402


def timeit(fn, repeats=3, warmup=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_particles", type=int, default=2048)
    ap.add_argument("--max_shell", type=int, default=16)
    ap.add_argument("--hp_orders", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. This is GPU-only by project policy.")
    dev = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    model = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev)
    model.load_state_dict(st["model"]); model.eval()
    centered = not targs.get("uncentered", False)

    _, held = split_structures(list_structures(), targs["n_heldout"], seed=targs["seed"])
    vol_ft, _ = load_volume(held[0])
    vol_ft = vol_ft.to(dev)
    D = vol_ft.shape[-1]
    N, P = a.n_particles, D * D

    obs = torch.randn(N, D, D, device=dev)
    ctf = torch.randn(N, D, D, device=dev).sign()
    y_ft = torch.fft.fft2(obs)
    f = torch.fft.fftfreq(D, device=dev) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    sidx = torch.sqrt(fx ** 2 + fy ** 2).round().long().reshape(-1)
    inband = ((sidx >= 1) & (sidx <= a.max_shell))
    n_band = int(inband.sum())

    print(f"D={D}  N={N}  in-band Fourier pixels {n_band} (shells 1-{a.max_shell})")
    print(f"per-candidate arithmetic: learned 512 real mults, "
          f"analytic ~{2*n_band} -- ratio {2*n_band/512:.2f}x in the learned method's favour\n")

    # The image encode is paid ONCE per particle regardless of how many candidates are scored,
    # so it is timed separately: folding it into the per-candidate cost is what makes a
    # single-operating-point benchmark look like a scaling result.
    @torch.no_grad()
    def encode_images():
        for s in range(0, N, 512):
            model.encode_images(make_input(obs[s:s + 512], ctf[s:s + 512], imode))

    t_enc = timeit(encode_images)
    emb = torch.cat([model.encode_images(make_input(obs[s:s + 512], ctf[s:s + 512], imode))
                     for s in range(0, N, 512)], 0).detach()
    print(f"learned image encode, once per particle: {t_enc:.4f} s "
          f"({1e6*t_enc/N:.2f} us/particle)  <- the fixed overhead the analytic path avoids\n")

    rows, out = [], {"D": D, "N": N, "n_band": n_band, "t_image_encode_s": t_enc,
                     "ckpt": a.ckpt, "orders": {}}
    print(f"{'grid':>6} {'M':>7} | {'learned prep':>13} {'analytic prep':>14} | "
          f"{'learn score':>12} {'anlyt score':>12} | {'total L':>9} {'total A':>9} {'ratio':>7}")
    print("-" * 104)

    for order in a.hp_orders:
        grid = so3_grid_rotmats(order).to(dev)
        M = grid.shape[0]

        @torch.no_grad()
        def learned_templates():
            return torch.cat([model.encode_templates(
                render_templates(vol_ft, grid[s:s + 2048], centered=centered).to(dev))
                for s in range(0, M, 2048)], 0)

        t_prep_l = timeit(learned_templates, repeats=2)
        temb = learned_templates()

        @torch.no_grad()
        def learned_score():
            for s in range(0, N, 512):
                model.logits(emb[s:s + 512], temb)

        t_score_l = timeit(learned_score)

        @torch.no_grad()
        def analytic_templates():
            return torch.cat([centered_slice_batch(vol_ft, grid[s:s + 1024], D)
                              for s in range(0, M, 1024)], 0)

        t_prep_a = timeit(analytic_templates, repeats=2)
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

        t_score_a = timeit(analytic_score)
        del tmpl, temb
        torch.cuda.empty_cache()

        # The learned total must include the image encode: it is a real cost of the method, and
        # omitting it is exactly the kind of accounting that produced the 8.19x artifact.
        tot_l, tot_a = t_prep_l + t_enc + t_score_l, t_prep_a + t_score_a
        print(f"{'hp'+str(order):>6} {M:>7} | {t_prep_l:>12.4f}s {t_prep_a:>13.4f}s | "
              f"{t_score_l:>11.4f}s {t_score_a:>11.4f}s | {tot_l:>8.4f}s {tot_a:>8.4f}s "
              f"{tot_a/tot_l:>6.2f}x")
        out["orders"][f"hp{order}"] = {
            "M": M, "prep_learned_s": t_prep_l, "prep_analytic_s": t_prep_a,
            "score_learned_s": t_score_l, "score_analytic_s": t_score_a,
            "total_learned_s": tot_l, "total_analytic_s": tot_a, "ratio_A_over_L": tot_a / tot_l}
        rows.append((M, t_score_l, t_score_a))

    print("-" * 104)
    print("ratio > 1 means the LEARNED path is faster. Both totals amortise one reference over")
    print(f"all {N} particles, and the learned total includes its per-particle image encode.\n")

    # THE COMPARISON THAT MATTERS IS IN N, NOT M, and conflating the two is what made an earlier
    # version of this analysis contradict its own table -- it derived a "crossover at M = 12,608"
    # from the SCORING terms alone and then printed a measured 0.37x at M = 36,864. The reason is
    # in the table: at hp3 the learned path scores 29x faster (0.0040 s vs 0.1148 s) but prepares
    # its templates 3.4x slower (1.2822 s vs 0.3815 s), and at N = 2048 the prep dominates both
    # totals. Template prep is paid ONCE PER REFERENCE and scoring is paid per particle, so the
    # question is not "which grid" but "how many particles before the amortised prep is repaid".
    print(f"{'grid':>6} {'per-particle L':>15} {'per-particle A':>15} {'break-even N':>14}")
    print("-" * 54)
    for o, r in out["orders"].items():
        pp_l = (t_enc + r["score_learned_s"]) / N          # encode + dot products, per particle
        pp_a = r["score_analytic_s"] / N                    # correlation, per particle
        r["per_particle_learned_s"], r["per_particle_analytic_s"] = pp_l, pp_a
        if pp_a > pp_l:
            nstar = (r["prep_learned_s"] - r["prep_analytic_s"]) / (pp_a - pp_l)
            r["breakeven_N"] = float(nstar)
            note = f"{nstar:>13,.0f}"
        else:
            r["breakeven_N"] = None
            note = "        never"
        print(f"{o:>6} {1e6*pp_l:>13.2f}us {1e6*pp_a:>13.2f}us {note}")

    print("-" * 54)
    win = {o: r for o, r in out["orders"].items() if r.get("breakeven_N")}
    if win:
        print("The learned scorer is faster per particle ONLY on the grids listed with a finite")
        print("break-even, and only on datasets larger than it. Below that N the once-per-")
        print("reference template encode is not yet repaid and the analytic path wins outright.")
        for o, r in win.items():
            print(f"  {o}: M={r['M']:,}, break-even at {r['breakeven_N']:,.0f} particles "
                  f"per reference")
        print("\nThis is a NARROWER claim than the one the broken benchmark supported. It holds")
        print("only at a fine grid and a large dataset; on coarse grids the analytic path is")
        print("cheaper both to prepare and to run, so no dataset size rescues it there.")
    else:
        print("NO REGIME WINS: on every grid measured, the analytic path is cheaper per particle")
        print("as well as cheaper to prepare, so no dataset size makes the learned scorer faster.")
        print(f"The amortisation claim does not survive at D={D} and must not be made.")
    print("\nBreak-even N is EXTRAPOLATED from a single N (both paths are batched matmuls and so")
    print(f"linear in N), measured here at N={N}. It is a projection, not a measurement, and")
    print("should be stated as such.")

    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwritten: {a.out}", flush=True)


if __name__ == "__main__":
    main()

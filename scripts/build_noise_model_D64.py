#!/usr/bin/env python
"""Build the D=64 noise PSD by resampling the native-box corner estimate.

    python scripts/build_noise_model_D64.py --psd data/noise_psd.pt --out data/noise_model_D64.pt

MEASURE NATIVELY, THEN RESAMPLE -- do not measure at D=64 directly. Two problems compound at
the small box:

  * The full-box estimator's low shells are signal-contaminated. At the native 136 box that
    contamination sits below ~0.08 cyc/px, a small slice of the axis; after cropping to D=64
    the retained axis is 47% as long, so the same band occupies roughly its lowest third --
    including the shell the profile is normalised by.
  * The corner estimator degrades at D=64 because the patch shrinks to 16 px, where the Hann
    window dominates.

Both degrading together is what drives the D=64 cross-check ratio to 0.609 instead of near
1.0; it is an artefact, not a spectral feature. At the native box neither problem applies (the
corner patch is 34 px of pure solvent). Fourier cropping leaves native coefficients unchanged,
so D=64 shell k is exactly native frequency k/136 and the native estimate resamples directly.

The model is radially symmetric because the measured angular anisotropy is 0.0117 (median over
shells), i.e. negligible -- measured, not assumed.
"""
import argparse
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native_bank", required=True,
                    help="real_noise_psd.pt measured WITHOUT --fourier_crop")
    ap.add_argument("--d_out", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bank = torch.load(args.native_bank, map_location="cpu", weights_only=False)
    native_box = int(bank["box"])
    cp = int(bank["corner_patch"])
    prof_c = bank["radial_corner"].numpy().astype(np.float64)
    aniso = bank["anisotropy_full"].numpy()

    d = args.d_out
    assert d <= native_box

    # frequency axes, all in cycles per NATIVE pixel
    f_corner = np.arange(len(prof_c)) / cp
    f_target = np.arange(d // 2 + 1) / native_box

    if f_target.max() > f_corner.max():
        raise SystemExit(
            f"corner estimate only reaches {f_corner.max():.3f} cyc/px but D={d} needs "
            f"{f_target.max():.3f}; use a larger --corner_frac when measuring")

    prof_d = np.interp(f_target, f_corner, prof_c)

    # radially-symmetric 2D PSD on the fftshifted D x D grid
    yy, xx = np.mgrid[0:d, 0:d]
    r = np.sqrt((yy - d // 2) ** 2 + (xx - d // 2) ** 2)
    rk = np.clip(r, 0, d // 2)
    psd2d = np.interp(rk, np.arange(d // 2 + 1), prof_d)
    psd2d = psd2d / psd2d.mean()

    print("=" * 72)
    print("D=%d NOISE MODEL from native corner estimate" % d)
    print("=" * 72)
    print(f"  native box {native_box}, corner patch {cp}")
    print(f"  D={d} covers native frequency 0 -> {f_target.max():.4f} cyc/px "
          f"({f_target.max()/0.5:.0%} of native Nyquist)")
    print(f"  measured angular anisotropy (native, median over shells): "
          f"{np.nanmedian(aniso):.4f} -> radial model is adequate")
    body = prof_d[1:]
    print(f"  radial power max/min over the retained band = "
          f"{body.max()/body.min():.2f}x ({10*np.log10(body.max()/body.min()):.1f} dB)")
    print(f"  argmin at D={d} shell {int(np.argmin(body))+1}, "
          f"argmax at shell {int(np.argmax(body))+1}")
    print("  -> white noise would be wrong by this factor across the band.")

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    torch.save({
        "psd2d_full": torch.from_numpy(psd2d).float(),   # key name kept for RealNoiseGenerator
        "radial_full": torch.from_numpy(prof_d).float(),
        "box": d,
        "provenance": "native corner-patch estimate resampled to D=%d" % d,
        "native_box": native_box, "corner_patch": cp,
        "source_bank": args.native_bank,
    }, args.out)
    print(f"\nwritten: {args.out}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(f_corner, prof_c, "o-", ms=3, label=f"corner @ native {native_box}")
    ax[0].semilogy(f_target, prof_d, "s--", ms=3, label=f"resampled to D={d}")
    ax[0].axvline(f_target.max(), color="crimson", ls=":", label=f"D={d} Nyquist")
    ax[0].set_xlabel("frequency (cycles / native px)"); ax[0].set_ylabel("noise power")
    ax[0].set_title("noise radial profile"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    im = ax[1].imshow(np.log10(psd2d), cmap="magma")
    ax[1].set_title(f"log10 PSD used for generation (D={d})")
    ax[1].set_xticks([]); ax[1].set_yticks([]); plt.colorbar(im, ax=ax[1], fraction=.046)
    fig.tight_layout()
    figp = osp.splitext(args.out)[0] + ".png"
    fig.savefig(figp, dpi=140)
    print(f"figure: {figp}")


if __name__ == "__main__":
    main()

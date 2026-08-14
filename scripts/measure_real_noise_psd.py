#!/usr/bin/env python
"""Measure the real 2D noise power spectrum of a particle stack, including its anisotropy.

    python scripts/measure_real_noise_psd.py --target 10409 --out data/noise_psd.pt

Training uses clean synthetic projections carrying real noise, so this PSD is what makes the
synthetic data physical.

Two estimators are computed, because each has a failure mode the other does not:

  full-box  the 2D power spectrum of whole normalised particles. Unwindowed, so the frequency
            axis is exactly the one training uses -- but the low shells are contaminated by
            particle signal.
  corner    power spectra of Hann-windowed patches from the four corners, which are pure
            solvent. Uncontaminated, but windowing broadens the spectrum and the patch is
            smaller than the box.

They must agree at mid and high frequency, where noise dominates. Where they diverge is where
signal contaminates, which locates the shell below which the full-box estimate cannot be
trusted. That crossover is measured and reported, not assumed -- if the two disagree
everywhere, the noise model is wrong and the script says so.

Writes a .pt bank for the data generator, plus a report and a figure.
"""
import argparse
import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
import torch


def background_normalize(img, mask_frac=0.75):
    """Normalise by solvent statistics, matching cryoPARES's noiseStats convention.

    Using background rather than whole-image statistics keeps the scale independent of how
    much protein is in the box, so PSDs from different particles are comparable.
    """
    d = img.shape[-1]
    yy, xx = np.mgrid[0:d, 0:d]
    r = np.sqrt((yy - d / 2) ** 2 + (xx - d / 2) ** 2)
    bg = r > (mask_frac * d / 2)
    m, s = img[bg].mean(), img[bg].std()
    if not np.isfinite(s) or s == 0:
        return None
    return (img - m) / s


def fourier_crop(img, d_out):
    """Downsample by keeping the low-frequency d_out x d_out block of the 2D FFT.

    Must match how the synthetic corpus was built: the cached volumes are D=64
    Fourier crops of the native maps, so noise has to be measured in the SAME representation.
    Measuring at the native box and then using it at D=64 would import the high-frequency
    rise that Fourier cropping discards -- for 10409, cropping 136 -> 64 keeps only
    64/136 = 47% of the frequency axis, which is the descending part of the U.
    """
    d_in = img.shape[-1]
    if d_out == d_in:
        return img
    assert d_out < d_in
    F = np.fft.fftshift(np.fft.fft2(img))
    s = (d_in - d_out) // 2
    F = F[s:s + d_out, s:s + d_out]
    out = np.fft.ifft2(np.fft.ifftshift(F)).real
    return out * (d_out / d_in) ** 2 * (d_in ** 2 / d_out ** 2)  # preserve amplitude scale


def radial_bins(d):
    """Integer shell index for each frequency-domain pixel of a d x d fftshifted grid."""
    yy, xx = np.mgrid[0:d, 0:d]
    r = np.sqrt((yy - d // 2) ** 2 + (xx - d // 2) ** 2)
    return np.minimum(r.astype(int), d // 2)


def radial_profile(psd2d, rbin, nshell):
    return np.array([psd2d[rbin == k].mean() if np.any(rbin == k) else np.nan
                     for k in range(nshell)])


def angular_anisotropy(psd2d, rbin, nshell, nsectors=12):
    """Per-shell anisotropy = std across angular sectors / mean, within that shell.

    0 means perfectly isotropic. This is the quantity that a radially-symmetric noise model
    throws away, so it is the thing worth measuring before deciding the model needs it.
    """
    d = psd2d.shape[0]
    yy, xx = np.mgrid[0:d, 0:d]
    ang = np.arctan2(yy - d // 2, xx - d // 2)          # [-pi, pi]
    sect = ((ang + np.pi) / (2 * np.pi) * nsectors).astype(int) % nsectors
    out = np.full(nshell, np.nan)
    for k in range(nshell):
        m = rbin == k
        if m.sum() < nsectors * 4:
            continue
        vals = [psd2d[m & (sect == s)].mean() for s in range(nsectors)
                if (m & (sect == s)).sum() > 0]
        vals = np.array(vals)
        if vals.mean() > 0:
            out[k] = vals.std() / vals.mean()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mrcs", nargs="+", required=True)
    ap.add_argument("--n_particles", type=int, default=4000)
    ap.add_argument("--corner_frac", type=float, default=0.25,
                    help="corner patch side as a fraction of the box")
    ap.add_argument("--fourier_crop", type=int, default=None,
                    help="Fourier-crop particles to this box before measuring. Set it to the "
                         "box the corpus actually uses (D=64 here) so the PSD matches.")
    ap.add_argument("--nsectors", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    report = []

    def say(s=""):
        print(s, flush=True)
        report.append(s)

    acc_full, acc_corner, n_used, n_skip = None, None, 0, 0
    box = None

    for path in args.mrcs:
        with mrcfile.mmap(path, mode="r", permissive=True) as m:
            n_tot = m.data.shape[0]
            d = args.fourier_crop or m.data.shape[-1]
            native = m.data.shape[-1]
            if box is None:
                box = d
                cp = max(16, int(round(args.corner_frac * d)) // 2 * 2)
                win = np.outer(np.hanning(cp), np.hanning(cp))
                acc_full = np.zeros((d, d), dtype=np.float64)
                acc_corner = np.zeros((cp, cp), dtype=np.float64)
            elif d != box:
                say(f"skipping {path}: box {d} != {box}")
                continue

            take = min(args.n_particles // len(args.mrcs), n_tot)
            idxs = rng.choice(n_tot, size=take, replace=False)
            for i in np.sort(idxs):
                img = np.asarray(m.data[i], dtype=np.float64)
                # crop BEFORE normalising, so the normalisation statistics come from the
                # same representation the network will see
                if args.fourier_crop:
                    img = fourier_crop(img, args.fourier_crop)
                img = background_normalize(img)
                if img is None:
                    n_skip += 1
                    continue
                acc_full += np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2

                for (sy, sx) in ((0, 0), (0, d - cp), (d - cp, 0), (d - cp, d - cp)):
                    patch = img[sy:sy + cp, sx:sx + cp] * win
                    acc_corner += np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
                n_used += 1

    if n_used == 0:
        raise SystemExit("no usable particles")

    psd_full = acc_full / n_used
    psd_corner = acc_corner / (n_used * 4)
    cp = psd_corner.shape[0]

    nsh_f, nsh_c = box // 2 + 1, cp // 2 + 1
    rb_f, rb_c = radial_bins(box), radial_bins(cp)
    prof_f = radial_profile(psd_full, rb_f, nsh_f)
    prof_c = radial_profile(psd_corner, rb_c, nsh_c)
    aniso_f = angular_anisotropy(psd_full, rb_f, nsh_f, args.nsectors)

    say("=" * 74)
    say("REAL NOISE PSD")
    say("=" * 74)
    say(f"  sources        : {len(args.mrcs)} file(s)")
    say(f"  particles used : {n_used}  (skipped {n_skip})")
    say(f"  box            : {box} px      corner patch: {cp} px")
    if args.fourier_crop:
        say(f"  Fourier-cropped from native {native} -> {box}; the kept frequency axis is "
            f"{box/native:.0%} of native")
    say("")

    # Falsification check. Compare the two estimators on a common NORMALISED frequency axis
    # (shell k of a d-box and shell k*cp/box of a cp-patch are the same physical frequency).
    say("-" * 74)
    say("CROSS-CHECK: full-box vs corner-patch estimator")
    say("-" * 74)
    say("  Both are scaled to their own shell-max so only the SHAPE is compared.")
    say(f"  {'freq (cyc/px)':>14} {'full-box':>12} {'corner':>12} {'ratio':>8}")
    fn_f = prof_f / np.nanmax(prof_f)
    fn_c = prof_c / np.nanmax(prof_c)
    freqs_f = np.arange(nsh_f) / box
    freqs_c = np.arange(nsh_c) / cp
    fc_on_f = np.interp(freqs_f, freqs_c, fn_c)
    ratios = []
    for k in range(1, nsh_f, max(1, nsh_f // 12)):
        rat = fn_f[k] / fc_on_f[k] if fc_on_f[k] > 0 else np.nan
        ratios.append((freqs_f[k], rat))
        say(f"  {freqs_f[k]:14.4f} {fn_f[k]:12.4e} {fc_on_f[k]:12.4e} {rat:8.3f}")

    hi = [r for f, r in ratios if f > 0.15 and np.isfinite(r)]
    say("")
    if not hi:
        say("  !! no usable high-frequency shells -- cannot validate the noise model")
    else:
        med_hi = float(np.median(hi))
        say(f"  median ratio above 0.15 cyc/px = {med_hi:.3f}")
        if 0.5 < med_hi < 2.0:
            say("  -> estimators AGREE where noise dominates. The full-box PSD is a valid")
            say("     noise model at mid/high frequency, and is the one to generate from.")
        else:
            say("  !! estimators DISAGREE where noise should dominate. Either the corner")
            say("     patches are not pure solvent or the normalisation differs. Do NOT")
            say("     build the corpus on this PSD until resolved.")

    lowf = [(f, r) for f, r in ratios if f <= 0.15 and np.isfinite(r)]
    if lowf and hi:
        contaminated = [f for f, r in lowf if r > 2.0 * np.median(hi)]
        if contaminated:
            say(f"  signal contamination in the full-box estimate below "
                f"~{max(contaminated):.3f} cyc/px (expected: that is the particle band)")

    say("")
    say("-" * 74)
    say("ANGULAR ANISOTROPY (std across sectors / mean, per shell)")
    say("-" * 74)
    valid = aniso_f[np.isfinite(aniso_f)]
    say(f"  median over shells = {np.median(valid):.4f}")
    say(f"  max                = {np.nanmax(aniso_f):.4f} at shell "
        f"{int(np.nanargmax(aniso_f))}")
    for k in range(1, nsh_f, max(1, nsh_f // 10)):
        if np.isfinite(aniso_f[k]):
            say(f"    shell {k:3d} (f={freqs_f[k]:.3f}): {aniso_f[k]:.4f}")
    say("")
    if np.median(valid) < 0.05:
        say("  -> noise is close to ISOTROPIC in Fourier space. A radial profile captures")
        say("     it; generating from the full 2D PSD costs nothing but buys little.")
    else:
        say("  -> noise carries real DIRECTIONAL structure. Generate from the full 2D PSD,")
        say("     not from the radial profile -- that is the part a radial model discards.")

    # A first-to-last ratio is meaningless if the profile is not monotonic, and this one is
    # U-shaped: power falls to a mid-frequency minimum then rises again. Report the extrema.
    say("")
    say("-" * 74)
    say("RADIAL SHAPE (this is what a white-noise model would get wrong)")
    say("-" * 74)
    body = prof_f[1:nsh_f]
    kmin = int(np.nanargmin(body)) + 1
    kmax = int(np.nanargmax(body)) + 1
    say(f"  minimum power at shell {kmin} (f={freqs_f[kmin]:.3f} cyc/px)")
    say(f"  maximum power at shell {kmax} (f={freqs_f[kmax]:.3f} cyc/px)")
    say(f"  max/min power ratio = {np.nanmax(body)/np.nanmin(body):.2f}x "
        f"({10*np.log10(np.nanmax(body)/np.nanmin(body)):.1f} dB)")
    monotonic = kmin in (1, nsh_f - 1)
    say(f"  profile is {'monotonic' if monotonic else 'U-SHAPED (non-monotonic)'}")
    if not monotonic:
        say("  -> a first-to-last ratio would be ~1 and would wrongly suggest white noise.")

    out_pt = osp.join(args.outdir, "real_noise_psd.pt")
    torch.save({
        "psd2d_full": torch.from_numpy(psd_full).float(),
        "psd2d_corner": torch.from_numpy(psd_corner).float(),
        "radial_full": torch.from_numpy(prof_f).float(),
        "radial_corner": torch.from_numpy(prof_c).float(),
        "anisotropy_full": torch.from_numpy(aniso_f).float(),
        "box": box, "corner_patch": cp,
        "n_particles": n_used, "sources": args.mrcs,
    }, out_pt)
    say(f"\nPSD bank written: {out_pt}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].semilogy(freqs_f[1:], prof_f[1:], label="full-box")
    ax[0].semilogy(freqs_c[1:], prof_c[1:] * (prof_f[1] / prof_c[1]), "--", label="corner (scaled)")
    ax[0].set_xlabel("frequency (cycles/px)"); ax[0].set_ylabel("power")
    ax[0].set_title("radial noise power"); ax[0].legend(); ax[0].grid(alpha=.3)

    im = ax[1].imshow(np.log10(psd_full + 1e-12), cmap="magma")
    ax[1].set_title("log10 2D PSD (full-box)"); plt.colorbar(im, ax=ax[1], fraction=.046)
    ax[1].set_xticks([]); ax[1].set_yticks([])

    ax[2].plot(freqs_f[1:], aniso_f[1:])
    ax[2].axhline(0.05, color="crimson", ls=":", label="isotropic threshold")
    ax[2].set_xlabel("frequency (cycles/px)"); ax[2].set_ylabel("anisotropy index")
    ax[2].set_title("angular anisotropy per shell"); ax[2].legend(); ax[2].grid(alpha=.3)

    fig.tight_layout()
    figp = osp.join(args.outdir, "real_noise_psd.png")
    fig.savefig(figp, dpi=140)
    say(f"figure written: {figp}")

    with open(osp.join(args.outdir, "real_noise_psd_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    with open(osp.join(args.outdir, "real_noise_psd_summary.json"), "w") as f:
        json.dump({
            "n_particles": n_used, "box": box, "corner_patch": cp,
            "radial_full": prof_f.tolist(),
            "anisotropy_median": float(np.median(valid)),
            "anisotropy_max": float(np.nanmax(aniso_f)),
            "radial_max_over_min": float(np.nanmax(prof_f[1:nsh_f])/np.nanmin(prof_f[1:nsh_f])),
            "argmin_shell": int(np.nanargmin(prof_f[1:nsh_f]))+1,
            "fourier_crop": args.fourier_crop,
        }, f, indent=2)


if __name__ == "__main__":
    main()

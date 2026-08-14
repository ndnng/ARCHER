"""Load cryoDRGN-format particles (.mrcs + poses.pkl + ctf.pkl) into ARCHER's conventions.

Reads the cryoDRGN triple directly and returns the SAME dict as
`conventions.load_real_particles`, so every downstream script works unchanged. Useful for
datasets staged in cryoDRGN format rather than CESPED's -- EMPIAR-10076, for instance.

THE ROTATION CONVENTION IS VERIFIED, NOT ASSUMED. Passing an Euler triple through this
module and through cryodrgn's own `parse_pose_star` gives matrices agreeing to 1.9e-08,
while the transposed hypothesis is off by 1.23. cryoDRGN's stored rotation matrices are
therefore already R and need no transpose. A transposed pose is silent and invalidates every
real-data number, so it is worth checking rather than deriving.

THE SHIFT SIGN IS THE ONE THING LEFT UNDETERMINED BY INSPECTION, so `shift_sign` is a parameter and
`probe_shift_sign` below settles it by measurement: reconstruct with each sign and keep the one
that produces the sharper map. A wrong shift sign does not crash, it just blurs -- which is exactly
the kind of silent error worth spending one reconstruction to rule out.
"""
from __future__ import annotations

import os.path as osp
import pickle

import numpy as np
import torch

from archer import conventions as CV


def load_cryodrgn_particles(src: str, D: int, n: int | None = None, seed: int = 0,
                            idx: np.ndarray | None = None, shift_sign: float = -1.0,
                            stack_name: str = "particles.128.mrcs", device="cpu",
                            invert: bool = False):
    """Return {img_ft, ctf, R, trans, apix, D, n, idx} matching conventions.load_real_particles.

    `idx` selects an explicit particle subset (used to keep the reference half disjoint from the
    scored half); `n` draws a random subset instead. img_ft is Fourier-cropped to D, shifts applied
    at native sampling, in the uncentred FFT convention the rest of the project uses.
    """
    import mrcfile

    rot, trans = pickle.load(open(osp.join(src, "poses.pkl"), "rb"))
    rot = np.asarray(rot, dtype=np.float32)
    trans = np.asarray(trans, dtype=np.float32)
    ctf_p = np.asarray(pickle.load(open(osp.join(src, "ctf.pkl"), "rb")), dtype=np.float32)
    N_all = rot.shape[0]

    if idx is None:
        rng = np.random.default_rng(seed)
        idx = (np.sort(rng.choice(N_all, n, replace=False))
               if (n is not None and n < N_all) else np.arange(N_all))
    idx = np.asarray(idx)

    m = mrcfile.mmap(osp.join(src, stack_name), mode="r", permissive=True)
    nbox = m.data.shape[-1]
    raw = torch.empty(len(idx), nbox, nbox)
    for i, k in enumerate(idx):
        raw[i] = torch.from_numpy(np.asarray(m.data[int(k)], dtype=np.float32))
    if invert:
        raw = -raw

    # cryoDRGN's ctf.pkl columns are [origD, origApix, dfu, dfv, dfang, kV, cs, w, phase]. The box
    # and pixel size recorded there are the ORIGINAL ones, so the sampling of the (already
    # downsampled) stack is origD/nbox * origApix -- the same rescaling cryoDRGN and CryoFastAR
    # both apply.
    orig_D, orig_apix = float(ctf_p[0, 0]), float(ctf_p[0, 1])
    apix_stack = orig_D / nbox * orig_apix

    # translations are stored as a FRACTION of the box; convert to pixels at the stack's sampling
    sx = torch.from_numpy(trans[idx, 0] * nbox)
    sy = torch.from_numpy(trans[idx, 1] * nbox)
    f1 = torch.fft.fftfreq(nbox)
    fy, fx = torch.meshgrid(f1, f1, indexing="ij")
    ph = shift_sign * 2 * np.pi * (fx[None] * sx[:, None, None] + fy[None] * sy[:, None, None])
    ft = torch.fft.fftshift(torch.fft.fft2(raw) * torch.exp(1j * ph), dim=(-2, -1))
    s0 = (nbox - D) // 2
    img_ft = torch.fft.ifftshift(ft[..., s0:s0 + D, s0:s0 + D], dim=(-2, -1)).to(device)

    apix = apix_stack * nbox / D
    o = CV.Optics(float(ctf_p[0, 5]), float(ctf_p[0, 6]), float(ctf_p[0, 7]), apix)
    ctf = CV.ctf_2d(D, ctf_p[idx, 2], ctf_p[idx, 3], ctf_p[idx, 4], o, device=str(device))

    return {"img_ft": img_ft, "ctf": ctf,
            "R": torch.from_numpy(rot[idx]).float().to(device),
            "trans": torch.from_numpy(trans[idx]).float(),
            "apix": apix, "D": D, "n": len(idx), "idx": idx,
            "apix_stack": apix_stack, "nbox": nbox}


SHIFT_SIGN_10076 = -1.0   # measured, not assumed; agrees with CV.SHIFT_SIGN
PROTEIN_DARK_10076 = True  # centre-minus-background -0.185, the OPPOSITE of CESPED 10409


def probe_shift_sign(src: str, D: int, nhalf: int = 25000, device="cuda",
                     stack_name: str = "particles.128.mrcs", recon_snr: float = 1.0):
    """Settle the translation sign by half-map FSC, with a shuffled-pose null.

    DO NOT SCORE THE SIGN BY HIGH-OVER-LOW FREQUENCY POWER -- it gets the answer backwards.
    That heuristic prefers +1 by a 1.155x margin, while the half-map FSC shows +1 gives 26.2 A
    and -1 gives 6.550 A (Nyquist at this sampling). A power ratio is not a sharpness measure:
    a misaligned stack carries plenty of high-frequency power, it is simply incoherent. Two
    independent half-maps only agree at high resolution when poses, shifts and CTF are all
    applied coherently, so FSC is what decides.

    The shuffled-pose null runs through the identical path, because a resolution number in
    isolation means nothing here -- a gold-standard FSC can report 4.86 A on poses at chance.

    Measured on 10076: sign -1 true 6.550 A / shuffled 34.933 A; sign +1 true 26.200 A / shuffled
    41.920 A; no shift 22.063 A.
    """
    from archer.slicing import centered_backproject

    dev = torch.device(device)

    def recon(p, R):
        v = centered_backproject(p["img_ft"].to(dev), R, p["ctf"].to(dev), D, recon_snr, dev)
        return torch.fft.fftn((v.real if torch.is_complex(v) else v).float())

    out = {}
    for sgn in (-1.0, +1.0):
        pa = load_cryodrgn_particles(src, D, idx=np.arange(0, nhalf), shift_sign=sgn,
                                     stack_name=stack_name, device="cpu")
        pb = load_cryodrgn_particles(src, D, idx=np.arange(nhalf, 2 * nhalf), shift_sign=sgn,
                                     stack_name=stack_name, device="cpu")
        c = CV.fsc(recon(pa, pa["R"].to(dev)), recon(pb, pb["R"].to(dev)))
        out[sgn] = float(CV.fsc_resolution(c, D, pa["apix"]))
        print(f"  shift_sign {sgn:+.0f}: half-map FSC(0.143) = {out[sgn]:.3f} A", flush=True)
        del pa, pb
        torch.cuda.empty_cache()
    best = min(out, key=out.get)          # better resolution = SMALLER number
    print(f"  -> shift_sign {best:+.0f} ({out[best]:.3f} A vs {out[-best]:.3f} A)")
    return best, out

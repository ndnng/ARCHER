"""The single source of truth for ARCHER's geometry, CTF and shift conventions.

Each of the four choices below is measured against an external reference rather than
assumed, and `python pipeline.py verify` re-checks all of them. They are collected
here so that there is exactly one place where each is made: a convention error is
silent in synthetic tests -- for a single pose the particle and the template pick up
the same distortion and it cancels -- and only shows up against real particles.

1. ROTATION ORIGIN -- about the box CENTRE, via `centered_slice_batch`. A raw
   central-slice gather rotates about voxel (0,0,0), which displaces every template by
   a pose-dependent shift when the density is centred. Measured against a scipy
   ground-truth rotated projection: correlation +0.2013 uncentred versus +0.8387
   centred, and the in-plane composition identity 0.0693 versus 0.9888. The correction
   is exact -- see `archer.slicing`.

2. POSE MATRIX -- `from_euler("ZYZ", [rot, tilt, psi]).as_matrix().T`. The transpose
   matters: RELION-style code computes `R @ f_xyz` while this project computes
   `R^T @ f_xyz`. A `flip(R, (-2,-1))` is an xyz->zyx rebasing, NOT a transpose.
   Confirmed by reconstruction: this variant reaches the D=64 Nyquist at 6.3 A while
   the next-best convention stalls at 9.1 A.

3. SHIFT PHASE -- `exp(-2i*pi*(fx*originX + fy*originY)/apix)`, NEGATIVE exponent.
   Measured over shells 3-20 against the RELION-convention reference: negated 0.9599,
   swapped+negated 0.6495, swapped 0.6155, none 0.3987, positive 0.1191. The axis order
   needs no swap -- `fy, fx = meshgrid(..., "ij")` already pairs fx with rlnOriginXAngst.

4. CTF SIGN -- `episodes.ctf_2d` matches the RELION/cryoPARES `compute_ctf` sign. With
   the sign flipped the two are exact negatives (correlation -1.000000, phase-flip sign
   agreement 0.0000), which makes phase-flipping real particles actively destructive
   while ignoring the CTF appears to work.
"""
from __future__ import annotations

import os.path as osp
from collections import defaultdict

import numpy as np
import torch

from archer.slicing import (centered_backproject, centered_slice_batch,  # noqa: F401
                              checkerboard2, checkerboard3)
from archer.episodes import Optics, ctf_2d

RELION_ANGLES = ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]
SHIFT_SIGN = -1.0            # see (3) above
EULER_SEQ = "ZYZ"            # scipy uppercase = intrinsic
TRANSPOSE_POSE = True        # see (2) above


def wiener_backprojector():
    """The Wiener backprojector paired with this module's slicing convention.

    Kept as an accessor rather than a direct import so that callers cannot accidentally
    pair the backprojector with a differently-centred extractor.
    """
    from archer.slicing import backproject_per_particle
    return backproject_per_particle


def apply_shift_correction(img_ft: torch.Tensor, shift_x_px: torch.Tensor,
                           shift_y_px: torch.Tensor, sign: float = SHIFT_SIGN) -> torch.Tensor:
    """Re-centre particles by the Fourier shift theorem, in this module's sign convention.

    img_ft is (N,D,D) complex in the uncentred FFT convention; the shifts are in PIXELS at
    img_ft's own sampling. `sign` defaults to SHIFT_SIGN and exists so the convention can be
    re-measured rather than assumed -- see choice (3) in the module docstring.
    """
    D = img_ft.shape[-1]
    f1d = torch.fft.fftfreq(D, device=img_ft.device)
    fy, fx = torch.meshgrid(f1d, f1d, indexing="ij")
    ph = sign * 2.0 * np.pi * (fx[None] * shift_x_px.to(img_ft.device).view(-1, 1, 1)
                               + fy[None] * shift_y_px.to(img_ft.device).view(-1, 1, 1))
    return img_ft * torch.exp(1j * ph).to(torch.complex64)


def pose_from_star(df, transpose: bool = TRANSPOSE_POSE) -> torch.Tensor:
    """(N,3,3) rotation matrices in this module's convention from star Euler angles."""
    from scipy.spatial.transform import Rotation as Rot
    M = Rot.from_euler(EULER_SEQ, df[RELION_ANGLES].to_numpy(np.float64),
                       degrees=True).as_matrix()
    if transpose:
        M = M.transpose(0, 2, 1)
    return torch.from_numpy(np.ascontiguousarray(M)).float()


def load_real_particles(star: str, particles_dir: str, D: int, n: int | None = None,
                        half: str | None = None, seed: int = 0, device="cpu"):
    """Real CESPED particles, re-centred and Fourier-cropped, with CTF and poses.

    Returns a dict with img_ft (N,D,D complex, uncentred FFT convention), ctf, R, apix, and the
    selected star rows. `half` restricts to an rlnRandomSubset -- pass the subset that did NOT
    build your reference map to get a leak-free evaluation.
    """
    import mrcfile, starfile

    d = starfile.read(star)
    parts, opt = d["particles"], d["optics"]
    if half is not None:
        parts = parts[parts["rlnRandomSubset"].astype(str) == str(half)]
    rng = np.random.default_rng(seed)
    if n is not None and n < len(parts):
        parts = parts.iloc[np.sort(rng.choice(len(parts), n, replace=False))]
    npx = float(opt["rlnImagePixelSize"].iloc[0])
    nbox = int(opt["rlnImageSize"].iloc[0])

    groups = defaultdict(list)
    for i, nm in enumerate(parts["rlnImageName"].tolist()):
        k, f = nm.split("@")
        groups[f].append((i, int(k) - 1))
    raw = torch.empty(len(parts), nbox, nbox)
    for f, items in groups.items():
        with mrcfile.mmap(osp.join(particles_dir, osp.basename(f)), mode="r",
                          permissive=True) as m:
            for i, k in items:
                raw[i] = torch.from_numpy(np.asarray(m.data[k], dtype=np.float32))

    # (3) shifts at NATIVE sampling, negative exponent, then Fourier-crop to D
    sx = torch.from_numpy(parts["rlnOriginXAngst"].to_numpy(np.float32) / npx)
    sy = torch.from_numpy(parts["rlnOriginYAngst"].to_numpy(np.float32) / npx)
    f1 = torch.fft.fftfreq(nbox)
    fy, fx = torch.meshgrid(f1, f1, indexing="ij")
    ph = SHIFT_SIGN * 2 * np.pi * (fx[None] * sx[:, None, None] + fy[None] * sy[:, None, None])
    ft = torch.fft.fftshift(torch.fft.fft2(raw) * torch.exp(1j * ph), dim=(-2, -1))
    s0 = (nbox - D) // 2
    img_ft = torch.fft.ifftshift(ft[..., s0:s0 + D, s0:s0 + D], dim=(-2, -1)).to(device)

    apix = npx * nbox / D
    o = Optics(float(opt["rlnVoltage"].iloc[0]), float(opt["rlnSphericalAberration"].iloc[0]),
               float(opt["rlnAmplitudeContrast"].iloc[0]), apix)
    ctf = ctf_2d(D, parts["rlnDefocusU"].to_numpy(np.float32),
                 parts["rlnDefocusV"].to_numpy(np.float32),
                 parts["rlnDefocusAngle"].to_numpy(np.float32), o, device=str(device))
    return {"img_ft": img_ft, "ctf": ctf, "R": pose_from_star(parts).to(device),
            "apix": apix, "D": D, "n": len(parts), "star_rows": parts}


def read_mrc(path: str) -> np.ndarray:
    """Raw (Z,Y,X) float32 array from an MRC file, no cropping or normalisation."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return np.asarray(f.data, dtype=np.float32)


def load_map(path: str, D: int, device="cpu"):
    """Fourier-crop an MRC map to D and return (vol_ft, effective apix), std-normalised."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        v = torch.from_numpy(np.asarray(m.data, dtype=np.float32).copy())
        vox = float(m.voxel_size.x)
    Dv = v.shape[-1]
    ft = torch.fft.fftshift(torch.fft.fftn(v))
    s = (Dv - D) // 2
    vv = torch.fft.ifftn(torch.fft.ifftshift(ft[s:s + D, s:s + D, s:s + D])).real
    return torch.fft.fftn(vv / vv.std()).to(device), vox * Dv / D


def fsc(a_ft: torch.Tensor, b_ft: torch.Tensor) -> np.ndarray:
    D = a_ft.shape[-1]
    f = torch.fft.fftfreq(D, device=a_ft.device) * D
    fz, fy, fx = torch.meshgrid(f, f, f, indexing="ij")
    r = torch.sqrt(fx ** 2 + fy ** 2 + fz ** 2).round().long()
    out = []
    for k in range(1, D // 2 + 1):
        m = r == k
        if m.sum() < 4:
            out.append(float("nan")); continue
        x, y = a_ft[m], b_ft[m]
        num = torch.real(torch.sum(x * torch.conj(y)))
        den = torch.sqrt(torch.sum(x.abs() ** 2) * torch.sum(y.abs() ** 2)).clamp_min(1e-20)
        out.append(float(num / den))
    return np.array(out)


def fsc_resolution(curve: np.ndarray, D: int, apix: float, thr: float = 0.143) -> float:
    for k, v in enumerate(curve, start=1):
        if np.isfinite(v) and v < thr:
            return D * apix / max(k, 1)
    return D * apix / len(curve)

"""The single source of truth for ARCHER's geometry, CTF and shift conventions.

Rotation about the box CENTRE, pose `from_euler("ZYZ",[rot,tilt,psi]).as_matrix().T`, a
NEGATIVE shift-phase exponent, and the RELION/cryoPARES CTF sign. All four are measured, and
`python pipeline.py verify` re-checks them -- convention errors are silent in synthetic tests
and only bite on real particles.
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
    """Real particles, re-centred and Fourier-cropped, with CTF and (if present) poses.

    Returns a dict with img_ft (N,D,D complex, uncentred FFT convention), ctf, R, apix, and the
    selected star rows. `half` restricts to an rlnRandomSubset -- pass the subset that did NOT
    build your reference map to get a leak-free evaluation.

    Angles and origins are OPTIONAL. A star file being posed for the first time has no
    rlnAngleRot/Tilt/Psi (that is the output, not an input) and often no rlnOriginX/YAngst;
    `R` comes back None and the shifts are taken as zero. Everything else is unchanged, so
    inference and evaluation share one loader and therefore one set of conventions.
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
    def _origin(col):
        if col not in parts:
            return torch.zeros(len(parts))
        return torch.from_numpy(parts[col].to_numpy(np.float32) / npx)

    sx, sy = _origin("rlnOriginXAngst"), _origin("rlnOriginYAngst")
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
    has_pose = all(c in parts for c in RELION_ANGLES)
    return {"img_ft": img_ft, "ctf": ctf,
            "R": pose_from_star(parts).to(device) if has_pose else None,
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

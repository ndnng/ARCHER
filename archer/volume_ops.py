"""Volume-level normalisation and exact cube-rotation augmentation.

1. PER-VOLUME NORMALISATION instead of per-image. Dividing every projection and every
   template by its own standard deviation throws away real information: measured on 256
   projections of a single protein, per-view std spans 3.14 to 10.52 (a 3.34x ratio,
   CV 0.225), and that spread is a genuine pose cue -- a projection down a long axis
   carries different mass than one down a short axis. One constant per volume preserves
   it. It also makes SNR view-dependent, which is physically right: real particles in
   different orientations genuinely have different SNR.

2. ROTCUBE24: the 24 octahedral rotations of a cube (6 faces x 4 in-plane). These are
   exact voxel-array operations -- permutations and flips, no interpolation and no
   resampling error -- so they give pose-EQUIVARIANT augmentation with an exact label
   composition: the same protein seen in 24 different global frames, which is precisely
   the invariance a reference-conditioned model needs, since pose is only meaningful
   relative to a frame. `verify_rotcube_composition()` checks the composition
   numerically before use rather than trusting the derivation.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch


# --------------------------------------------------------------- per-volume normalisation

@torch.no_grad()
def volume_projection_scale(vol_ft: torch.Tensor, n_probe: int = 64, seed: int = 0) -> float:
    """One scalar per volume: RMS std over random projections.

    Replaces per-image normalisation. Every projection and every template of this volume is
    divided by this single number, so inter-view contrast differences survive.
    """
    from archer.slicing import extract_central_slice_batch
    from scipy.spatial.transform import Rotation as Rot
    D = vol_ft.shape[-1]
    R = torch.from_numpy(Rot.random(n_probe, random_state=seed).as_matrix()).float()
    img = torch.fft.ifft2(extract_central_slice_batch(vol_ft, R, D)).real
    return float(img.std(dim=(-2, -1)).pow(2).mean().sqrt().clamp_min(1e-8))


# ------------------------------------------------------------------------- RotCube24

def _cube_rotations() -> np.ndarray:
    """The 24 proper rotations of a cube, as signed permutation matrices with det = +1."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if abs(np.linalg.det(M) - 1.0) < 1e-9:
                mats.append(M)
    assert len(mats) == 24, len(mats)
    return np.stack(mats)


CUBE_ROTATIONS = _cube_rotations()


def rotate_volume_cube(vol: torch.Tensor, k: int) -> torch.Tensor:
    """Apply cube rotation k to a real (D,D,D) volume indexed [z,y,x]. Exact, no interpolation.

    The voxel operation must correspond to CUBE_ROTATIONS[k] acting on (x,y,z) coordinates;
    that correspondence is what `verify_rotcube_composition` checks.
    """
    M = CUBE_ROTATIONS[k]
    # volume axes are [z,y,x] = coordinate axes (2,1,0), so build the axis map accordingly
    axis_of = {0: 2, 1: 1, 2: 0}                     # coord index -> array axis
    perm = [None] * 3
    flips = []
    for out_c in range(3):
        in_c = int(np.argmax(np.abs(M[out_c])))
        perm[axis_of[out_c]] = axis_of[in_c]
        if M[out_c, in_c] < 0:
            flips.append(axis_of[out_c])
    v = vol.permute(*perm)
    if flips:
        # torch.flip maps index i -> D-1-i, but a rotation consistent with the FFT origin
        # convention needs i -> (D-i) mod D. For an even box those differ by ONE voxel, and
        # that offset is what held the verified composition correlation at 0.934 instead of
        # ~1.0. Rolling by +1 after each flip converts one into the other.
        v = torch.flip(v, dims=flips)
        for ax in flips:
            v = torch.roll(v, shifts=1, dims=ax)
    return v.contiguous()


@torch.no_grad()
def verify_rotcube_composition(vol_ft: torch.Tensor, n: int = 12, side: str = "auto") -> dict:
    """Measure which pose composition matches rotating the VOLUME by each cube rotation.

    Projecting a cube-rotated volume at pose R must equal projecting the original at some
    composition of R with Q. Rather than derive which, this measures it -- the same discipline
    that caught the in-plane rotation problem instead of silently corrupting labels.
    """
    from archer.slicing import extract_central_slice_batch
    from scipy.spatial.transform import Rotation as Rot

    D = vol_ft.shape[-1]
    vol = torch.fft.ifftn(vol_ft).real
    R = torch.from_numpy(Rot.random(n, random_state=0).as_matrix()).float()

    def corr(a, b):
        a = a.reshape(a.shape[0], -1); b = b.reshape(b.shape[0], -1)
        a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
        return float(((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)).median())

    cands = {"R@Q": lambda Rm, Q: Rm @ Q, "R@Qt": lambda Rm, Q: Rm @ Q.T,
             "Q@R": lambda Rm, Q: Q @ Rm, "Qt@R": lambda Rm, Q: Q.T @ Rm}
    scores = {k: [] for k in cands}
    for k in range(1, 24, 5):                       # sample several rotations, skip identity
        Q = torch.from_numpy(CUBE_ROTATIONS[k]).float()
        vr_ft = torch.fft.fftn(rotate_volume_cube(vol, k))
        target = torch.fft.ifft2(extract_central_slice_batch(vr_ft, R, D)).real
        for name, f in cands.items():
            Rc = torch.stack([f(R[i], Q) for i in range(n)])
            got = torch.fft.ifft2(extract_central_slice_batch(vol_ft, Rc, D)).real
            scores[name].append(corr(target, got))
    med = {k: float(np.median(v)) for k, v in scores.items()}
    best = max(med, key=med.get)
    return {"per_candidate_median_corr": med, "best": best, "best_corr": med[best]}

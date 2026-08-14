"""HEALPix-based SO(3) grid: the set of candidate rotations the classifier chooses among.

The same construction cryoPARES and Image2Sphere use, written out here so the resolution can
be chosen freely without depending on their config machinery.

For HEALPix order o:  nside = 2^o,  npix = 12*nside^2 on S2,  n_psi = 6*nside in-plane,
so |grid| = 72 * nside^3. Verified against cryoPARES's own numbers:

    o=1 ->    576      o=2 ->   4,608      o=3 -> 36,864      o=4 -> 294,912

Grid spacing scales as |grid|^(-1/3); cryoPARES's o=4 grid measured a median nearest-neighbour
spacing of 3.72 deg, which anchors the whole ladder (o=3 ~ 7.4, o=2 ~ 14.9, o=1 ~ 29.8 deg).
The grid caps achievable accuracy at roughly half its spacing until local refinement runs.
"""
from __future__ import annotations

import functools

import numpy as np
import torch


@functools.lru_cache(maxsize=8)
def so3_grid_rotmats(hp_order: int) -> torch.Tensor:
    """(N,3,3) float32 rotation matrices for the HEALPix SO(3) grid of the given order."""
    import healpy as hp
    from scipy.spatial.transform import Rotation as R

    nside = 2 ** hp_order
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))       # colatitude, longitude
    n_psi = 6 * nside
    psi = np.arange(n_psi) * (2 * np.pi / n_psi)

    # ZYZ: (phi, theta) place the projection direction on S2, psi is the in-plane angle.
    a = np.repeat(phi, n_psi)
    b = np.repeat(theta, n_psi)
    c = np.tile(psi, npix)
    eul = np.stack([a, b, c], axis=-1)
    mats = R.from_euler("ZYZ", eul).as_matrix()
    return torch.from_numpy(mats).float()


def grid_size(hp_order: int) -> int:
    return 72 * (2 ** hp_order) ** 3


def nearest_grid_index(rotmats: torch.Tensor, grid: torch.Tensor,
                       chunk: int = 256) -> torch.Tensor:
    """Index of the closest grid rotation for each of (B,3,3) rotmats.

    Geodesic distance is monotonic in trace(A^T B), which is the Frobenius inner product of
    the two matrices -- so this needs only a (B,N) reduction, never the (B,N,3,3) relative
    rotations. That distinction is what makes it tractable at N = 294,912.
    """
    out = torch.empty(rotmats.shape[0], dtype=torch.long, device=rotmats.device)
    g = grid.to(rotmats.device)
    for i in range(0, rotmats.shape[0], chunk):
        sl = rotmats[i:i + chunk]
        tr = torch.einsum("bij,nij->bn", sl, g)
        out[i:i + chunk] = tr.argmax(dim=1)
    return out


def geodesic_deg(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Per-pair geodesic angle in degrees between two stacks of rotation matrices."""
    tr = torch.einsum("bij,bij->b", A, B)
    return torch.rad2deg(torch.arccos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0)))


def grid_spacing_deg(grid: torch.Tensor, n_sample: int = 512, seed: int = 0) -> dict:
    """Measured nearest-neighbour spacing of a grid. Reported, never assumed."""
    n = grid.shape[0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:min(n_sample, n)]
    vals = []
    for i in idx.tolist():
        tr = torch.einsum("ij,nij->n", grid[i], grid)
        ang = torch.arccos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0))
        ang[i] = float("inf")
        vals.append(ang.min())
    v = torch.rad2deg(torch.stack(vals))
    return {"median": float(v.median()), "mean": float(v.mean()),
            "max": float(v.max()), "n_grid": n}


if __name__ == "__main__":
    for o in (1, 2, 3):
        g = so3_grid_rotmats(o)
        assert g.shape[0] == grid_size(o), (g.shape, grid_size(o))
        print(f"hp_order={o}  N={g.shape[0]:>7}  {grid_spacing_deg(g, 256)}")

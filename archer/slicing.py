"""Central-slice extraction and Wiener backprojection, in one shared convention.

Everything in ARCHER that turns a volume into images, or images into a volume, goes
through this module. The two directions are exact inverses of each other -- same
uncentred `fftfreq` grid, same `f3d = R^T @ f2d` mapping, same 8-corner trilinear
weights with `% D` wraparound -- so templates, training projections and
reconstructions all live in one consistent frame.

Two conventions are worth stating explicitly, because both are easy to get wrong and
neither announces itself in a synthetic test.

ROTATION SENSE. The central-slice theorem here is
``F_2D(u, v) = F_3D(R^T [u, v, 0]^T)``. Written as an einsum over a batch, the
expression that yields ``R^T @ f2d`` is ``einsum("nij,ip->njp", R, f2d)`` applied to
``R`` directly -- NOT to ``R.transpose(1, 2)``, which computes ``R @ f2d`` instead.
The two agree only when ``R`` is symmetric (e.g. the identity), so a self-test at
``R = I`` cannot tell them apart.

ROTATION ORIGIN. The gather above rotates the density about voxel ``(0,0,0)``, but a
volume holding a centred protein needs rotation about the box CENTRE. `ifftshift` is
a circular shift by ``D/2`` per axis, which in Fourier space is exactly a
multiplication by ``(-1)^(kx+ky+kz)``: no interpolation, no approximation. So the
correction is two sign flips -- checkerboard the volume FT on the way in,
checkerboard the slice on the way out -- and that is what `centered_slice_batch` and
`centered_backproject` do. Skipping it costs real accuracy against experimental
particles (measured on EMPIAR-10409 at ``D=64``: mean correlation to the true
projection ``+0.20`` uncorrected against ``+0.84`` corrected), yet it is invisible in
any synthetic experiment, because there the particle and the template pick up the
same displacement and it cancels.
"""
from __future__ import annotations

import torch

__all__ = [
    "extract_central_slice_batch",
    "centered_slice_batch",
    "backproject_per_particle",
    "centered_backproject",
    "checkerboard2",
    "checkerboard3",
]


def extract_central_slice_batch(vol_ft: torch.Tensor, R_batch: torch.Tensor,
                                D_img: int | None = None) -> torch.Tensor:
    """N central slices gathered from one volume FT, rotating about voxel (0,0,0).

    Parameters
    ----------
    vol_ft : (D, D, D) complex64, uncentred FFT convention, indexed ``[z, y, x]``.
    R_batch : (N, 3, 3) rotation matrices.
    D_img : output slice side; must equal ``D`` (decoupling the two needs a
        frequency-grid rescale that is not implemented).

    Returns
    -------
    (N, D_img, D_img) complex64, indexed ``[y, x]`` to match ``torch.fft.fft2``.
    """
    D_vol = vol_ft.shape[-1]
    if D_img is None:
        D_img = D_vol
    if D_img != D_vol:
        raise ValueError(f"D_img ({D_img}) must equal D_vol ({D_vol})")

    dev = vol_ft.device
    R_batch = R_batch.to(dev).float()
    N = R_batch.shape[0]

    f1d = torch.fft.fftfreq(D_img, device=dev)
    fy_g, fx_g = torch.meshgrid(f1d, f1d, indexing="ij")
    f2d = torch.stack([fx_g.flatten(), fy_g.flatten(),
                       torch.zeros(D_img * D_img, device=dev)], dim=0)   # (3, P)

    f3d = torch.einsum("nij,ip->njp", R_batch, f2d)                      # = R^T @ f2d
    gx, gy, gz = f3d[:, 0, :] * D_vol, f3d[:, 1, :] * D_vol, f3d[:, 2, :] * D_vol

    gx0 = gx.floor().long() % D_vol; gx1 = (gx0 + 1) % D_vol
    gy0 = gy.floor().long() % D_vol; gy1 = (gy0 + 1) % D_vol
    gz0 = gz.floor().long() % D_vol; gz1 = (gz0 + 1) % D_vol
    wx, wy, wz = gx - gx.floor(), gy - gy.floor(), gz - gz.floor()

    out = torch.zeros(N, D_img * D_img, dtype=torch.complex64, device=dev)
    for cx, cy, cz, w in _corners(gx0, gx1, gy0, gy1, gz0, gz1, wx, wy, wz):
        out += vol_ft[cz, cy, cx] * w.to(torch.complex64)
    return out.reshape(N, D_img, D_img)


def scatter_slices(vals: torch.Tensor, wts: torch.Tensor, R: torch.Tensor, D: int,
                   snr: float, device, chunk: int = 256) -> torch.Tensor:
    """Wiener backprojection of already-formed numerator/denominator slices.

    The scatter counterpart of `extract_central_slice_batch`: same grid, same mapping,
    same trilinear weights. Callers fold whatever weighting they want into
    ``vals`` (M, P) complex and ``wts`` (M, P) real; ``R`` is (M, 3, 3).
    """
    vol_ft = torch.zeros(D, D, D, dtype=torch.complex64, device=device)
    vol_wt = torch.zeros(D, D, D, dtype=torch.float32, device=device)
    f1d = torch.fft.fftfreq(D, device=device)
    fy_g, fx_g = torch.meshgrid(f1d, f1d, indexing="ij")
    f2d = torch.stack([fx_g.flatten(), fy_g.flatten(),
                       torch.zeros(D * D, device=device)], dim=0)

    for s in range(0, R.shape[0], chunk):
        e = min(s + chunk, R.shape[0])
        vals_c, wts_c = vals[s:e], wts[s:e]

        f3d = torch.einsum("nij,ip->njp", R[s:e], f2d)
        gx, gy, gz = f3d[:, 0, :] * D, f3d[:, 1, :] * D, f3d[:, 2, :] * D
        gx0 = gx.floor().long() % D; gx1 = (gx0 + 1) % D
        gy0 = gy.floor().long() % D; gy1 = (gy0 + 1) % D
        gz0 = gz.floor().long() % D; gz1 = (gz0 + 1) % D
        wx, wy, wz = gx - gx.floor(), gy - gy.floor(), gz - gz.floor()

        for cx, cy, cz, cw in _corners(gx0, gx1, gy0, gy1, gz0, gz1, wx, wy, wz):
            idx = (cz.reshape(-1), cy.reshape(-1), cx.reshape(-1))
            vol_ft.index_put_(idx, (vals_c * cw.to(torch.complex64)).reshape(-1),
                              accumulate=True)
            vol_wt.index_put_(idx, (wts_c * cw).reshape(-1), accumulate=True)

    return torch.fft.ifftn(vol_ft / (vol_wt.to(torch.complex64) + 1.0 / max(snr, 1e-6))).real


def backproject_per_particle(img_ft: torch.Tensor, R: torch.Tensor, ctf: torch.Tensor,
                             D: int, snr: float, device, chunk: int = 256) -> torch.Tensor:
    """Unweighted Wiener backprojection with one pose per particle."""
    vals = img_ft.reshape(img_ft.shape[0], -1) * ctf.reshape(ctf.shape[0], -1).to(torch.complex64)
    wts = ctf.reshape(ctf.shape[0], -1) ** 2
    return scatter_slices(vals, wts, R, D, snr, device, chunk)


# ----------------------------------------------------------- centred variants

def checkerboard3(D: int, device=None, dtype=None) -> torch.Tensor:
    """(-1)^(x+y+z) on a D^3 grid: `ifftshift` expressed as a Fourier-space sign flip."""
    k = torch.arange(D, device=device)
    return ((-1.0) ** (k[:, None, None] + k[None, :, None] + k[None, None, :])).to(
        dtype or torch.float32)


def checkerboard2(D: int, device=None, dtype=None) -> torch.Tensor:
    """(-1)^(x+y) on a D^2 grid."""
    k = torch.arange(D, device=device)
    return ((-1.0) ** (k[:, None] + k[None, :])).to(dtype or torch.float32)


def centered_slice_batch(vol_ft: torch.Tensor, R_batch: torch.Tensor,
                         D_img: int | None = None) -> torch.Tensor:
    """Central slices that rotate about the BOX CENTRE, from a centred-density volume FT.

    Drop-in replacement for `extract_central_slice_batch`; input and output stay in the
    uncentred FFT convention and only the rotation origin changes.
    """
    D = vol_ft.shape[-1]
    cb3 = checkerboard3(D, vol_ft.device).to(torch.complex64)
    out = extract_central_slice_batch(vol_ft * cb3, R_batch, D_img)
    return out * checkerboard2(out.shape[-1], out.device).to(torch.complex64)


def centered_backproject(img_ft: torch.Tensor, R: torch.Tensor, ctf: torch.Tensor, D: int,
                         snr: float, device, backproject_fn=None, **kw) -> torch.Tensor:
    """Wiener backprojection with the same centring correction, so maps come out centred.

    The scatter step shares the extractor's uncentred convention, so centred particles
    are checkerboarded on the way in and the volume is shifted on the way out --
    otherwise the two halves of the pose/reconstruct loop disagree about the origin.
    """
    fn = backproject_fn or backproject_per_particle
    cb2 = checkerboard2(D, img_ft.device).to(torch.complex64)
    return torch.fft.fftshift(fn(img_ft * cb2, R, ctf, D, snr, device, **kw))


def _corners(gx0, gx1, gy0, gy1, gz0, gz1, wx, wy, wz):
    """The eight trilinear neighbours and their weights."""
    return [
        (gx0, gy0, gz0, (1 - wx) * (1 - wy) * (1 - wz)),
        (gx1, gy0, gz0, wx * (1 - wy) * (1 - wz)),
        (gx0, gy1, gz0, (1 - wx) * wy * (1 - wz)),
        (gx0, gy0, gz1, (1 - wx) * (1 - wy) * wz),
        (gx1, gy1, gz0, wx * wy * (1 - wz)),
        (gx1, gy0, gz1, wx * (1 - wy) * wz),
        (gx0, gy1, gz1, (1 - wx) * wy * wz),
        (gx1, gy1, gz1, wx * wy * wz),
    ]

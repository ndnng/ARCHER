"""Appearance and geometric augmentation, following the cryoPARES recipe.

WHY THIS EXISTS. A model trained purely on synthetic episodes transfers poorly to real
particles even when shifts, contrast polarity and map handling have all been eliminated
as causes. What remains is a domain gap, and appearance augmentation is the standard
lever against it. The operation set and default probabilities follow cryoPARES's
`Augmenter_config` so the correspondence is auditable.

TWO CLASSES, deliberately separated:

  appearance ops -- noise, blur, erasing, elastic, contrast/scale. These do NOT change the
      pose, so they need no label bookkeeping and are safe to apply freely. These are the ones
      that buy domain robustness.

  geometric ops -- in-plane rotation. These DO change the pose, so the Euler labels are
      rewritten to match, which makes the augmentation pose-EQUIVARIANT rather than
      pose-invariant. Getting the composition backwards would silently corrupt every
      label, so `verify_inplane_convention()` checks it numerically against rendered
      templates rather than trusting a derivation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------- appearance ops

def rand_gauss_noise(x, g, scale=0.5, p=0.1):
    if torch.rand((), generator=g) >= p:
        return x
    s = float(torch.rand((), generator=g)) * scale
    return x + torch.randn(x.shape, generator=g, device=x.device) * s


def rand_unif_noise(x, g, scale=2.0, p=0.2):
    if torch.rand((), generator=g) >= p:
        return x
    s = float(torch.rand((), generator=g)) * scale
    return x + (torch.rand(x.shape, generator=g, device=x.device) - 0.5) * s


def gaussian_blur(x, g, scale=2.0, p=0.2):
    if torch.rand((), generator=g) >= p:
        return x
    sigma = 0.1 + float(torch.rand((), generator=g)) * scale
    k = int(2 * round(2 * sigma) + 1)
    ax = torch.arange(k, device=x.device).float() - k // 2
    ker = torch.exp(-0.5 * (ax / sigma) ** 2)
    ker = (ker / ker.sum()).to(x.dtype)
    y = x.unsqueeze(1) if x.dim() == 3 else x
    y = F.conv2d(y, ker.view(1, 1, 1, k), padding=(0, k // 2))
    y = F.conv2d(y, ker.view(1, 1, k, 1), padding=(k // 2, 0))
    return y.squeeze(1) if x.dim() == 3 else y


def random_erase(x, g, scale=(0.01, 0.02), ratio=(0.3, 2.3), p=0.1):
    if torch.rand((), generator=g) >= p:
        return x
    D = x.shape[-1]
    area = D * D * (scale[0] + float(torch.rand((), generator=g)) * (scale[1] - scale[0]))
    ar = ratio[0] + float(torch.rand((), generator=g)) * (ratio[1] - ratio[0])
    h = max(1, int(round((area * ar) ** 0.5)))
    w = max(1, int(round((area / ar) ** 0.5)))
    if h >= D or w >= D:
        return x
    i = int(torch.randint(0, D - h, (1,), generator=g))
    j = int(torch.randint(0, D - w, (1,), generator=g))
    y = x.clone()
    y[..., i:i + h, j:j + w] = 0.0
    return y


def contrast_jitter(x, g, max_log=0.3, p=0.3):
    """Multiplicative contrast scaling.

    Not in the cryoPARES list. Added because that pipeline's `noiseStats` normalisation
    already pins per-image scale, whereas this one normalises per volume -- so scale
    robustness has to be supplied here instead.
    """
    if torch.rand((), generator=g) >= p:
        return x
    f = float(torch.exp((torch.rand((), generator=g) * 2 - 1) * max_log))
    return x * f


APPEARANCE_OPS = [rand_gauss_noise, rand_unif_noise, gaussian_blur, random_erase,
                  contrast_jitter]


def augment_appearance(imgs: torch.Tensor, seed: int, min_n=1, max_n=4,
                       p_any=0.95) -> torch.Tensor:
    """Pose-preserving augmentation of a (B,D,D) batch. Returns a new tensor."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    if torch.rand((), generator=g) >= p_any:
        return imgs
    x = imgs.clone().cpu()
    n = int(torch.randint(min_n, max_n + 1, (1,), generator=g))
    for _ in range(n):
        op = APPEARANCE_OPS[int(torch.randint(0, len(APPEARANCE_OPS), (1,), generator=g))]
        x = op(x, g)
    return x.to(imgs.device)


# ------------------------------------------------------- geometric (label-rewriting)

def rotate_images(imgs: torch.Tensor, psi_deg: torch.Tensor) -> torch.Tensor:
    """Rotate each (D,D) image about its centre by psi_deg (counter-clockwise)."""
    B, D, _ = imgs.shape
    th = torch.deg2rad(psi_deg).to(imgs.device)
    c, s = torch.cos(th), torch.sin(th)
    mat = torch.zeros(B, 2, 3, device=imgs.device, dtype=imgs.dtype)
    mat[:, 0, 0], mat[:, 0, 1] = c, -s
    mat[:, 1, 0], mat[:, 1, 1] = s, c
    grid = F.affine_grid(mat, (B, 1, D, D), align_corners=False)
    return F.grid_sample(imgs.unsqueeze(1), grid, align_corners=False,
                         padding_mode="zeros").squeeze(1)


def compose_inplane(R: torch.Tensor, psi_deg: torch.Tensor, side: str) -> torch.Tensor:
    """Compose an in-plane rotation into the pose. `side` is verified, never assumed."""
    th = torch.deg2rad(psi_deg).to(R.device)
    c, s = torch.cos(th), torch.sin(th)
    Rz = torch.zeros(R.shape[0], 3, 3, device=R.device, dtype=R.dtype)
    Rz[:, 0, 0], Rz[:, 0, 1] = c, -s
    Rz[:, 1, 0], Rz[:, 1, 1] = s, c
    Rz[:, 2, 2] = 1.0
    return torch.bmm(Rz, R) if side == "left" else torch.bmm(R, Rz)


@torch.no_grad()
def verify_inplane_convention(vol_ft: torch.Tensor, n: int = 24, psi: float = 30.0,
                              device="cpu") -> dict:
    """Find which composition matches an actual image rotation, by measurement.

    Renders templates at R, rotates those images by psi, and compares against templates
    rendered at each candidate composition. Whichever matches is the convention.

    This exists because a sign or side error here would silently corrupt every augmented
    label, and a derivation is not evidence: measure the composition, do not reason it out.
    """
    from archer.slicing import extract_central_slice_batch
    from scipy.spatial.transform import Rotation as Rot

    D = vol_ft.shape[-1]
    R = torch.from_numpy(Rot.random(n, random_state=0).as_matrix()).float()
    base = torch.fft.ifft2(extract_central_slice_batch(vol_ft, R, D)).real
    rotated = rotate_images(base, torch.full((n,), psi))

    out = {}
    for side in ("left", "right"):
        for sgn in (1.0, -1.0):
            Rc = compose_inplane(R, torch.full((n,), sgn * psi), side)
            cand = torch.fft.ifft2(extract_central_slice_batch(vol_ft, Rc, D)).real
            a = rotated.reshape(n, -1); b = cand.reshape(n, -1)
            a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
            corr = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)
            out[f"{side}/{sgn:+.0f}"] = float(corr.median())
    best = max(out, key=out.get)
    return {"correlations": out, "best": best, "best_corr": out[best]}


# ------------------------------------------------------------------ filter bank

class GaussianFilterBank(torch.nn.Module):
    """Multi-scale Gaussian filtering as a fixed input stage.

    Ported from cryoPARES `models/image2sphere/gaussianFilters.py`, which applies it as the
    very first operation of its image encoder with sigmas (0, 1, 3, 5, 10, 15). sigma=0 is the
    identity, so the raw image is always retained. It gives the network an explicit
    scale-space decomposition rather than requiring it to learn low-pass filters from scratch,
    which is worth more here than usual because cryo-EM pose evidence spans scales from overall
    silhouette to internal detail.
    """

    def __init__(self, in_channels: int, sigmas=(0.0, 1.0, 3.0, 5.0, 10.0, 15.0)):
        super().__init__()
        self.in_channels = in_channels
        self.sigmas = tuple(sigmas)
        self.out_channels = in_channels * len(self.sigmas)
        for i, s in enumerate(self.sigmas):
            if s <= 0:
                continue
            k = int(2 * round(3 * s) + 1)
            ax = torch.arange(k).float() - k // 2
            ker = torch.exp(-0.5 * (ax / s) ** 2)
            self.register_buffer(f"k{i}", (ker / ker.sum()).view(1, 1, 1, k))

    def forward(self, x):
        outs = []
        C = x.shape[1]
        for i, s in enumerate(self.sigmas):
            if s <= 0:
                outs.append(x); continue
            k = getattr(self, f"k{i}").to(x.dtype)
            kk = k.expand(C, 1, 1, k.shape[-1])
            y = F.conv2d(x, kk, padding=(0, k.shape[-1] // 2), groups=C)
            y = F.conv2d(y, kk.transpose(-1, -2), padding=(k.shape[-1] // 2, 0), groups=C)
            outs.append(y)
        return torch.cat(outs, dim=1)

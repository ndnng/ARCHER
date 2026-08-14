"""Per-protein symmetry operators, estimated from the volume itself.

Roughly a quarter of proteins are near-perfectly symmetric: some projection more than 15 deg
from the true pose is indistinguishable from it (template correlation > 0.999), and the
measured counts of equivalent poses land exactly on point-group orders.

That breaks the geodesic soft target in a way training cannot fix -- it puts its mass on ONE
of several equivalent poses and near-zero probability on the others, so the model is punished
for a correct answer. Measured on held-out proteins: symmetric ones reach 0.1719 at `<15deg`
against 0.6779 for non-symmetric, and a symmetry-aware METRIC alone recovers only part of that
(0.4155) -- the residual points at the training target, not at scoring.

WHAT THIS DOES. Estimates the symmetry group G of a volume from its own projections: no
point-group label, no annotation, nothing to look up. Two projections agreeing to within
`thresh` correspond to rotations related by an element of G, so the relative rotations between
near-duplicate pose pairs ARE the group elements, then de-duplicated.

CONVENTION. `centered_slice_batch(vol, R)` extracts the plane R^T @ f, and two poses give the
same projection when R_j = R_i @ g, so the operator recovered from a duplicate pair (i, j) is
g = R_i^T @ R_j -- the group acting on the RIGHT of the pose. `verify_ops` checks this on poses
not used to find the operators, because the wrong side silently yields a symmetry-aware target
that is just a blurrier wrong target.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def _templates(vol_ft: torch.Tensor, R: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Unit-normalised, DC-removed central slices, flattened -- the same construction used by
    diagnose_pose_ambiguity.py so operator estimates and the ambiguity audit cannot disagree."""
    from archer.slicing import centered_slice_batch
    D = vol_ft.shape[-1]
    out = []
    for s in range(0, R.shape[0], chunk):
        out.append(centered_slice_batch(vol_ft.cpu(), R[s:s + chunk].cpu(), D).to(R.device))
    t = torch.cat(out, 0).reshape(R.shape[0], -1)
    t[:, 0] = 0
    return t / t.abs().pow(2).sum(1, keepdim=True).sqrt().clamp_min(1e-20)


@torch.no_grad()
def estimate_symmetry_ops(vol_ft: torch.Tensor, grid: torch.Tensor, n_probe: int = 64,
                          thresh: float = 0.999, min_sep_deg: float = 15.0,
                          dedup_deg: float = 10.0, max_ops: int = 60) -> torch.Tensor:
    """(K,3,3) symmetry operators, identity first. K == 1 means "no symmetry detected".

    Cheap by construction: it renders `n_probe` templates plus the full grid ONCE per protein and
    the result is cached by the caller, so the cost is amortised over every episode that protein
    ever appears in.
    """
    dev = grid.device
    M = grid.shape[0]
    probe = torch.linspace(0, M - 1, n_probe).long().to(dev)
    tg = _templates(vol_ft, grid)
    tp = tg[probe]

    corr = (tp.real @ tg.real.T) + (tp.imag @ tg.imag.T)             # (n_probe, M)
    tr = torch.einsum("bij,kij->bk", grid[probe], grid)
    ang = torch.rad2deg(torch.arccos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0)))
    dup = (corr > thresh) & (ang > min_sep_deg)                      # far AND indistinguishable

    ops = [torch.eye(3, device=dev)]
    bi, kj = torch.nonzero(dup, as_tuple=True)
    if bi.numel():
        cand = torch.bmm(grid[probe][bi].transpose(-2, -1), grid[kj])  # g = R_i^T R_j
        for g in cand:
            t = torch.einsum("ij,kij->k", g, torch.stack(ops))
            d = torch.rad2deg(torch.arccos(torch.clamp((t - 1.0) / 2.0, -1.0, 1.0)))
            if float(d.min()) > dedup_deg:
                ops.append(g)
            if len(ops) >= max_ops:
                break
    return torch.stack(ops)


@torch.no_grad()
def verify_ops(vol_ft: torch.Tensor, grid: torch.Tensor, ops: torch.Tensor,
               n_check: int = 24, min_corr: float = 0.99,
               min_support: float = 0.8) -> tuple[torch.Tensor, float]:
    """Filter operators INDIVIDUALLY and return (kept_ops, median corr of the kept set).

    Per-operator, not pooled. A real group element maps EVERY pose to an indistinguishable one,
    so it is kept only if at least `min_support` of held-out probe poses satisfy
    corr(template(R), template(R @ g)) > min_corr.

    Pooling the check across operators -- the first version of this function -- hides exactly the
    error that matters: with seven genuine operators and one spurious one, the pooled median is
    still ~1.0 and the spurious operator survives to blur the target. That flaw showed up as 53%
    of TRAINING proteins being called symmetric against 26% measured on the held-out audit; the
    gap was junk operators recovered from one-off near-degenerate view pairs, which a real point
    group would never produce.
    """
    if ops.shape[0] <= 1:
        return ops, 1.0
    dev = grid.device
    idx = torch.randperm(grid.shape[0], device=dev)[:n_check]
    R = grid[idx]
    base = _templates(vol_ft, R)
    keep, corrs = [ops[0]], []
    for g in ops[1:]:
        t = _templates(vol_ft, torch.einsum("bij,jk->bik", R, g))
        c = (base.real * t.real).sum(1) + (base.imag * t.imag).sum(1)
        if float((c > min_corr).float().mean()) >= min_support:
            keep.append(g)
            corrs.append(float(c.median()))
    return torch.stack(keep), (float(torch.tensor(corrs).median()) if corrs else 1.0)


def symmetrized_soft_target(cand_rots: torch.Tensor, true_rots: torch.Tensor,
                            sigma_deg: float, ops: torch.Tensor) -> torch.Tensor:
    """Soft target over candidates using the MINIMUM geodesic distance over the symmetry group.

    Identical to `geodesic_soft_target` when ops is just the identity, so a non-symmetric protein
    is unaffected and the two code paths need not be kept separate at the call site.
    """
    tr = torch.einsum("kij,bij->bk", cand_rots, true_rots)
    theta = torch.rad2deg(torch.arccos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0)))
    if ops.shape[0] > 1:
        for g in ops[1:]:
            Rg = torch.einsum("bij,jk->bik", true_rots, g)
            t2 = torch.einsum("kij,bij->bk", cand_rots, Rg)
            theta = torch.minimum(
                theta, torch.rad2deg(torch.arccos(torch.clamp((t2 - 1.0) / 2.0, -1.0, 1.0))))
    w = torch.exp(-0.5 * (theta / sigma_deg) ** 2)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)

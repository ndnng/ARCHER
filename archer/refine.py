"""SO(3) geometry and the curvature-based local refinement step.

The classifier can only ever emit a grid point, so its output is quantised at the grid
spacing (7.40 deg at hp3, with a 3.61 deg median residual). This module supplies the local
search that recovers the rest, on a FROZEN checkpoint -- no extra training.

WHAT LOCAL REFINEMENT CAN AND CANNOT DO, stated up front so it is not oversold. The model's
errors are dominated by choosing the WRONG CELL, not by imprecision inside the right one:
top-1 cell accuracy 0.393 against a <5 deg grid ceiling of 0.959. Pure within-cell refinement
therefore sharpens <2 deg and barely moves <5 deg. That is why inference refines the TOP-K
candidates and rescores rather than only the argmax -- recovering whenever the true pose is
near any of the k is a cell-SELECTION fix, which is where the headroom actually is.

THE CURVATURE IS FREE. `score_probe` renders the six probes R exp(+-eps e_j) and the centre R,
so all seven scores needed for a second-order expansion are already paid for:

    g_j = (S+ - S-) / 2 eps             first derivative along body axis j
    h_j = (S+ + S- - 2 S0) / eps^2      second derivative, NEGATIVE at a score maximum

which gives the per-axis Newton step g_j / |h_j| -- the step size the local landscape implies,
rather than a fixed guess that overshoots sharp peaks and stalls on flat ones.
"""
from __future__ import annotations

import numpy as np
import torch


def hat(w: torch.Tensor) -> torch.Tensor:
    """(B,3) -> (B,3,3) skew-symmetric."""
    B = w.shape[0]
    K = torch.zeros(B, 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2] = -w[:, 2], w[:, 1]
    K[:, 1, 0], K[:, 1, 2] = w[:, 2], -w[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -w[:, 1], w[:, 0]
    return K


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """(B,3) -> (B,3,3) via Rodrigues. Small-angle safe: the series limits are taken explicitly
    rather than letting theta -> 0 divide by zero, which is reached constantly here because the
    flow converges to w = 0 by construction."""
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    K = hat(w / th)
    th = th.view(-1, 1, 1)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand(w.shape[0], 3, 3)
    return I + th.sin() * K + (1 - th.cos()) * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """(B,3,3) -> (B,3). Clamped before arccos: numerical drift pushes the trace fractionally
    outside [-1,3] and NaNs the whole batch, which is a failure mode this project has already
    paid for elsewhere."""
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos = ((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    th = torch.arccos(cos).unsqueeze(1)
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2],
                     R[:, 0, 2] - R[:, 2, 0],
                     R[:, 1, 0] - R[:, 0, 1]], dim=1)
    return v * (th / (2 * th.sin().clamp_min(1e-7)))


def geodesic_path(R0: torch.Tensor, R1: torch.Tensor, t: torch.Tensor):
    """Point and constant velocity on the geodesic from R0 to R1 at time t in [0,1]."""
    w = so3_log(torch.bmm(R0.transpose(1, 2), R1))            # (B,3), the regression target
    Rt = torch.bmm(R0, so3_exp(t.view(-1, 1) * w))
    return Rt, w


def score_probe(u, R, encode_template, eps_deg: float = 1.0):
    """Body-frame gradient AND diagonal curvature of the classifier score at R. (g, h, s0)

    The curvature is FREE. `score_gradient` already renders the six probes R exp(+-eps e_j), and
    the caller separately renders the centre R to build the flow's `v` input, so all seven scores
    needed for a second-order expansion are already being paid for:

        g_j = (S+ - S-) / 2eps            first derivative along body axis j
        h_j = (S+ + S- - 2 S0) / eps^2    second derivative, NEGATIVE at a score maximum

    WHY IT MATTERS FOR THIS ARM. The zero-parameter control ascends with a FIXED 1.5 deg step,
    which is the crudest possible optimiser: it cannot tell a sharp peak from a flat one, so it
    overshoots the first and stalls on the second. The per-axis Newton step g_j / |h_j| is the
    step size the local landscape actually implies, and handing (g, h) to the network as features
    is what gives it the chance to beat fixed-step ascent rather than merely re-derive it.
    """
    B = R.shape[0]
    e = np.deg2rad(eps_deg)
    s0 = (u * encode_template(R)).sum(1)
    g, h = [], []
    for j in range(3):
        ax = torch.zeros(B, 3, device=R.device, dtype=R.dtype)
        ax[:, j] = e
        sp = (u * encode_template(torch.bmm(R, so3_exp(ax)))).sum(1)
        sm = (u * encode_template(torch.bmm(R, so3_exp(-ax)))).sum(1)
        g.append((sp - sm) / (2 * e))
        h.append((sp + sm - 2 * s0) / (e * e))
    return torch.stack(g, 1), torch.stack(h, 1), s0


def newton_direction(g, h, max_deg: float = 6.0, min_curv: float = 1e-3):
    """Per-axis trust-region Newton step from a probe. (B,3) in radians.

    At a score MAXIMUM every h_j < 0, so the ascent step is g_j / |h_j|. Where the curvature is
    near zero or the wrong sign the quadratic model is meaningless, so that axis falls back to a
    plain gradient step -- clamping rather than trusting a division by a number that carries no
    information. The whole vector is then capped at `max_deg` so a single flat axis cannot throw
    the rotation across the grid.
    """
    hm = h.abs().clamp_min(min_curv)
    step = torch.where(h < 0, g / hm, g)
    n = step.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cap = np.deg2rad(max_deg)
    return step * (n.clamp_max(cap) / n)


def score_gradient(u, R, encode_template, eps_deg: float = 1.0):
    """Body-frame gradient of the classifier score at R, by central differences. (B,3)

    A rotation has three degrees of freedom, so six probe renders give the full gradient of
    <u, v(R exp(eps e_j))> along each body axis. Costs six extra template renders per
    evaluation, which is negligible against the encoder pass.
    """
    B = R.shape[0]
    e = np.deg2rad(eps_deg)
    g = []
    for j in range(3):
        ax = torch.zeros(B, 3, device=R.device, dtype=R.dtype)
        ax[:, j] = e
        sp = (u * encode_template(torch.bmm(R, so3_exp(ax)))).sum(1)
        sm = (u * encode_template(torch.bmm(R, so3_exp(-ax)))).sum(1)
        g.append((sp - sm) / (2 * e))
    return torch.stack(g, dim=1)


@torch.no_grad()
def classical_refine(u, R0, encode_template, n_steps: int = 4, eps_deg: float = 1.0,
                     mode: str = "newton", step_deg: float = 1.5, decay: float = 1.0,
                     max_deg: float = 6.0):
    """Zero-parameter local search on the frozen scorer.

    Three variants:
      fixed   constant `step_deg` along the normalised gradient.
      decay   the same, with the step multiplied by `decay` each iteration. A fixed step
              cannot both travel a full grid cell and settle inside one; a decaying one can.
      newton  the per-axis trust-region step g/|h| from `score_probe`, which reads the step
              size off the local curvature instead of being told it. This is the default and
              the variant reported in the paper.
    """
    R = R0
    s = np.deg2rad(step_deg)
    for _ in range(n_steps):
        if mode == "newton":
            g, h, _ = score_probe(u, R, encode_template, eps_deg)
            d = newton_direction(g, h, max_deg)
        else:
            g = score_gradient(u, R, encode_template, eps_deg)
            d = g / g.norm(dim=1, keepdim=True).clamp_min(1e-8) * s
            s = s * decay
        R = torch.bmm(R, so3_exp(d))
    return R


def chordal_deg(R_a, R_b):
    """Geodesic angle in degrees, for reporting only (arccos is not differentiable at 0)."""
    tr = torch.einsum("bij,bij->b", R_a, R_b)
    return torch.rad2deg(torch.arccos(((tr - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)))

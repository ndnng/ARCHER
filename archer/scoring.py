"""Reference-free scoring of particles against a volume, used by the refinement ladder.

The correlation is normalised PER SHELL, which is what makes it comparable across particles
of different defocus and different noise level: an unnormalised correlation is dominated by
the low shells, where every candidate agrees, so it discriminates poorly among poses.
"""
from __future__ import annotations

import torch

from archer.slicing import centered_slice_batch


@torch.no_grad()
def score_against(vol_ft, y_ft, ctf, grid, D, dev, shell_max=16, chunk=48):
    """Per-shell normalised correlation of each particle against every grid pose of vol_ft."""
    f = torch.fft.fftfreq(D, device=dev) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    sidx = torch.sqrt(fx ** 2 + fy ** 2).round().long().reshape(-1)
    tm = []
    for s in range(0, grid.shape[0], 512):
        tm.append(centered_slice_batch(vol_ft.cpu(), grid[s:s + 512].cpu(), D).to(dev))
    tm = torch.cat(tm, 0).reshape(grid.shape[0], -1)
    out = torch.zeros(y_ft.shape[0], grid.shape[0], device=dev)
    for k in range(1, min(shell_max, D // 2) + 1):
        m = sidx == k
        if m.sum() < 4:
            continue
        t = tm[:, m]
        tn = t.abs().pow(2).sum(1).sqrt().clamp_min(1e-20)
        for i in range(0, y_ft.shape[0], chunk):
            yk = (y_ft[i:i + chunk].reshape(-1, D * D)[:, m]
                  * ctf[i:i + chunk].reshape(-1, D * D)[:, m].to(torch.complex64))
            yn = yk.abs().pow(2).sum(1).sqrt().clamp_min(1e-20)
            out[i:i + chunk] += ((yk.real @ t.real.T) + (yk.imag @ t.imag.T)) / (
                yn[:, None] * tn[None, :])
    del tm
    torch.cuda.empty_cache()
    return out

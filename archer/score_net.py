"""U-Net score network for the optional Fourier-domain denoiser.

    s_theta(y_t, t, ctf) -> eps_pred        y_t, eps_pred: (N,D,D) complex64

Plain conv+ReLU+batchnorm blocks with skip connections and 2x2 down/up-convolutions,
following the measurement-conditioned design of Tivnan et al. The timestep is encoded by
an MLP and broadcast to constant-valued channels concatenated with the image channels,
rather than injected as a global conditioning vector (adaLN/FiLM). That keeps every input
the network sees spatially structured, and the CTF likewise enters as a (D,D) per-pixel
map concatenated as an input channel. There is deliberately no compressed side-channel
vector: a global CTF vector lets the network identify particles by their optics instead
of their content.

Used only by `archer.diffusion_head`; the reported two-channel model does not need it.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block1 = ConvBlock(in_ch, out_ch)
        self.block2 = ConvBlock(out_ch, out_ch)

    def forward(self, x):
        return self.block2(self.block1(x))


class PhysicsScoreNet(nn.Module):
    """y_t (N,D,D) complex64, t_idx (N,), ctf (N,D,D) real -> eps_pred (N,D,D) complex64.
    D must be divisible by 8 (3 downsampling levels)."""

    def __init__(self, D: int = 64, base_ch: int = 64, time_dim: int = 32, n_time_channels: int = 4):
        super().__init__()
        assert D % 8 == 0, "D must be divisible by 8 for 3 downsampling levels"
        self.D = D
        self.time_dim = time_dim
        self.n_time_channels = n_time_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, n_time_channels)
        )
        in_ch = 3 + n_time_channels  # real(y_t), imag(y_t), ctf, + broadcast time channels

        self.enc1 = DoubleConv(in_ch, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, 2, 1)  # predicted (real, imag) of eps

    def forward(self, y_t: torch.Tensor, t_idx: torch.Tensor, ctf: torch.Tensor) -> torch.Tensor:
        N, D, _ = y_t.shape
        t_emb = self.time_mlp(sinusoidal_embedding(t_idx, self.time_dim))            # (N, n_time_channels)
        t_maps = t_emb.view(N, self.n_time_channels, 1, 1).expand(-1, -1, D, D)        # constant-valued images

        x = torch.stack([y_t.real, y_t.imag, ctf], dim=1)                             # (N,3,D,D)
        x = torch.cat([x, t_maps], dim=1)                                              # (N,3+n_time_channels,D,D)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        out = self.out_conv(d1)  # (N,2,D,D)
        return torch.complex(out[:, 0], out[:, 1])


if __name__ == "__main__":
    torch.manual_seed(0)
    net = PhysicsScoreNet(D=64, base_ch=16)  # small for a fast self-test
    N = 4
    y_t = torch.randn(N, 64, 64, dtype=torch.complex64)
    ctf = torch.randn(N, 64, 64)
    t_idx = torch.randint(0, 1000, (N,))

    out = net(y_t, t_idx, ctf)
    print(f"[test 1] output shape: {tuple(out.shape)} dtype: {out.dtype} (expect (4,64,64) complex64)")
    assert out.shape == (N, 64, 64)
    assert out.dtype == torch.complex64

    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    opt.zero_grad()
    loss = (out.real ** 2 + out.imag ** 2).mean()
    loss.backward()
    n_zero_grad = sum(1 for p in net.parameters() if p.grad is None or p.grad.abs().sum().item() == 0)
    n_total = sum(1 for _ in net.parameters())
    print(f"[test 2] params with zero/missing grad after backward: {n_zero_grad}/{n_total} (expect 0)")
    assert n_zero_grad == 0, "every parameter should receive a gradient on a plain U-Net forward/backward"

    print("All physics_score_net.py self-tests PASSED.")

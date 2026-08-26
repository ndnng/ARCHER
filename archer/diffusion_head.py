"""Optional diffusion denoiser supplying a third input channel to the pose model.

The denoiser's output IMAGE becomes one more channel beside the raw and phase-flipped ones,
so the question is "does denoising make the image easier to pose". `restore_denoiser` rebuilds
it from a checkpoint; `null` is the shuffled-channel control.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from archer import paths
from archer.score_net import PhysicsScoreNet, sinusoidal_embedding


def cosine_abar(num_steps: int) -> torch.Tensor:
    """Cosine schedule for abar."""
    t = torch.linspace(0, 1, num_steps)
    s = 0.008
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(min=1e-6, max=1 - 1e-6)


class DiffusionDenoiseHead(nn.Module):
    """Randomly-initialised score net + the forward process it is trained against.

    Exposes two things to the trainer:
      `denoise(obs, ctf)`      -- (B,D,D) real, the extra input channel, at t = T-1
      `loss(clean_ft, ctf, snr)` -- the eps-prediction objective over the whole schedule
    """

    def __init__(self, noise_psd_pt: str, D: int = 64, base_ch: int = 64,
                 num_steps: int = 1000, wiener: float = 0.15, t_eval: int | None = None):
        super().__init__()
        self.net = PhysicsScoreNet(D=D, base_ch=base_ch)   # random init -- no checkpoint loaded
        self.D, self.num_steps, self.wiener = D, num_steps, wiener
        self.t_eval = num_steps - 1 if t_eval is None else int(t_eval)

        bank = torch.load(noise_psd_pt, map_location="cpu", weights_only=False)
        psd = torch.fft.ifftshift(bank["psd2d_full"].float())     # stored fftshifted
        self.register_buffer("shell_shape", psd / psd.mean())     # (D,D), mean 1
        self.register_buffer("abar", cosine_abar(num_steps))
        self.noise_floor = 1e-4
        # CONTROL. When set, the denoised channel is permuted across the batch, so it keeps its
        # marginal statistics and its full compute cost but loses all correspondence to the
        # particle it is attached to. Any gain that survives this is not coming from denoising.
        self.null = False
        assert self.shell_shape.shape[-1] == D, (
            f"noise PSD is at box {self.shell_shape.shape[-1]} but denoiser was built for D={D}")

    # ------------------------------------------------------------------ process
    def _H(self, ctf, t):
        w = (t.float() / max(self.num_steps - 1, 1)).view(-1, 1, 1)
        return (1.0 - w) + w * ctf

    def _sigma(self, t, total_var):
        nf = (1.0 - self.abar[t]).view(-1, 1, 1)
        return nf * total_var.view(-1, 1, 1) * self.shell_shape.unsqueeze(0) + self.noise_floor

    def _eps_pred(self, y_t, ctf, t):
        n = self.net
        N = y_t.shape[0]
        t_emb = n.time_mlp(sinusoidal_embedding(t, n.time_dim))
        t_maps = t_emb.view(N, n.n_time_channels, 1, 1).expand(-1, -1, self.D, self.D)
        x = torch.cat([torch.stack([y_t.real, y_t.imag, ctf], dim=1), t_maps], dim=1)
        e1 = n.enc1(x)
        e2 = n.enc2(n.pool(e1))
        e3 = n.enc3(n.pool(e2))
        b = n.bottleneck(n.pool(e3))
        d3 = n.dec3(torch.cat([n.up3(b), e3], dim=1))
        d2 = n.dec2(torch.cat([n.up2(d3), e2], dim=1))
        d1 = n.dec1(torch.cat([n.up1(d2), e1], dim=1))
        o = n.out_conv(d1)
        return torch.complex(o[:, 0], o[:, 1])

    # ------------------------------------------------------------------ interface
    def denoise(self, obs: torch.Tensor, ctf: torch.Tensor) -> torch.Tensor:
        """(B,D,D) observed -> (B,D,D) denoised, at the timestep our data actually occupies.

        Differentiable on purpose: the pose loss flows back through this channel, so the encoder
        gets to shape what the denoiser emphasises rather than being handed a fixed filter.
        """
        B = obs.shape[0]
        t = torch.full((B,), self.t_eval, dtype=torch.long, device=obs.device)
        y_t = torch.fft.fft2(obs)
        scale = y_t.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        eps = self._eps_pred(y_t / scale, ctf, t)
        H = self._H(ctf, t)
        # Wiener inverse, never 1/H: a bare division explodes at the CTF zeros, and the
        # resulting artefacts are large enough to invert a conclusion.
        y0 = (y_t / scale - eps) * H / (H ** 2 + self.wiener)
        out = torch.fft.ifft2(y0).real
        if self.null:
            out = out[torch.randperm(out.shape[0], device=out.device)]
        return out

    def loss(self, clean_ft: torch.Tensor, ctf: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        """Inverse-variance-weighted eps-prediction loss over the full schedule.

        clean_ft is the CTF-FREE central slice; the process applies H itself. snr is the
        episode's own per-particle value, so the noise level the denoiser trains against is the
        noise level the pose head sees -- not an independently chosen hyperparameter.
        """
        B = clean_ft.shape[0]
        dev = clean_ft.device
        t = torch.randint(0, self.num_steps, (B,), device=dev)

        # match the episode's scaling: it normalises the CTF-applied projection to unit real
        # variance, so y0 must carry that same per-particle factor for total_var to be right
        s = torch.fft.ifft2(clean_ft * ctf).real.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        y0 = clean_ft / s
        total_var = (self.D ** 2) / snr.clamp_min(1e-8)          # Parseval, see module docstring

        sigma = self._sigma(t, total_var)
        sd = (sigma / 2).clamp_min(0).sqrt()
        eps = torch.complex(torch.randn_like(sd) * sd, torch.randn_like(sd) * sd)
        y_t = self._H(ctf, t).to(torch.complex64) * y0 + eps

        scale = y_t.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        pred = self._eps_pred(y_t / scale, ctf, t)
        resid = pred - eps / scale
        # weight by inverse noise power, normalised per particle so the loss does not simply
        # track snr; the point of the weighting is RELATIVE emphasis across frequencies
        w = 1.0 / (sigma / scale.abs() ** 2).clamp_min(1e-8)
        w = w / w.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return ((resid.real ** 2 + resid.imag ** 2) * w).mean()


def restore_denoiser(st: dict, device="cpu", strict: bool = True):
    """Rebuild the denoiser a `raw_flip_diff` checkpoint needs, or return None.

    A three-channel checkpoint is useless without this: its third input channel IS the
    denoiser, so `make_input(..., mode="raw_flip_diff")` raises unless one is supplied.
    Every script that loads a checkpoint by `args["input_mode"]` should route through here
    rather than open-coding the reconstruction.

    Returns None for two-channel checkpoints, so callers can pass the result straight to
    `make_input(..., denoiser=...)` without branching.
    """
    targs = st["args"]
    if targs.get("input_mode", "raw_flip") != "raw_flip_diff":
        return None
    if st.get("denoiser") is None:
        msg = "checkpoint uses input_mode=raw_flip_diff but carries no denoiser state"
        if strict:
            raise SystemExit(f"FATAL: {msg}")
        return None

    psd = paths.resolve(targs["noise_psd"])
    paths.require(psd, "noise model recorded by the checkpoint")
    D = torch.load(psd, map_location="cpu", weights_only=False)["psd2d_full"].shape[-1]
    den = DiffusionDenoiseHead(noise_psd_pt=psd, D=D,
                               base_ch=targs["diff_head_base_ch"],
                               wiener=targs["diff_head_wiener"]).to(device).eval()
    den.load_state_dict(st["denoiser"])
    den.null = bool(targs.get("diff_head_null", False))
    return den

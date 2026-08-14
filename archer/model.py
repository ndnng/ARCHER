"""Reference-conditioned discriminative SO(3) classifier.

Three design choices carry the method, and each replaces an approach that was measured
to fail on cross-protein pose assignment:

  1. DISCRIMINATIVE, not generative. Scoring candidates with fixed analytic functions
     (correlation, FSC, likelihood) sits at chance across every rule tested. Here the
     score is a LEARNED inner product between an image embedding and a template
     embedding, trained end to end.

  2. CONTRASTIVE, not independent. Scoring each candidate in isolation never pushes
     competitors down. Here all candidates enter one softmax, so the gradient explicitly
     separates the true pose from every alternative.

  3. REFERENCE-RELATIVE, not absolute. Predicting an absolute rotation for an unseen
     protein is ill-posed: rotations are only meaningful against a frame, and a new
     protein has an arbitrary one. Templates rendered from the protein's own volume
     supply that frame, which is what lets a single model amortize across proteins.

Templates depend only on the volume, so they are rendered and encoded ONCE per episode and
shared by every particle in it. That is what makes conditioning affordable.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(min(8, cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(min(8, cout), cout)
        self.skip = (nn.Identity() if (cin == cout and stride == 1)
                     else nn.Conv2d(cin, cout, 1, stride, bias=False))

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


# Named capacity presets. Capacity is not the binding constraint here: a 69M-parameter
# model scores 0.701x the 19M one over 16 matched checkpoints, so "base" is the reported
# configuration and the larger presets exist for ablation rather than for accuracy.
SIZES = {
    #        width  embed  stages
    "small":  (64,   256,   4),
    "base":  (128,   512,   4),
    "large": (192,   768,   5),
    "xl":    (256,  1024,   5),
}


class ConvEncoder(nn.Module):
    """Residual CNN mapping (B,C,D,D) -> (B, embed_dim), L2-normalised.

    Width and depth are configurable via SIZES; see the note there on why capacity is not
    the binding constraint.
    """

    def __init__(self, in_ch=2, width=64, embed_dim=256, n_stages=4):
        super().__init__()
        chs = [width * min(2 ** i, 4) for i in range(n_stages)]
        # Stride the stem. An episode encodes hundreds of templates in one backward pass, and
        # a stride-1 stem holds its activation at full 64x64 resolution for every one of them
        # -- at width=128 and 1024 templates that single tensor is ~2 GB. Halving resolution
        # immediately cuts it 4x and costs essentially nothing at D=64, where the particle
        # already spans most of the box.
        layers = [nn.Conv2d(in_ch, chs[0], 5, 2, 2), nn.SiLU()]
        cin = chs[0]
        for c in chs:
            layers += [ConvBlock(cin, c, stride=2)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(cin, cin), nn.SiLU(), nn.Linear(cin, embed_dim),
        )
        self.embed_dim = embed_dim

    def forward(self, x):
        z = self.head(self.body(x))
        return F.normalize(z, dim=-1)


class RefConditionedPoseNet(nn.Module):
    """p(R | image, V) as a softmax over template embeddings.

    Two separate encoders rather than a Siamese pair: the image is noisy, CTF-modulated and
    2-channel, while a template is clean and 1-channel. Forcing shared weights across those
    very different input statistics buys nothing here, and applying each particle's own CTF to
    every template to make them comparable would destroy the per-episode template sharing that
    makes this affordable at all.
    """

    def __init__(self, size: str = "small", embed_dim=None, width=None, n_stages=None,
                 img_in_ch=2, learn_temperature=True, init_temperature=0.07):
        super().__init__()
        w, e, s = SIZES[size]
        width = width or w
        embed_dim = embed_dim or e
        n_stages = n_stages or s
        self.size, self.embed_dim = size, embed_dim
        self.img_enc = ConvEncoder(in_ch=img_in_ch, width=width,
                                   embed_dim=embed_dim, n_stages=n_stages)
        self.tmpl_enc = ConvEncoder(in_ch=1, width=width,
                                    embed_dim=embed_dim, n_stages=n_stages)
        self.logit_scale = nn.Parameter(
            torch.tensor(np.log(1.0 / init_temperature), dtype=torch.float32),
            requires_grad=learn_temperature,
        )

    def encode_templates(self, templates: torch.Tensor) -> torch.Tensor:
        """(K,1,D,D) clean projections -> (K,embed) . Call once per episode."""
        return self.tmpl_enc(templates)

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """(B,C,D,D) observed particles -> (B,embed)."""
        return self.img_enc(images)

    def logits(self, img_emb: torch.Tensor, tmpl_emb: torch.Tensor) -> torch.Tensor:
        # both are L2-normalised, so this is a cosine similarity scaled by 1/temperature
        return self.logit_scale.exp().clamp(max=100.0) * img_emb @ tmpl_emb.t()

    def forward(self, images, templates):
        return self.logits(self.encode_images(images), self.encode_templates(templates))


def geodesic_soft_target(cand_rots: torch.Tensor, true_rots: torch.Tensor,
                         sigma_deg: float) -> torch.Tensor:
    """(B,K) target distribution weighting candidates by geodesic proximity to the true pose.

    A one-hot target calls all 4,607 wrong grid points equally wrong, which is false: a
    candidate 8 deg away is nearly right and one 150 deg away is not. Training against a
    one-hot target shows exactly that symptom: top-1 accuracy climbs steadily while MEDIAN
    error stays pinned near chance, i.e. the model learns to find the peak but never learns
    the metric structure around it, so its mistakes are unboundedly bad.

    Weighting by exp(-theta^2 / 2 sigma^2) teaches that structure directly. sigma should be on
    the order of the grid spacing; much smaller degenerates to one-hot, much larger washes out
    the target.
    """
    tr = torch.einsum("kij,bij->bk", cand_rots, true_rots)
    theta = torch.rad2deg(torch.arccos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0)))
    w = torch.exp(-0.5 * (theta / sigma_deg) ** 2)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)


def soft_pose_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a soft target distribution."""
    return -(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def contrastive_pose_loss(logits, soft, neg_soft, lam: float = 0.05,
                          clamp_nats: float = 20.0):
    """Contrastive Flow Matching (Stoica et al., ICCV 2025) transposed to a pose classifier.

        L = CE(p, q) - lambda * CE(p, q_neg)

    WHY THE TRANSPOSITION IS TIGHT, rather than an analogy. DeltaFM's diagnosis is that
    conditional flows for different conditions OVERLAP, so the model emits an average of the
    possible outputs instead of a distinct mode; its fix is to repel each prediction from another
    sample's target. This scorer has the same pathology, and it is not accidental -- it is
    manufactured by the objective. The soft target q_k ~ exp(-theta^2 / 2 sigma^2) at sigma = 6
    deg on a 7.40 deg grid assigns a neighbouring cell exp(-0.76) = 0.47 of the true cell's
    weight, i.e. it explicitly trains the model NOT to distinguish adjacent rotations.

    That is measurable, and it has been measured. After curvature-scaled local refinement the
    residual error is 2.851 deg with per-axis std [1.86, 1.99, 2.11] -- isotropic -- a global
    bias of 1.7% of its magnitude, and an out-of-sample linear probe R^2 of -0.56 from the
    scorer's own features. The score field's maximum sits in the wrong place by an unpredictable
    couple of degrees because the field is FLAT there, and a flat peak is what an overlapping
    target teaches. No refiner can fix it; only a sharper landscape can.

    `neg_soft` is the negative's target distribution. Two choices are meaningful here and they
    test different things:
      batch  another particle's target, the literal DeltaFM negative. Faithful to the paper, but
             those targets are peaked at unrelated rotations that the model already separates,
             so it mostly repels things that are already apart.
      near   the same particle's target re-centred about one grid cell away. This is the
             adaptation to the failure mode actually measured, and it is the arm expected to
             matter.

    THE NEGATIVE TERM IS CLAMPED. -lambda*CE is unbounded below: driving p to zero on the
    negative's support sends CE to infinity and the loss to minus infinity. In practice the
    unit-norm embeddings and the tau^-1 <= 100 clamp bound it, but "in practice" is not a
    guarantee to leave running unattended for two days, so the negative cross-entropy is capped
    at `clamp_nats`. Reaching the cap is reported, because a run that sits at it is optimising
    the cap rather than the objective.
    """
    lp = torch.log_softmax(logits, dim=1)
    pos = -(soft * lp).sum(dim=1)
    neg_raw = -(neg_soft * lp).sum(dim=1)
    neg = neg_raw.clamp(max=clamp_nats)
    return (pos - lam * neg).mean(), pos.mean(), neg_raw.mean(), \
        float((neg_raw > clamp_nats).float().mean())


def offset_rotations(R: torch.Tensor, offset_deg: float) -> torch.Tensor:
    """Rotate each of (B,3,3) by exactly `offset_deg` about a uniformly random axis.

    Used to place the `near` contrastive negative one grid cell off the truth. The axis is
    random per sample and redrawn every step, so over training the repulsion is isotropic and
    cannot teach a preferred direction -- which would show up as exactly the global bias the
    residual probe measures at 1.7%.
    """
    import numpy as _np
    v = torch.randn(R.shape[0], 3, device=R.device, dtype=R.dtype)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
    th = float(_np.deg2rad(offset_deg))
    K = torch.zeros(R.shape[0], 3, 3, device=R.device, dtype=R.dtype)
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    I = torch.eye(3, device=R.device, dtype=R.dtype).expand_as(K)
    return torch.bmm(R, I + _np.sin(th) * K + (1 - _np.cos(th)) * (K @ K))


def pose_cross_entropy(logits: torch.Tensor, target_idx: torch.Tensor,
                       label_smoothing: float = 0.05) -> torch.Tensor:
    """Joint softmax over all candidate templates. This is the contrastive fix for defect 2.

    label_smoothing matches cryoPARES's 0.05 on its 294,912-way softmax; with a discretised
    target the nearest grid point is only approximately right, and smoothing stops the model
    being punished for putting mass on the true pose's immediate neighbours.
    """
    return F.cross_entropy(logits, target_idx, label_smoothing=label_smoothing)


@torch.no_grad()
def render_templates(vol_ft: torch.Tensor, rotmats: torch.Tensor, chunk: int = 512,
                     scale: float | None = None, centered: bool = True) -> torch.Tensor:
    """(K,1,D,D) real-space clean projections of one volume at the given rotations.

    `centered=True` rotates about the BOX CENTRE. The uncentred alternative rotates about
    voxel (0,0,0), which displaces every template by a pose-dependent shift -- measured at
    mean correlation +0.2013 to the true projection on a real EMPIAR-10409 map, versus
    +0.8387 when centred. It is retained only so that checkpoints trained under the
    uncentred convention stay reproducible. See `archer.slicing` for the full account.
    """
    from archer.slicing import centered_slice_batch, extract_central_slice_batch
    slicer = centered_slice_batch if centered else extract_central_slice_batch

    D = vol_ft.shape[-1]
    outs = []
    for i in range(0, rotmats.shape[0], chunk):
        ft = slicer(vol_ft, rotmats[i:i + chunk], D)
        img = torch.fft.ifft2(ft).real
        # A per-volume `scale` preserves inter-view contrast; per-image std normalisation
        # (the fallback) discards it. See `archer.volume_ops.volume_projection_scale`.
        img = img / (scale if scale is not None
                     else img.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
        outs.append(img)
    return torch.cat(outs, dim=0).unsqueeze(1)


def phase_flip(images: torch.Tensor, ctf: torch.Tensor) -> torch.Tensor:
    """Second input channel: F(img) * sign(CTF), inverse-transformed.

    CTF enters ONLY here, as pixel content. It is never handed to the network as a
    parameter vector: a `Linear(n_ctf_params, cond_dim)` side channel lets the network
    identify particles by their defocus instead of their pose, which inflates every
    within-dataset metric and transfers to nothing. Measured on real EMPIAR-10409
    particles, the raw and phase-flipped channels correlate at only 0.047, so this
    channel is genuinely new information rather than a duplicate of channel 0.
    """
    ft = torch.fft.fft2(images)
    return torch.fft.ifft2(ft * torch.sign(ctf)).real


def wiener_correct(images: torch.Tensor, ctf: torch.Tensor,
                   wiener_parameter: float = 0.15) -> torch.Tensor:
    """Wiener CTF correction, ported from cryoPARES `rfft_ctf.correct_ctf(mode='wiener')`.

    Why this channel exists. Phase flipping only fixes SIGNS, so where the CTF has no zero
    crossing in band it degenerates to multiplying by a constant -- a global sign flip that is
    trivially invertible and carries no information. Measured over 300 corpus structures:
    13% have ZERO in-band crossings and a raw-vs-flipped |correlation| of 0.647, 38% exceed 0.3, against
    0.047 on real 1.47 A/px CESPED data. The cause is the corpus, not the optics -- the D=64
    cache Fourier-crops every EMDB map to a fixed box, so large particles land at coarse voxel
    sizes (corpus median 5.55 A/px) where the CTF barely oscillates.

    Wiener division restores AMPLITUDES as well as signs, so it stays informative exactly
    where the phase flip dies.

    Follows cryoPARES's own post-processing: clamp back into the raw image's range and replace
    non-finite values, which matters because the denominator is small near CTF zeros.
    """
    ctf_sign = torch.sign(ctf)
    # sign()==0 exactly at a zero crossing would make the denominator vanish; cryoPARES relies
    # on nan_to_num afterwards, but avoiding the singularity outright is cheaper and safer.
    ctf_sign = torch.where(ctf_sign == 0, torch.ones_like(ctf_sign), ctf_sign)
    fimg = torch.fft.fft2(images)
    out = torch.fft.ifft2(fimg / (ctf + ctf_sign * wiener_parameter)).real
    lo = images.amin(dim=(-2, -1), keepdim=True)
    hi = images.amax(dim=(-2, -1), keepdim=True)
    out = torch.clamp(out, lo, hi)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


INPUT_MODES = {"raw_flip": 2, "raw_flip_wiener": 3, "raw_wiener": 2,
               "raw_flip_white": 3, "white_flip": 2, "raw_flip_diff": 3}

_WHITEN_CACHE = {}


def band_limit(imgs: torch.Tensor, radius: float) -> torch.Tensor:
    """Zero every Fourier coefficient beyond `radius` shells. radius <= 0 disables.

    cryoFIRE's `FrequencyMarchingMask` (src/mask.py:45) starts at radius 3 and adds one shell
    every N images, so the network fits the low-resolution envelope before it is asked to
    explain detail. It is applied to BOTH the particle and the template here: band-limiting only
    one side would change what the two encoders are being asked to match, which is a different
    (and unintended) experiment.
    """
    if radius is None or radius <= 0:
        return imgs
    D = imgs.shape[-1]
    f = torch.fft.fftfreq(D, device=imgs.device) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    m = (torch.sqrt(fx ** 2 + fy ** 2) <= radius).to(imgs.dtype)
    return torch.fft.ifft2(torch.fft.fft2(imgs) * m).real


def whiten_filter(D: int, noise_psd_pt: str, band=(2, 28), device="cpu") -> torch.Tensor:
    """1/sqrt(PSD) on the measured noise spectrum, band-limited. Cached per (D, path, band).

    WHY THIS EXISTS. A whitened matched filter recovers 83.8% of REAL 10409 particles to
    within 15 degrees (median 8.0 deg, true pose ranked #1 of 4608), while the learned model
    conditioned on the same map reaches 0.0512. The classical method's two ingredients are
    whitening by the measured noise PSD and band-limiting to 7-100 A; the network sees neither.
    So the information is demonstrably present in the whitened representation, and this makes
    that representation available to the encoder directly rather than asking it to rediscover
    a frequency-dependent reweighting from raw pixels.
    """
    key = (D, noise_psd_pt, band, str(device))
    if key in _WHITEN_CACHE:
        return _WHITEN_CACHE[key]
    bank = torch.load(noise_psd_pt, map_location="cpu", weights_only=False)
    psd = torch.fft.ifftshift(bank["psd2d_full"].float())      # stored fftshifted
    psd = psd / psd.mean()
    w = 1.0 / psd.clamp_min(1e-8).sqrt()
    f = torch.fft.fftfreq(D) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    r = torch.sqrt(fx ** 2 + fy ** 2)
    w = w * ((r >= band[0]) & (r <= band[1])).float()          # kill DC and beyond-band noise
    w = w.to(device)
    _WHITEN_CACHE[key] = w
    return w


def whiten(images: torch.Tensor, wfilt: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.fft2(images) * wfilt).real


def make_input(images: torch.Tensor, ctf: torch.Tensor,
               mode: str = "raw_flip", wfilt: torch.Tensor | None = None,
               denoiser: "torch.nn.Module | None" = None) -> torch.Tensor:
    """(B,D,D) + (B,D,D) -> (B,C,D,D) network input, each channel unit-variance.

    CTF enters ONLY here, as pixel content -- never as a parameter vector handed to the
    network. See `phase_flip` for why that pathway is excluded by construction.
    """
    if mode == "raw_flip":
        chans = [images, phase_flip(images, ctf)]
    elif mode == "raw_flip_wiener":
        chans = [images, phase_flip(images, ctf), wiener_correct(images, ctf)]
    elif mode == "raw_wiener":
        chans = [images, wiener_correct(images, ctf)]
    elif mode == "raw_flip_diff":
        # Third channel is a learned denoise (see diffusion_head.DiffusionDenoiseHead). It is
        # NOT detached: the pose loss flows back into the denoiser, so the encoder shapes what
        # the denoiser emphasises instead of receiving a fixed filter.
        if denoiser is None:
            raise ValueError("mode raw_flip_diff needs a denoiser (see diffusion_head)")
        chans = [images, phase_flip(images, ctf), denoiser.denoise(images, ctf)]
    elif mode in ("raw_flip_white", "white_flip"):
        if wfilt is None:
            raise ValueError(f"mode {mode} needs a whitening filter (see whiten_filter)")
        w = whiten(images, wfilt.to(images.device))
        chans = ([images, phase_flip(images, ctf), w] if mode == "raw_flip_white"
                 else [w, phase_flip(w, ctf)])
    else:
        raise ValueError(f"unknown input mode {mode}")
    x = torch.stack(chans, dim=1)
    return x / x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

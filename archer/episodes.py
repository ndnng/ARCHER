"""Cross-protein synthetic corpus: clean projections, real CTF parameters, real-PSD noise.

The corpus is clean synthetic signal carrying REAL anisotropic noise, so the model adapts
to physical noise rather than to a white-noise idealisation it will never meet on real data.

Forward model, applied in physical order:

    observed = IFFT( CTF(defocus_real) * FFT(clean_projection) )  +  noise(PSD_real)

Clean projections are gathered from a cache of D=64 FFT volumes (see `docs/DATASETS.md`, or
run `scripts/download_data.py corpus`, for how to build it) via
`archer.slicing.extract_central_slice_batch` -- the exact mathematical inverse of the
backprojector used everywhere else, so a projection is a gather rather than a render and is
essentially free.

Splitting is by STRUCTURE ID, never by particle: a model that has seen any particle of a
protein has seen its frame, so a particle-level split would not measure generalisation.
"""
from __future__ import annotations

import glob
import os
import os.path as osp
import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

# Location of the cached D=64 FFT volumes. Override with $ARCHER_FFT_CACHE, or pass
# `cache_dir=` explicitly. See docs/DATASETS.md -- the corpus is not shipped with the code.
FFT_CACHE = os.environ.get(
    "ARCHER_FFT_CACHE",
    osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "data", "fft_cache_normalized"),
)


# --------------------------------------------------------------------------- structures

def list_structures(cache_dir: Optional[str] = None) -> List[str]:
    """Structure IDs that have a completed D=64 cached FFT volume."""
    out = []
    cache_dir = cache_dir or FFT_CACHE
    for done in glob.glob(osp.join(cache_dir, "*_fftvol_D*_*.done")):
        pt = done[:-5] + ".pt"
        if osp.isfile(pt):
            m = re.match(r"(EMD-\d+)_fftvol", osp.basename(done))
            if m:
                out.append(m.group(1))
    return sorted(set(out))


def split_structures(structs: List[str], n_heldout: int, seed: int = 0):
    """Protein-level split. The held-out proteins are never seen in any form during training."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(structs))
    held = sorted(structs[i] for i in idx[:n_heldout])
    train = sorted(structs[i] for i in idx[n_heldout:])
    return train, held


def load_volume(struct_id: str, cache_dir: Optional[str] = None):
    """(vol_ft, vox_size) for a structure, or (None, None).

    vox_size matters: these cached volumes are Fourier crops of EMDB maps to a fixed D=64 box,
    so the Angstroms-per-pixel differs from structure to structure (mean ~4.48 A/px across
    this corpus). The CTF has to be evaluated on each structure's own frequency grid, or the
    defocus rings land at the wrong radii.
    """
    cache_dir = cache_dir or FFT_CACHE
    hits = sorted(glob.glob(osp.join(cache_dir, f"{struct_id}_fftvol_D*_*.pt")))
    if not hits:
        return None, None
    d = torch.load(hits[0], map_location="cpu", weights_only=False)
    return d["vol_ft"], float(d["vox_size"])


def load_volume_ft(struct_id: str, cache_dir: str = FFT_CACHE) -> Optional[torch.Tensor]:
    return load_volume(struct_id, cache_dir)[0]


# --------------------------------------------------------------------------- CTF

@dataclass
class Optics:
    voltage_kV: float = 300.0
    cs_mm: float = 2.7
    amp_contrast: float = 0.07
    pixel_size: float = 1.4718


def electron_wavelength(voltage_kV: float) -> float:
    """Relativistic electron wavelength in Angstrom."""
    v = voltage_kV * 1e3
    return 12.2639 / np.sqrt(v + 0.97845e-6 * v ** 2)


def ctf_2d(D: int, dfu, dfv, dfang_deg, optics: Optics, device) -> torch.Tensor:
    """(B,D,D) real CTF on the full uncentered fft2 grid. dfu/dfv in Angstrom, angle in deg."""
    dfu = torch.as_tensor(dfu, device=device, dtype=torch.float32).reshape(-1, 1, 1)
    dfv = torch.as_tensor(dfv, device=device, dtype=torch.float32).reshape(-1, 1, 1)
    ang = torch.deg2rad(torch.as_tensor(dfang_deg, device=device, dtype=torch.float32)
                        ).reshape(-1, 1, 1)

    f = torch.fft.fftfreq(D, d=optics.pixel_size, device=device)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    s2 = (fx ** 2 + fy ** 2).unsqueeze(0)
    aq = torch.atan2(fy, fx).unsqueeze(0)

    # astigmatic defocus at each frequency's azimuth
    df = 0.5 * (dfu + dfv) + 0.5 * (dfu - dfv) * torch.cos(2 * (aq - ang))

    lam = electron_wavelength(optics.voltage_kV)
    cs_A = optics.cs_mm * 1e7
    gamma = 2 * np.pi * (-0.5 * df * lam * s2 + 0.25 * cs_A * lam ** 3 * s2 ** 2)
    w = optics.amp_contrast
    # SIGN. Verified against an independent implementation (cryoPARES `compute_ctf`) on
    # matched optics; the opposite sign is its exact negative (corr -1.000000, phase-flip sign
    # agreement 0.0000). A global sign flip is invisible in synthetic work -- the particle is
    # generated and phase-flipped with the same CTF, so it cancels -- but inverts every real
    # particle's contrast, which makes phase-flipping real data actively destructive while
    # ignoring the CTF entirely appears to work.
    return -(np.sqrt(1 - w ** 2) * torch.sin(gamma) - w * torch.cos(gamma)).float()


class CTFBank:
    """Real per-particle defocus values sampled from a CESPED star file.

    Sampling real defocus rather than a synthetic prior means the zero-crossing structure the
    network sees -- which is what the phase-flipped channel encodes -- matches real data.
    """

    def __init__(self, star_fname: str, optics: Optional[Optics] = None, max_rows: int = 200000):
        import starfile
        d = starfile.read(star_fname)
        p = d["particles"] if isinstance(d, dict) else d
        if len(p) > max_rows:
            p = p.sample(max_rows, random_state=0)
        self.dfu = p["rlnDefocusU"].to_numpy(dtype=np.float32)
        self.dfv = p["rlnDefocusV"].to_numpy(dtype=np.float32)
        self.ang = p["rlnDefocusAngle"].to_numpy(dtype=np.float32)

        if optics is None:
            o = d["optics"] if isinstance(d, dict) else None
            optics = Optics(
                voltage_kV=float(o["rlnVoltage"].iloc[0]),
                cs_mm=float(o["rlnSphericalAberration"].iloc[0]),
                amp_contrast=float(o["rlnAmplitudeContrast"].iloc[0]),
                pixel_size=float(o["rlnImagePixelSize"].iloc[0]),
            )
        self.optics = optics

    def sample(self, n: int, rng: np.random.Generator):
        i = rng.integers(0, len(self.dfu), size=n)
        return self.dfu[i], self.dfv[i], self.ang[i]


# --------------------------------------------------------------------------- noise

class RealNoiseGenerator:
    """Colored Gaussian noise matching a measured 2D PSD, including its angular structure.

    Generating from the full 2D PSD rather than its radial average is the whole point: the
    radial average is what a white/isotropic model already captures, and the directional
    structure is exactly what it discards.

    Implementation whitens then recolors: white real-space noise -> FFT -> multiply by
    sqrt(PSD) -> IFFT. Taking the real part of the inverse transform guarantees a real image
    without having to hand-enforce Hermitian symmetry.
    """

    def __init__(self, psd_pt: str, device="cpu", use_radial_only: bool = False):
        bank = torch.load(psd_pt, map_location="cpu", weights_only=False)
        psd = bank["psd2d_full"].float()                     # fftshifted
        if use_radial_only:
            psd = self._radialize(psd)
        psd = torch.fft.ifftshift(psd)                       # back to fft2 convention
        psd = psd / psd.mean()                               # unit average power
        self.amp = torch.sqrt(psd).to(device)
        self.box = self.amp.shape[-1]
        self.device = device

    @staticmethod
    def _radialize(psd_shifted: torch.Tensor) -> torch.Tensor:
        d = psd_shifted.shape[-1]
        yy, xx = torch.meshgrid(torch.arange(d), torch.arange(d), indexing="ij")
        r = torch.sqrt((yy - d // 2).float() ** 2 + (xx - d // 2).float() ** 2).round().long()
        out = torch.zeros_like(psd_shifted)
        for k in range(int(r.max()) + 1):
            m = r == k
            if m.any():
                out[m] = psd_shifted[m].mean()
        return out

    def sample(self, n: int, D: int, generator=None) -> torch.Tensor:
        """(n,D,D) real noise with unit variance and the measured spectral shape."""
        assert D == self.box, f"noise PSD was measured at box {self.box}, asked for {D}"
        w = torch.randn(n, D, D, device=self.device, generator=generator)
        nz = torch.fft.ifft2(torch.fft.fft2(w) * self.amp).real
        return nz / nz.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


# --------------------------------------------------------------------------- episodes

class ProteinEpisodeDataset(torch.utils.data.Dataset):
    """One item = one protein with `n_particles` synthetic views of it.

    Batching by protein is what makes reference conditioning affordable: the template bank
    depends only on the volume, so it is rendered once per episode and shared by every
    particle in it.
    """

    def __init__(self, struct_ids: List[str], noise_psd_pt: str, ctf_star: str,
                 n_particles: int = 32, snr_range=(0.02, 0.30),
                 cache_dir: str = FFT_CACHE, seed: int = 0, epoch_len: Optional[int] = None,
                 norm_mode: str = "per_image", rotcube: bool = False,
                 centered: bool = True):
        self.struct_ids = list(struct_ids)
        self.cache_dir = cache_dir
        self.n_particles = n_particles
        self.snr_range = snr_range
        self.seed = seed
        self.epoch_len = epoch_len or len(self.struct_ids)
        self._noise_pt = noise_psd_pt
        self._ctf_star = ctf_star
        self._noise = None
        self._ctf = None
        # per_image divides every projection by its OWN std, which discards inter-view contrast
        # (measured 3.34x spread, CV 0.225, across 256 views of one protein) -- a real pose cue.
        # per_volume uses ONE constant per volume; see `archer.volume_ops`.
        self.norm_mode = norm_mode
        self.rotcube = rotcube
        # Rotate about the box CENTRE. False reproduces the original uncentred behaviour, in
        # which every projection is displaced by a pose-dependent shift; that cancels between
        # particle and template within a synthetic experiment but makes real particles
        # incomparable. Kept only for reproducing pre-fix checkpoints.
        self.centered = centered
        self._scale_cache = {}

    def _lazy(self):
        # built per worker process, not pickled across the fork
        if self._noise is None:
            self._noise = RealNoiseGenerator(self._noise_pt, device="cpu")
        if self._ctf is None:
            self._ctf = CTFBank(self._ctf_star)

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, i):
        from scipy.spatial.transform import Rotation as Rot
        self._lazy()
        rng = np.random.default_rng(self.seed * 1_000_003 + i)

        sid = self.struct_ids[rng.integers(0, len(self.struct_ids))]
        vol_ft, vox = load_volume(sid, self.cache_dir)
        if vol_ft is None:
            sid = self.struct_ids[0]
            vol_ft, vox = load_volume(sid, self.cache_dir)
        D = vol_ft.shape[-1]
        B = self.n_particles

        R = torch.from_numpy(Rot.random(B, random_state=int(rng.integers(0, 2**31 - 1)))
                             .as_matrix()).float()

        if self.rotcube:
            # Verified composition: projecting a cube-rotated volume at R equals projecting the
            # original at R@Q (measured corr 1.0000, scripts/verify_volume_ops.py). Expected
            # to be near-neutral here since poses are already sampled uniformly; its only real
            # target is any deposited-frame bias in EMDB orientations.
            from archer.volume_ops import CUBE_ROTATIONS, rotate_volume_cube
            k = int(rng.integers(0, 24))
            if k:
                Q = torch.from_numpy(CUBE_ROTATIONS[k]).float()
                vol_ft = torch.fft.fftn(rotate_volume_cube(torch.fft.ifftn(vol_ft).real, k))
                R = torch.bmm(R, Q.expand(B, 3, 3))

        from archer.slicing import centered_slice_batch, extract_central_slice_batch

        slicer = centered_slice_batch if self.centered else extract_central_slice_batch
        clean_ft = slicer(vol_ft, R, D)                               # (B,D,D) complex

        dfu, dfv, ang = self._ctf.sample(B, rng)
        # real defocus values, but evaluated on THIS structure's frequency grid
        optics = Optics(voltage_kV=self._ctf.optics.voltage_kV,
                        cs_mm=self._ctf.optics.cs_mm,
                        amp_contrast=self._ctf.optics.amp_contrast,
                        pixel_size=vox)
        ctf = ctf_2d(D, dfu, dfv, ang, optics, device="cpu")

        sig_ft = clean_ft * ctf
        sig = torch.fft.ifft2(sig_ft).real
        sig = sig / sig.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

        snr = torch.from_numpy(
            rng.uniform(self.snr_range[0], self.snr_range[1], size=B).astype(np.float32)
        ).reshape(-1, 1, 1)
        noise = self._noise.sample(B, D)
        obs = sig + noise / snr.sqrt()

        return {
            "struct_id": sid,
            "vol_ft": vol_ft,
            "vox_size": vox,
            "images": obs.float(),
            "ctf": ctf.float(),
            "rotmats": R,
            "snr": snr.reshape(-1),
            # The CTF PARAMETERS that generated `ctf`, as regression targets for the CTF head.
            # Additive: every existing consumer indexes this dict by key and ignores extras.
            "dfu": torch.from_numpy(np.asarray(dfu, dtype=np.float32)),
            "dfv": torch.from_numpy(np.asarray(dfv, dtype=np.float32)),
            "dfang": torch.from_numpy(np.asarray(ang, dtype=np.float32)),
        }


def collate_episode(batch):
    """Episodes are already batched internally; the loader carries them one at a time."""
    assert len(batch) == 1, "use batch_size=1; the episode itself is the batch"
    return batch[0]

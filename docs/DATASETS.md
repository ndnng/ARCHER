# Datasets

No dataset ships with this repository. Everything below is public and fetched separately;
`scripts/download_data.py` is the entry point.

```bash
python scripts/download_data.py list      # what exists, and where it would go
python scripts/download_data.py verify    # what you already have
```

Two environment variables control every path. Set them once:

```bash
export ARCHER_CESPED_ROOT=/scratch/cesped              # evaluation
export ARCHER_FFT_CACHE=/scratch/fft_cache_normalized  # training
```

---

## 1. CESPED — the evaluation benchmark

Real particles with RELION consensus poses, distributed by the
[CESPED benchmark](https://github.com/rsanchezgarc/cesped). Needed only to reproduce the
evaluation numbers; the released weights already exist.

| target | EMPIAR | symmetry | particles | box | Å/px | chance |
|---|---|---|---|---|---|---|
| 10166 | EMPIAR-10166 | C1 | 238,631 | 284 | 1.5025 | 120° |
| 10280 | EMPIAR-10280 | C2 | 459,504 | 182 | 1.4896 | 97° |
| 10409 | EMPIAR-10409 | C1 | 406,001 | 136 | 1.4718 | 120° |
| 10648 | EMPIAR-10648 | D2 | 234,956 | 222 | 1.4972 | 90° |
| 11120 | EMPIAR-11120 | C1 | 388,039 | 232 | 1.5134 | 120° |

About 330 GB for all five. **Start with 10409** — it is the smallest at 29 GB and carries
most of the quoted results.

```bash
pip install cesped
python scripts/download_data.py cesped --targets 10409
```

The **chance** column is per target and is not decorative. A point group of order |G| lets a
random pose land nearer some symmetry-equivalent copy, so the chance level is 120° for C1,
97° for C2 and 90° for D2. Quoting one global chance line across targets of different
symmetry misstates every symmetric target.

Each target directory holds `particles_{0,1}.{star,mrcs}` and `info_{0,1}.json`. The two
halves are an independent split: **build the reference map from one half and score particles
from the other**, or the confidence is reading back its own map.

## 2. The training corpus — ~3,400 EMDB maps

Cross-protein training uses clean projections gathered from cached D=64 FFT volumes, with
real CTF parameters and real measured noise applied on top. About 7 GB when cached.

This one is **built, not downloaded**. A cached FFT volume is a lossy, box-specific
derivative of a public EMDB map; rebuilding from source keeps the provenance intact and lets
you change the box size, which is the parameter most worth changing.

Each entry is one file plus a marker:

```
EMD-<id>_fftvol_D64_<mapname>.pt      dict: {"vol_ft": (D,D,D) complex64, "vox_size": float}
EMD-<id>_fftvol_D64_<mapname>.done    empty marker; a .pt without one is ignored
```

`vol_ft` is in the **uncentred FFT convention** (`torch.fft.fftn`, no `fftshift`) with the
density at the box centre, indexed `[z, y, x]`. `vox_size` is the Å/px of the cropped box and
differs per structure — the corpus spans roughly 2–10 Å/px with a median near 5.38 — so the
CTF is evaluated on each structure's own frequency grid. `archer.episodes.load_volume` is the
contract; `scripts/verify_volume_ops.py` checks a cache is readable and the rotation
conventions hold.

**The split is by structure ID, never by particle.** A model that has seen any particle of a
protein has seen its frame, so a particle-level split does not measure generalisation at all.
The released weights used 3,430 entries as 3,330 train / 100 held-out.

## 3. Noise models — shipped

`data/noise_model_D64.pt` and `data/noise_model_D128.pt` are small and included. They were
measured from 4,000 real EMPIAR-10409 particles with two independent estimators (full-box and
corner-patch), because each has a failure mode the other does not:

| finding | value | consequence |
|---|---|---|
| estimators agree where noise dominates | ratio 0.953 above 0.15 cyc/px | the model is valid |
| signal contaminates the full-box estimate | below ~0.08 cyc/px | use the corner estimate |
| angular anisotropy | median 0.0117 | negligible; a radial model discards nothing |
| radial shape | **U-shaped, 3.03× max/min** | white noise would be badly wrong |
| radial shape within the D=64 band | 1.87× (2.7 dB) | still strongly non-white |

The D=64 model is built from the **native-box corner estimate resampled onto the D=64
frequency grid**, not measured directly at D=64: at D=64 the corner patch shrinks to 16 px
where the Hann window dominates, and the full-box estimate's normalising shell is
signal-contaminated. Measuring natively and resampling avoids both.

Rebuild with `scripts/measure_real_noise_psd.py` then `scripts/build_noise_model_D64.py`.

## Licensing

EMPIAR and EMDB entries carry their own terms, per entry. This repository redistributes
none of them.

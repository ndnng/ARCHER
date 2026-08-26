# Datasets

No dataset ships with this repository. Set two paths, then fetch what you need:

```bash
export ARCHER_CESPED_ROOT=/scratch/cesped              # evaluation
export ARCHER_FFT_CACHE=/scratch/fft_cache_normalized  # training
```

## 1. Training corpus — EMDB half maps

The corpus is defined by a metatable, one EMDB id per row:

| file | rows | what |
|---|---|---|
| `data/archer_train.csv` | 3,330 | training structures |
| `data/archer_heldout.csv` | 100 | held-out structures, never seen in any form |

```csv
id
EMD-0153
EMD-0243
...
```

The split is by **structure ID, never by particle** — a model that has seen any particle of a
protein has seen its frame. It is reproducible from the id list alone via
`archer.episodes.split_structures(ids, n_heldout=100, seed=0)`.

Build the cache:

```bash
python scripts/prepare_corpus.py --data-list-path data/archer_train.csv --save-dir $ARCHER_FFT_CACHE
python scripts/prepare_corpus.py --data-list-path data/archer_heldout.csv --save-dir $ARCHER_FFT_CACHE
```

Downloads each `half_map_1` from EMDB, Fourier-crops it to D=64 and writes:

```
EMD-<id>_fftvol_D64_half_map_1.pt      {"vol_ft": (D,D,D) complex64, "vox_size": float}
EMD-<id>_fftvol_D64_half_map_1.done    marker written last; a .pt without one is ignored
```

`vol_ft` is uncentred (`torch.fft.fftn`, no `fftshift`), density at the box centre, indexed
`[z,y,x]`. `vox_size` is the Å/px of the cropped box and differs per structure — the corpus
spans roughly 2–10 Å/px — so the CTF is evaluated on each structure's own frequency grid.

Resumable: re-running skips entries that already have a `.done`. `--limit N` does a few first,
`--num-workers` controls download concurrency, `--D` changes the box. About 7 GB at D=64;
`scripts/verify_volume_ops.py` checks a cache is readable and the conventions hold.

To train on your own structures, write your own CSV with an `id` column.

## 2. CESPED — the evaluation benchmark

Real particles with RELION consensus poses, from the
[CESPED benchmark](https://github.com/rsanchezgarc/cesped). Needed only to reproduce the
evaluation; the released weights already exist.

| target | symmetry | particles | box | Å/px | chance |
|---|---|---|---|---|---|
| 10166 | C1 | 238,631 | 284 | 1.5025 | 120° |
| 10280 | C2 | 459,504 | 182 | 1.4896 | 97° |
| 10409 | C1 | 406,001 | 136 | 1.4718 | 120° |
| 10648 | D2 | 234,956 | 222 | 1.4972 | 90° |
| 11120 | C1 | 388,039 | 232 | 1.5134 | 120° |

```bash
pip install cesped
python scripts/download_data.py cesped --targets 10409
```

About 330 GB for all five; **start with 10409**, the smallest at 29 GB. Each target directory
holds `particles_{0,1}.{star,mrcs}` and `info_{0,1}.json`.

Two things the **chance** column and the halves are there to prevent: a point group of order
|G| lets a random pose land nearer a symmetry-equivalent copy, so one global chance line
misstates every symmetric target; and the two halves are an independent split, so build the
reference from one half and score particles from the other.

## 3. Noise models — shipped

`data/noise_model_D64.pt` and `data/noise_model_D128.pt` are small and included. Measured from
4,000 real EMPIAR-10409 particles. The radial profile is U-shaped, 3.03× max/min (1.87× within
the D=64 band), so a white-noise model would be badly wrong. Angular anisotropy is negligible
(median 0.0117), so a radial model discards nothing.

The D=64 model is resampled from the native-box corner estimate rather than measured at D=64,
where the corner patch shrinks to 16 px and the full-box estimate's normalising shell is
signal-contaminated. Rebuild with `scripts/measure_real_noise_psd.py` then
`scripts/build_noise_model_D64.py`.

## Licensing

EMPIAR and EMDB entries carry their own terms, per entry. This repository redistributes none
of them — the metatables list ids, not data.

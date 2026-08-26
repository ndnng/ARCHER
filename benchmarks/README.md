# Benchmarks

Scripts for every external comparison in the paper. Scripts only — no results.

```
benchmarks/
  common/env.sh        paths and helpers, in one file
  smoke.sh             checks every script runs (no external tools needed)
  archer/              our own arm
  cryopares/           supervised, trained per target
  cryofastar/          feed-forward
  cryodrgn/            ab-initio, per-dataset optimisation
  cryofm/              map restoration (not a pose method)
  classical/           matched filter, no training
  cesped_official/     CESPED's own evaluator
```

## Setup

```bash
export ARCHER_CESPED_ROOT=/path/to/cesped
export ARCHER_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh
export ARCHER_BENCH_ROOT=/path/for/outputs
export ARCHER_RELION_BIN=/path/to/relion/bin
# per-method envs: see common/env.sh

bash benchmarks/archer/01_run.sh 10409
sbatch benchmarks/cryopares/02_infer.sh
bash benchmarks/smoke.sh          # verify everything runs
```

`DRY_RUN=1` prints each command instead of running it. SLURM headers carry no
`--partition/--qos/--account`; add your own.

## Scripts

Run `archer/01_run.sh` first — `classical/` and `cesped_official/` use its reference map.
Order within cryopares: `00 → 01 → 02 → {03, 04, 05}`.

| script | does |
|---|---|
| `archer/01_run.sh` | reference from half 1, pose half 0. `N=` `N_REF=` `ITERS=` |
| `cryopares/00_prepare.py` | merge the two CESPED half star files into one |
| `cryopares/01_train.sh` | train on one target; prints wall clock. `EPOCHS=` |
| `cryopares/02_infer.sh` | pose both halves, `--model_halfset matchingHalf` |
| `cryopares/03_reconstruct.sh` | RELION reconstruction, each half separately. `SYM=` |
| `cryopares/04_transfer.sh` | 4×4 model-target × particle-target, network only |
| `cryopares/05_score_unseen.py` | score all arms on particles cryoPARES never trained on |
| `cryofastar/01_stage.py` | particles → CryoFastAR arrays (also used by cryodrgn) |
| `cryofastar/02_run.sh` | stage → infer → score, on 10076 and 10028 |
| `cryofastar/03_score.py` | symmetry-aware error vs deposited poses, with chance anchor |
| `cryofastar/04_setsize_control.sh` | 10028 and 10076 at matched particle count |
| `cryodrgn/convert.py` | staged arrays → `particles.mrcs` + `ctf.pkl` |
| `cryodrgn/01_abinitio.sh` | one (target, N) cell. `N=` `EPOCHS=` |
| `cryodrgn/02_particle_sweep.sh` | 4 targets × {8k, 100k} |
| `cryofm/01_denoise.sh` | `cfm denoise` on a half-map pair (takes a directory) |
| `classical/01_global_search.sh` | matched filter over the grid. `REF=` `N=` `D=` `HP=` |
| `cesped_official/01_evaluate.sh` | CESPED metrics on a star file. `PRED=` `MASK_CACHE=` |

## Which script produces which paper result

| paper item | method | script |
|---|---|---|
| Fig. 2, Fig. 4 | classical | `classical/01_global_search.sh` |
| Fig. 3 | cryoFM | `cryofm/01_denoise.sh` |
| Fig. 9 | cryoPARES, classical | `cryopares/02_infer.sh`, `classical/01_global_search.sh` |
| Supp. Fig. S2 | CryoFastAR | `cryofastar/04_setsize_control.sh` |
| Supp. Fig. S3 | cryoPARES, classical | `cryopares/02_infer.sh`, `classical/01_global_search.sh` |
| `tab:cpunseen` | cryoPARES | `cryopares/05_score_unseen.py` |
| `tab:cparestime` | cryoPARES | `cryopares/01_train.sh` |
| `tab:transfer` | cryoPARES | `cryopares/04_transfer.sh` |
| `tab:maptargets` | cryoPARES | `cryopares/03_reconstruct.sh` + `cesped_official/01_evaluate.sh` |
| `tab:rho2`, `tab:sweep`, `tab:ambiguity` | classical | `classical/01_global_search.sh` |
| cryoDRGN scaling | cryoDRGN | `cryodrgn/02_particle_sweep.sh` |

## How the comparisons stand

| method | how it compares |
|---|---|
| cryoPARES | trained on the dataset it is scored on, full box, with local refinement. Expected to win on its own target; ARCHER is zero-shot on the same particles. |
| CryoFastAR | closest in kind — neither optimises per dataset. Its release needs a small patch to run on data it did not ship. |
| cryoDRGN | solves a harder problem (no reference). At 8,000 particles it is at chance; at ~100,000 it beats our network on the C1 targets. |
| classical | same reference, same grid, no parameters. Isolates what amortisation buys. |
| cryoFM | not a pose method. Map panels only — restore every arm or none. |

Three rules the scripts enforce: every arm gets the same seeded particle draw
(`01_stage.py` verifies its poses against `conventions.pose_from_star`); symmetry is applied
when scoring (10280 is C2, 10648 is D2, and an unsymmetrised geodesic charges a correct answer
as ~180 deg); and every number is reported beside chance and the grid floor. Where a reference
is needed it comes from half 1 and half 0 is scored, so no particle is scored against a map it
helped build.

A null from the classical baseline is a pipeline bug until proven otherwise — run
`python pipeline.py verify` before believing a low number from any arm.

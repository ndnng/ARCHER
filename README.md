# ARCHER

**A**mortized **R**eferen**C**e-conditioned **H**i**ER**archical pose estimation for
single-particle cryo-EM.

Pose assignment is normally solved anew for every dataset: iterative refinement restarts from
scratch, and learned estimators store the molecule in their weights. ARCHER learns the
operation once, across 3,330 protein structures, by supplying the reference volume as an
**input** rather than absorbing it into the parameters — so a single set of weights poses
particles of proteins it has never seen, with no retraining.

On 100 held-out structures it reaches a median angular error of **5.0°**; on experimental
particles, **2.5°**.

---

## Install

```bash
git clone https://github.com/ndnng/ARCHER.git
cd ARCHER
pip install -r requirements.txt
```

PyTorch with CUDA is required — the model is not usable on CPU at realistic particle counts.

The checkpoints are hosted outside git. Fetch them with:

```bash
python scripts/download_weights.py --list     # what exists
python scripts/download_weights.py            # the reported model
python scripts/download_weights.py --verify   # checksum what you have
```

Each download is checked against the sha256 in `weights/MANIFEST.json`, and a file that
fails is deleted rather than kept — a truncated checkpoint loads fine and gives wrong
answers, which is worse than no checkpoint.

## Quick start

```bash
# 1. weights and datasets (neither ships with the code)
python scripts/download_weights.py

# 2. datasets -- see docs/DATASETS.md
python scripts/download_data.py list
pip install cesped && python scripts/download_data.py cesped --targets 10409

# 3. check the geometry conventions on your machine BEFORE trusting any number
python pipeline.py verify

# 4. pose real particles with the released weights
python scripts/assign_poses.py \
    --ckpt weights/archer_base_2M.pt \
    --star  $ARCHER_CESPED_ROOT/10409/particles_0.star \
    --particles_dir $ARCHER_CESPED_ROOT/10409 \
    --ref_map <a reconstruction of the target> \
    --out poses.json
```

**Run `pipeline.py verify` first, and read what it prints.** Convention errors — rotation
origin, CTF sign, shift sign — are the dominant failure mode in this kind of pipeline, and
every one of them is invisible in a synthetic self-test: the particle and the template pick
up the same distortion and it cancels. They only bite against real particles, where they can
drive a result all the way to chance. `verify` runs the checks that cross that boundary.

## What is in here

```
archer/
  model.py           the reference-conditioned contrastive classifier
  slicing.py         central-slice extraction and Wiener backprojection, one convention
  conventions.py     geometry, CTF and shift conventions -- the single source of truth
  so3_grid.py        HEALPix SO(3) grid, nearest-grid assignment, measured spacing
  episodes.py        cross-protein episodes: clean projections + real CTF + real-PSD noise
  refine.py          SO(3) geometry and the curvature-based local refinement step
  scoring.py         per-shell normalised correlation against a volume
  symmetry.py        symmetry-aware geodesic error and point-group handling
  augment.py         appearance and pose-equivariant geometric augmentation
  volume_ops.py      per-volume normalisation, exact 24-fold cube rotations
  diffusion_head.py  optional denoising channel (see "the diffusion channel" below)
  score_net.py       U-Net score network used only by that channel
  cryodrgn_io.py     read cryoDRGN-format particles into these conventions

scripts/             training, inference, evaluation, baselines, benchmarks
weights/             MANIFEST.json (the checkpoints themselves live outside git)
data/                measured noise models (small; the datasets are not here)
assets/              benchmark metadata
docs/                dataset preparation
pipeline.py          single entry point: verify / train / pose / refine
```

## How it works

```
  particle image ──► image encoder ──────────► u  ─┐
   [raw, phase-flipped] 2ch                        ├─► cosine / temperature
  volume V ──► central slices on SO(3) grid ──► v ─┘        │
                   (rendered once per episode)               ▼
                                                 joint softmax over the grid
```

Three choices carry the method, and each replaces something measured to fail:

1. **Discriminative, not generative.** Fixed analytic scorers — correlation, FSC, likelihood
   — sit at chance on cross-protein pose assignment. The score here is a learned inner
   product, trained end to end.
2. **Contrastive, not independent.** Scoring candidates in isolation never pushes competitors
   down. All candidates enter one softmax.
3. **Reference-relative, not absolute.** An absolute rotation for an unseen protein is
   ill-posed — rotations are only meaningful against a frame, and a new protein's frame is
   arbitrary. Templates rendered from the protein's own volume supply it.

Templates depend only on the volume, so they are rendered and encoded **once per episode** and
shared by every particle in it. That is what makes conditioning affordable.

Inference on a new protein: crude V₀ → pose every particle in one forward pass → reconstruct →
re-pose → iterate. The expensive exhaustive E-step of iterative refinement is replaced by an
amortized forward pass that generalises across proteins.

## Released weights

| file | input | steps | notes |
|---|---|---|---|
| `weights/archer_base_2M.pt` | 2-channel (raw + phase-flipped) | 2,000,000 | **the reported model** |
| `weights/archer_base_diffusion.pt` | 3-channel (+ denoised) | 1,348,797 | ablation, see below |

Both are inference checkpoints: the Adam moments are stripped, which is two thirds of the
file. Re-export your own with `scripts/export_checkpoint.py`.

They are not in this repository — `scripts/download_weights.py` fetches them and verifies the
checksums recorded in `weights/MANIFEST.json`.

### The diffusion channel

`--input_mode raw_flip_diff` adds a jointly-trained denoiser as a third input channel. Be
precise about what it buys: it improves fine precision **on held-out synthetic proteins**, and
on **experimental** particles it is not distinguishable from the two-channel model — pose
medians on EMPIAR-10409 agree to 0.01°, reconstructions to 0.001 Å, and it does not improve
junk rejection or noise robustness. The two-channel model is the one to use unless you are
reproducing the ablation.

## Reproducing the evaluation

```bash
python scripts/eval_arms_cesped.py      --targets 10409   # our arms
python scripts/classical_global_search.py ...             # matched-filter baseline
python scripts/cesped_official_eval.py  ...               # CESPED's own metric
python scripts/junk_rejection.py        --target 10409    # confidence vs junk (AUROC)
python scripts/compute_pooled_fsc.py                      # pooled FSC across targets
```

Two habits the code enforces, and the reasons they exist:

- **Every number carries anchors on the same scale.** Chance below, and the grid's own
  discretisation floor above — no model can beat the grid it chooses from. An unanchored
  angular error is not interpretable.
- **A null from a global-search baseline is a pipeline bug until proven otherwise.** An early
  version of `classical_global_search.py` returned chance and appeared to show that real data
  does not support global pose search. It did not: an uncentred extractor, an inverted CTF
  sign and a wrongly-signed shift, any one of which nulls the comparison on its own. That is
  what `pipeline.py verify` exists to catch.

## Training

```bash
python scripts/train.py \
    --noise_psd data/noise_model_D64.pt \
    --ctf_star  <a star file supplying real defocus parameters> \
    --size base --input_mode raw_flip
```

Needs the D=64 corpus (`docs/DATASETS.md`). The split is by **structure ID, never by
particle**: a model that has seen any particle of a protein has seen its frame.

Capacity is not the binding constraint — a 69M-parameter model scores 0.701× the 19M one over
16 matched checkpoints — so `--size base` is the reported configuration.

## Citation

```bibtex
@article{archer,
  title   = {Amortized reference-conditioned pose estimation for single-particle cryo-EM},
  author  = {...},
  journal = {...},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`. The datasets are not covered by it: EMPIAR and EMDB entries carry their
own terms, per entry, and none are redistributed here.

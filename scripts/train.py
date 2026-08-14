#!/usr/bin/env python
"""Train ARCHER on the cross-protein synthetic corpus.

The question the training run answers is whether a LEARNED, CONTRASTIVE,
REFERENCE-CONDITIONED scorer beats chance at per-particle pose discrimination on proteins
it has never seen. Fixed analytic scorers (correlation, FSC, likelihood) sit at
frac_random_beaten 0.49-0.55 against a chance level of 0.50 on the same data; this changes
three things -- learned instead of fixed, joint softmax instead of independent scoring,
reference-conditioned instead of absolute -- and reports the same metric so the numbers
stay directly comparable.

Every eval number carries two anchors on the same scale: chance (0.5, or ~130 deg) below,
and the SO(3) grid's own discretisation floor above, since no model can beat the grid it
chooses from.

    python scripts/train.py --noise_psd data/noise_model_D64.pt --ctf_star <star>

See docs/DATASETS.md for the corpus, and README.md for the configuration that produced the
released weights.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.episodes import ProteinEpisodeDataset, collate_episode, list_structures, split_structures  # noqa: E402
from archer.model import (INPUT_MODES, RefConditionedPoseNet, contrastive_pose_loss,  # noqa: E402
                   geodesic_soft_target, offset_rotations,
                   band_limit, make_input, pose_cross_entropy, render_templates,
                   soft_pose_loss, whiten_filter)
from archer.so3_grid import geodesic_deg, grid_spacing_deg, nearest_grid_index, so3_grid_rotmats  # noqa: E402
from archer.symmetry import estimate_symmetry_ops, symmetrized_soft_target, verify_ops  # noqa: E402


# Rotation origin for BOTH the episode data and the templates. They must always agree:
# a mismatch would make the task unsolvable rather than merely shifted. Set once in main().
CENTERED = True
# Current frequency-marching radius; 0 disables. Set per step in the training loop and read by
# the eval helper so particles and templates always see the same band.
MARCH_R = 0

# Whitening filter for the *_white input modes; built once in main(), None otherwise.
WFILT = None
# From-scratch diffusion denoiser supplying the third input channel under --diffusion_head.
# Global for the same reason WFILT is: the eval function is called from several places and
# threading one more optional argument through every call site is more error-prone than this.
DENOISER = None

# (N, local_knn) nearest-neighbour table over the SO(3) grid, built once in main() when
# --local_templates is on. Depends only on the grid, so it is cached to disk between runs.
KNN_TABLE = None

# Per-protein symmetry operators for --symmetry_aware, estimated once and reused.
SYM_CACHE = {}
SYM_STATS = {"n": 0, "sym": 0, "ops": 0}
CONTRAST_STATS = {"pos": 0.0, "neg": 0.0, "clamp_hit": 0.0}


@torch.no_grad()
def mine_hard_negatives(model, img_emb, vol_ft, grid, pool_idx, n_keep, device,
                        chunk=1024):
    """Pick the candidates the model currently scores highest -- i.e. the ones it confuses.

    NO_GRAD IS LOAD-BEARING. This function returns INDICES; nothing downstream differentiates
    through it, but without the decorator every pooled template keeps an autograd graph alive
    for the duration of the call. It merely wastes memory at D=64 with a 4096 pool; at D=128
    with a 16384 pool it is 16x larger and would
    abort an unattended multi-day run.

    Motivated by the baseline arm's own numbers, not by hope: at step 12.5k it had train and
    held-out frac_random_beaten identical to 4 decimal places (no overfitting) and a training
    loss still falling steadily, while its ranking metrics decelerated. That combination says
    the objective, not capacity or optimization, is the binding constraint -- and with UNIFORM
    negatives it is nearly solved, since at a 0.9686 win rate almost every random negative is
    already easy. The ~145 candidates that still outscore the true pose are near-miss poses,
    and uniform sampling barely touches them.
    """
    embs = []
    for s in range(0, pool_idx.numel(), chunk):
        t = render_templates(vol_ft, grid[pool_idx[s:s + chunk]], centered=CENTERED).to(device)
        embs.append(model.encode_templates(t))
    pool_emb = torch.cat(embs, 0)
    scores = model.logits(img_emb, pool_emb)            # (B, P)
    # union of each particle's top candidates -- these are the genuinely confusable ones
    k = max(1, n_keep // max(1, img_emb.shape[0]))
    top = scores.topk(min(k, scores.shape[1]), dim=1).indices.reshape(-1)
    return pool_idx[torch.unique(top)]


@torch.no_grad()
def evaluate(model, loader, grid, device, n_random=256, max_episodes=40, tmpl_chunk=2048,
             input_mode='raw_flip', norm_mode='per_image'):
    """Full-grid evaluation, reporting the win-rate metric alongside accuracy."""
    model.eval()
    g = grid.to(device)
    errs, top1, beaten = [], [], []
    rng = np.random.default_rng(0)

    for i, ep in enumerate(loader):
        if i >= max_episodes:
            break
        vol_ft = ep["vol_ft"].to(device)
        images = ep["images"].to(device)
        ctf = ep["ctf"].to(device)
        R = ep["rotmats"].to(device)

        escale = None
        if input_mode is not None and norm_mode == "per_volume":
            from archer.volume_ops import volume_projection_scale
            escale = volume_projection_scale(vol_ft.cpu())
        embs = []
        for s in range(0, g.shape[0], tmpl_chunk):
            t = band_limit(render_templates(vol_ft, g[s:s + tmpl_chunk], scale=escale,
                                        centered=CENTERED).to(device), MARCH_R)
            embs.append(model.encode_templates(t))
        tmpl_emb = torch.cat(embs, 0)

        img_emb = model.encode_images(
            make_input(band_limit(images, MARCH_R), ctf, input_mode, WFILT, DENOISER))
        logits = model.logits(img_emb, tmpl_emb)              # (B, N)

        pred = logits.argmax(dim=1)
        tgt = nearest_grid_index(R, g)
        top1.append((pred == tgt).float().mean().item())
        errs.append(geodesic_deg(g[pred], R).cpu())

        # frac_random_beaten: how often the TRUE pose's score exceeds a random candidate's.
        # Directly comparable to the 0.49-0.55 of fixed analytic scorers.
        s_true = logits.gather(1, tgt.unsqueeze(1))                      # (B,1)
        ridx = torch.from_numpy(
            rng.integers(0, g.shape[0], size=(logits.shape[0], n_random))
        ).to(device)
        s_rand = logits.gather(1, ridx)                                  # (B,n_random)
        beaten.append((s_true > s_rand).float().mean().item())

    model.train()
    errs = torch.cat(errs) if errs else torch.tensor([0.0])
    return {
        "median_geo_degs": float(errs.median()),
        "mean_geo_degs": float(errs.mean()),
        "frac_within_5deg": float((errs < 5).float().mean()),
        "frac_within_10deg": float((errs < 10).float().mean()),
        "frac_within_15deg": float((errs < 15).float().mean()),
        "frac_within_30deg": float((errs < 30).float().mean()),
        "top1_acc": float(np.mean(top1)) if top1 else 0.0,
        "frac_random_beaten": float(np.mean(beaten)) if beaten else 0.0,
        "n_particles": int(errs.numel()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--noise_psd", required=True)
    ap.add_argument("--ctf_star", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--hp_order", type=int, default=2)
    ap.add_argument("--size", default="small")
    ap.add_argument("--n_structs", type=int, default=400, help="train proteins (0 = all)")
    ap.add_argument("--n_heldout", type=int, default=40, help="held-out proteins")
    ap.add_argument("--n_particles", type=int, default=32, help="particles per episode")
    ap.add_argument("--n_train_templates", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=1000,
                    help="save last.pt this often, INDEPENDENTLY of eval. Evaluation scores "
                         "the full SO(3) grid and gets expensive at large D, so checkpointing "
                         "is decoupled from it: frequent cheap saves, rarer costly evals.")
    ap.add_argument("--max_hours", type=float, default=None,
                    help="exit cleanly after this many hours, saving first. Lets a long run be "
                         "chained across several generously-sized slots instead of needing one "
                         "huge reservation.")
    ap.add_argument("--cache_dir", default=None,
                    help="FFT volume cache (defaults to the D=64 corpus)")
    ap.add_argument("--augment", action="store_true",
                    help="appearance augmentation ported from cryoPARES (noise/blur/erase/"
                         "contrast). Pose-PRESERVING, so no label bookkeeping. Motivated by "
                         "without it a synthetic-trained model is at chance on real particles "
                         "and shifts, contrast, map handling and centring have all been "
                         "eliminated as causes, leaving a domain gap -- which is exactly what "
                         "appearance augmentation targets. cryoPARES trains with a nine-op "
                         "stack; this trainer defaults to none.")
    ap.add_argument("--aug_max_ops", type=int, default=4)
    ap.add_argument("--norm_mode", default="per_image", choices=["per_image","per_volume"],
                    help="per_volume uses ONE constant per volume instead of "
                         "dividing each projection by its own std, which was discarding a "
                         "measured 3.34x inter-view contrast spread that is a genuine pose cue")
    ap.add_argument("--inplane_aug", type=float, default=0.0,
                    help="max |psi| in degrees for IN-PLANE geometric augmentation (0 = off). "
                         "This was disabled for the whole project because "
                         "verify_inplane_convention scored only 0.0693 -- which was the centring "
                         "bug, not a convention puzzle: under a corner rotation an in-plane R "
                         "also changes the pose-dependent shift, so no composition can match. "
                         "With centring fixed the identity holds at 0.9888 for side='left', "
                         "sign -1, so rotating an image by +psi means composing the label with "
                         "compose_inplane(R, -psi, 'left'). Unlike appearance augmentation this "
                         "creates genuinely NEW pose labels rather than new renderings of old "
                         "ones.")
    ap.add_argument("--rotcube", action="store_true",
                    help="RotCube24 volume augmentation with the verified R@Q pose "
                         "composition (corr 1.0000). Expected near-neutral here since poses "
                         "are already uniform; targets deposited-frame bias only.")
    ap.add_argument("--snr_curriculum", type=int, default=0,
                    help="number of curriculum stages annealing from EASY (high SNR, nearly "
                         "clean) down to the target snr_min/snr_max. 0 = off (fixed range).\n"
                         "Rationale: the image encoder must map NOISY images into the same "
                         "embedding space as CLEAN templates. Learning the geometry first at "
                         "high SNR and then annealing noise teaches invariance on top of "
                         "correct geometry, instead of demanding both at once from pure noise. "
                         "Note this is NOT the same as pretraining a denoiser -- a frozen "
                         "pretrained score net was tested and carried zero pose signal.")
    ap.add_argument("--snr_start_max", type=float, default=3.0,
                    help="upper SNR of the first (easiest) curriculum stage")
    ap.add_argument("--n_stages", type=int, default=None,
                    help="encoder downsampling stages; larger D needs more to reach a small "
                         "final feature map")
    ap.add_argument("--eval_episodes", type=int, default=25)
    ap.add_argument("--snr_min", type=float, default=0.02)
    ap.add_argument("--snr_max", type=float, default=0.30)
    ap.add_argument("--eval_snr_min", type=float, default=None,
                    help="pin the REPORTED eval SNR range independently of the training anneal "
                         "target. Defaults to --snr_min/--snr_max, which reproduces every run so "
                         "far. Set it when annealing below 0.30 so the headline metric stays on "
                         "the same reference distribution as the existing arms -- otherwise "
                         "training harder makes the score drop for a reason that has nothing to "
                         "do with the model.")
    ap.add_argument("--eval_snr_max", type=float, default=None)
    ap.add_argument("--eval_snr2_min", type=float, default=None,
                    help="optional SECOND held-out eval at a physically matched SNR. "
                         "diagnose_ssnr_profile.py measured our (0.02,0.30) range at 8.0x the "
                         "per-shell SSNR of real 10409 particles with the same profile shape, so "
                         "(0.0025,0.0375) is the range that actually reproduces real difficulty. "
                         "This is the number that should predict real-data transfer.")
    ap.add_argument("--eval_snr2_max", type=float, default=None)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    # ---- from-scratch diffusion denoiser as a THIRD INPUT CHANNEL (--input_mode raw_flip_diff)
    # Keeps the conv encoder and warm-starts it, adding a denoised channel produced by a
    # randomly-initialised score net trained jointly. See archer/diffusion_head.py.
    ap.add_argument("--diffusion_head", action="store_true",
                    help="train a from-scratch diffusion denoiser and feed its output as the "
                         "third input channel. Requires --input_mode raw_flip_diff.")
    ap.add_argument("--diff_head_base_ch", type=int, default=64)
    ap.add_argument("--diff_head_wiener", type=float, default=0.15)
    ap.add_argument("--diff_loss_weight", type=float, default=1.0,
                    help="weight on the eps-prediction loss added to the pose loss. The pose "
                         "loss is ~2.0 nats and the weighted denoise loss ~O(1), so 1.0 makes "
                         "them comparable rather than letting either dominate.")
    ap.add_argument("--diff_head_null", action="store_true",
                    help="CONTROL: shuffle the denoised channel across the batch, so it carries "
                         "the same statistics and the same compute cost but no correspondence "
                         "to the particle it is attached to. Any gain that survives this is not "
                         "from the denoiser. Run it before believing --diffusion_head.")
    ap.add_argument("--freq_march_start", type=int, default=0,
                    help="cryoFIRE-style frequency marching: band-limit particles AND templates "
                         "to this radius in shells at step 0, growing linearly to the full box "
                         "by --freq_march_full_at. 0 = off. A resolution curriculum is a "
                         "different axis from the SNR curriculum, which is the only intervention "
                         "that has paid so far (+36%% over its control).")
    ap.add_argument("--freq_march_full_at", type=int, default=60000)
    ap.add_argument("--white_band_lo", type=int, default=2)
    ap.add_argument("--white_band_hi", type=int, default=28,
                    help="band for the whitened channel, in shells. The classical matched "
                         "filter that solves 83.8%% of real particles uses 2-28 (7.1-100 A at "
                         "D=64 on 10409).")
    ap.add_argument("--input_mode", default="raw_flip", choices=sorted(INPUT_MODES),
                    help="CTF-derived input channels. raw_flip is the cryoPARES-style default; "
                         "raw_flip_wiener adds a Wiener-corrected channel, which stays "
                         "informative where the phase flip degenerates to a sign flip "
                         "(13%% of this corpus has zero in-band CTF crossings)")
    ap.add_argument("--local_templates", type=int, default=0,
                    help="total candidates drawn from the --local_knn nearest grid points of "
                         "EVERY image's true pose, guaranteeing the near-neighbour exposure that "
                         "mining only supplies probabilistically (0 = off). Always pair a first "
                         "trial with --local_decoy to rule out the density shortcut.")
    ap.add_argument("--local_knn", type=int, default=16,
                    help="neighbours per grid point in the precomputed table. 16 covers the first "
                         "shell at hp_order 3 (mean 10.3 points within 10 deg).")
    ap.add_argument("--local_decoy", action="store_true",
                    help="CONTROL for --local_templates: add an equally dense cluster around a "
                         "RANDOM grid point, so local density no longer identifies the target.")
    ap.add_argument("--hard_neg_pool", type=int, default=0,
                    help="candidate pool size to mine hard negatives from (0 = uniform only)")
    ap.add_argument("--hard_neg_start", type=int, default=5000,
                    help="step to begin mining; before this the scores are not yet meaningful")
    ap.add_argument("--contrast_mode", default="none", choices=["none", "near", "batch"],
                    help="DeltaFM contrastive term on the pose posterior. 'near' repels from the "
                         "same particle's target re-centred --contrast_offset_deg away (the "
                         "adaptation to the measured flat-peak failure); 'batch' repels from "
                         "another particle's target (the literal DeltaFM negative).")
    ap.add_argument("--contrast_weight", type=float, default=0.05,
                    help="lambda. 0.05 is the value used throughout the DeltaFM paper.")
    ap.add_argument("--contrast_offset_deg", type=float, default=7.4,
                    help="for --contrast_mode near: how far off the truth to place the negative. "
                         "Default is the measured hp3 median grid spacing.")
    ap.add_argument("--contrast_clamp_nats", type=float, default=20.0,
                    help="cap on the negative cross-entropy; -lambda*CE is unbounded below.")
    ap.add_argument("--soft_target_sigma_deg", type=float, default=0.0,
                    help="geodesic soft-target width in degrees (0 = one-hot + label smoothing)")
    ap.add_argument("--uncentered", action="store_true",
                    help="reproduce the ORIGINAL uncentred convention, in which the central-"
                         "slice extractor rotates about voxel (0,0,0) rather than the box "
                         "centre and every projection is displaced by a pose-dependent shift. "
                         "That shift cancels between particle and template, so it is invisible "
                         "in any synthetic experiment, but it makes real particles "
                         "incomparable. Present only to reproduce pre-fix checkpoints.")
    ap.add_argument("--until_plateau", action="store_true",
                    help="stop when the held-out metric stops improving rather than at a fixed "
                         "step count. The 150k runs were all stopped MID-CLIMB -- the best arm "
                         "gained +0.0219 solved fraction and -1.6 deg median over its final "
                         "quarter -- so a fixed budget was measuring the budget, not the model.")
    ap.add_argument("--plateau_window", type=int, default=10,
                    help="evals per comparison window. 10 is the smallest window whose "
                         "median has proved stable; trends called from fewer checkpoints "
                         "routinely reverse.")
    ap.add_argument("--plateau_min_delta", type=float, default=0.004,
                    help="required gain in median held-out <15deg between consecutive windows")
    ap.add_argument("--plateau_metric", default="heldout_proteins",
                    choices=["heldout_proteins", "heldout_physical_snr"],
                    help="which eval drives stage advance and stopping. A run whose PURPOSE is "
                         "noise robustness must plateau on the hard-noise eval: the model can go "
                         "on improving there while the legacy metric is flat, and stopping on "
                         "the legacy metric would end it mid-climb on the axis it was built to "
                         "test. Requires --eval_snr2_max.")
    ap.add_argument("--plateau_key", default="frac_within_15deg",
                    choices=["frac_within_5deg", "frac_within_10deg", "frac_within_15deg",
                             "frac_within_30deg"],
                    help="which accuracy threshold the plateau test watches. Must match what the "
                         "run is trying to improve: the hp_order-3 fine-grid arm stopped at 820k "
                         "because <15deg had flattened at 0.7324, while <5deg was still climbing "
                         "(+0.0645 over that same run). A finer grid exists to buy fine angles, so "
                         "stopping it on a coarse threshold ends it early by construction.")
    ap.add_argument("--plateau_patience", type=int, default=1,
                    help="consecutive flat/negative windows required before declaring plateau. "
                         "1 reproduces the old behaviour, which stopped runs/centered_curric_long "
                         "at 167.5k on the window sequence +0.0177, +0.0125, +0.0068, -0.0068 -- "
                         "a decaying but still POSITIVE trend killed by one noisy read. Use >=2 "
                         "so a single eval's sampling noise cannot end a run.")
    ap.add_argument("--curriculum_on_plateau", action="store_true",
                    help="advance the SNR curriculum when the held-out metric plateaus WITHIN the "
                         "current stage, instead of at fixed step fractions.\n"
                         "Why: with fixed fractions, stage_len = steps // n_stages, so a run given "
                         "a large --steps upper bound together with --until_plateau can stop before "
                         "stage 2 ever begins. That is exactly what happened to centered_curric_long "
                         "(stage_len 400k, stopped at 167.5k): every step was trained at the EASY "
                         "range 0.20-3.00 while evaluation ran at the target 0.02-0.30, so the "
                         "hardest stages of the one intervention that works were never run at all. "
                         "Tying stage advance to plateau makes each stage train to its own "
                         "convergence and makes --until_plateau mean 'the FINAL stage plateaued'.")
    ap.add_argument("--symmetry_aware", action="store_true",
                    help="build the soft target from the MINIMUM geodesic distance over the "
                         "volume's own estimated symmetry group, instead of to the single "
                         "labelled pose.\n"
                         "Motivation is measured, not assumed: 26 of 100 held-out proteins are "
                         "near-perfectly symmetric (equivalent-pose counts land exactly on point-"
                         "group orders), and the split is random by structure ID so ~26%% of "
                         "training proteins are too. On those the plain target puts its mass on "
                         "one of several indistinguishable poses and PENALISES correct answers "
                         "for the whole run. Held-out symptom: symmetric proteins reach 0.1719 "
                         "under <15deg vs 0.6779 non-symmetric, and a symmetry-aware METRIC "
                         "recovers only to 0.4155 -- the residual is what this targets.\n"
                         "Operators are estimated per protein from its own projections and cached; "
                         "non-symmetric proteins get the identity alone, so their loss is "
                         "bit-identical to the plain path.")
    ap.add_argument("--sym_verify_min", type=float, default=0.999,
                    help="per-operator acceptance threshold on held-out verification. MUST match "
                         "the 0.999 used by diagnose_pose_ambiguity.py, which defines both the "
                         "26%% symmetric rate and the 0.7388 achievable ceiling this work reports. "
                         "At 0.99 the same code calls 60%% of training proteins symmetric -- those "
                         "extra detections are approximate near-degeneracies, not point-group "
                         "elements, and symmetrising them would blur targets the model could "
                         "otherwise learn.")
    ap.add_argument("--start_stage", type=int, default=None,
                    help="force the initial curriculum stage (1-based), overriding whatever the "
                         "resumed checkpoint carries. Needed to continue a checkpoint trained "
                         "before stage state was persisted: those resume at stage 1 and would "
                         "re-run the easy stage they never left.")
    ap.add_argument("--stage_min_steps", type=int, default=15000,
                    help="floor on stage length, so an early noisy window cannot advance the "
                         "curriculum before the stage has actually been learned")
    ap.add_argument("--stage_max_steps", type=int, default=150000,
                    help="cap on stage length, so one stubborn stage cannot consume the budget")
    ap.add_argument("--stage_lr_restart", action="store_true",
                    help="restart the cosine LR cycle at each curriculum stage (SGDR-style). Each "
                         "stage is a genuinely new and harder input distribution, so re-warming "
                         "gives the optimiser room to move; without it a stage entered late trains "
                         "at a near-zero LR and cannot adapt.")
    ap.add_argument("--lr_t_max", type=int, default=0,
                    help="cosine T_max; 0 = use --steps. Set this when --steps is only an upper "
                         "bound so the schedule does not decay to zero on a horizon the run "
                         "will never reach.")
    ap.add_argument("--reset_lr", action="store_true",
                    help="on --resume, restore model/optimizer but NOT the LR scheduler. "
                         "`sched.load_state_dict` also restores T_max, so a continuation "
                         "silently inherits the FINISHED run's schedule and trains at its "
                         "minimum: the first 150k->500k attempt resumed at lr 6.08e-07, 500x "
                         "below base, and was doing nothing. Use this whenever --steps or "
                         "--lr_t_max differ from the run being resumed.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init_from", default=None,
                    help="seed MODEL WEIGHTS from another run's checkpoint, then train from step "
                         "0 with a fresh optimiser and schedule. Ignored when --resume finds a "
                         "checkpoint in --outdir, so a chained job resumes itself rather than "
                         "restarting from the ancestor. Valid across box sizes: the encoders are "
                         "fully convolutional and pool adaptively, so no parameter depends on D.")
    ap.add_argument("--allow_cpu", action="store_true",
                    help="permit CPU training. Off by default: a node with a dead GPU driver is "
                         "indistinguishable from a healthy one in the log, so the fallback has to "
                         "be opted into rather than out of.")
    args = ap.parse_args()

    global CENTERED, WFILT
    CENTERED = not args.uncentered
    if args.input_mode.endswith("white") or args.input_mode.startswith("white"):
        WFILT = whiten_filter(64, args.noise_psd, band=(args.white_band_lo, args.white_band_hi))
        print(f"whitening filter from {args.noise_psd}, band "
              f"{args.white_band_lo}-{args.white_band_hi} shells", flush=True)
    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)
    # FAIL LOUDLY rather than fall back to CPU. A node whose GPU driver is down still accepts
    # the job and enumerates no devices, so a silent `else "cpu"` branch trains anyway at ~25x
    # slower (8.8 min per 100 steps against 0.35). The per-step loss looks perfectly normal, so
    # nothing else flags it. Opt out with --allow_cpu.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
        print("WARNING: no CUDA device; training on CPU because --allow_cpu was passed", flush=True)
    else:
        raise SystemExit(
            f"FATAL: no CUDA device visible on {os.uname().nodename}. SLURM allocated a GPU but "
            f"the driver enumerates none -- this node is unhealthy, resubmit with "
            f"--exclude={os.uname().nodename.split('.')[0]}. Pass --allow_cpu to override.")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})",
          flush=True)
    rng = np.random.default_rng(args.seed)

    grid = so3_grid_rotmats(args.hp_order)
    spacing = grid_spacing_deg(grid, n_sample=256)
    print(f"SO(3) grid: hp_order={args.hp_order}  N={grid.shape[0]}  spacing={spacing}",
          flush=True)

    global KNN_TABLE
    if args.local_templates > 0:
        # Precomputed once: the k nearest grid points to every grid point. Depends only on the
        # grid, so it is cached to disk -- the full 36,864^2 distance sweep is ~1.4e9 pairs and
        # should not be repeated per run, let alone per step.
        k = args.local_knn
        cpath = osp.join(osp.dirname(osp.abspath(__file__)), "..", "data",
                         f"knn_hp{args.hp_order}_k{k}.pt")
        if osp.exists(cpath):
            KNN_TABLE = torch.load(cpath, map_location=device)
            print(f"KNN table loaded from {cpath}  ({KNN_TABLE.shape})", flush=True)
        else:
            gg = grid.to(device)
            N = gg.shape[0]
            rows = []
            for s in range(0, N, 256):
                blk = gg[s:s + 256]
                d = geodesic_deg(gg.unsqueeze(0).expand(blk.shape[0], -1, -1, -1).reshape(-1, 3, 3),
                                 blk.unsqueeze(1).expand(-1, N, -1, -1).reshape(-1, 3, 3)
                                 ).reshape(blk.shape[0], N)
                rows.append(d.topk(k + 1, dim=1, largest=False).indices[:, 1:].cpu())  # drop self
            KNN_TABLE = torch.cat(rows, 0).to(device)
            os.makedirs(osp.dirname(cpath), exist_ok=True)
            torch.save(KNN_TABLE.cpu(), cpath)
            print(f"KNN table built and cached to {cpath}  ({KNN_TABLE.shape})", flush=True)
        with torch.no_grad():                       # state the exposure this actually buys
            gg = grid.to(device)
            probe = KNN_TABLE[:64]
            dd = geodesic_deg(gg[probe.reshape(-1)],
                              gg[:64].unsqueeze(1).expand(-1, k, -1, -1).reshape(-1, 3, 3))
            print(f"local ball: k={k}, neighbour distance median {dd.median():.2f} deg, "
                  f"max {dd.max():.2f} deg -- P(near-neighbour in candidate set) is now 1.0",
                  flush=True)

    allstructs = list_structures(args.cache_dir) if args.cache_dir else list_structures()
    train_ids, held_ids = split_structures(allstructs, args.n_heldout, seed=args.seed)
    if args.n_structs and args.n_structs < len(train_ids):
        train_ids = train_ids[:args.n_structs]
    print(f"structures: {len(allstructs)} total -> {len(train_ids)} train, "
          f"{len(held_ids)} HELD-OUT proteins", flush=True)
    assert not (set(train_ids) & set(held_ids)), "protein leak between splits"

    common = dict(noise_psd_pt=args.noise_psd, ctf_star=args.ctf_star,
                  n_particles=args.n_particles, snr_range=(args.snr_min, args.snr_max),
                  norm_mode=args.norm_mode, rotcube=args.rotcube,
                  centered=not args.uncentered)
    if args.cache_dir:
        common["cache_dir"] = args.cache_dir
    # The EVAL range is pinned separately from the training range. Letting the eval follow the
    # annealing schedule would silently change the task every arm is scored on and make runs
    # incomparable, so the reported metric stays on a fixed reference distribution.
    if args.plateau_metric == "heldout_physical_snr" and args.eval_snr2_max is None:
        raise SystemExit("--plateau_metric heldout_physical_snr requires --eval_snr2_min/max")
    eval_range = (args.eval_snr_min if args.eval_snr_min is not None else args.snr_min,
                  args.eval_snr_max if args.eval_snr_max is not None else args.snr_max)
    eval_common = {**common, "snr_range": eval_range}
    print(f"train anneal target SNR {(args.snr_min, args.snr_max)} | "
          f"REPORTED eval SNR {eval_range}"
          + (f" | secondary eval SNR {(args.eval_snr2_min, args.eval_snr2_max)}"
             if args.eval_snr2_max is not None else ""), flush=True)
    train_ds = ProteinEpisodeDataset(train_ids, seed=args.seed, epoch_len=10**6, **common)
    held_ds = ProteinEpisodeDataset(held_ids, seed=args.seed + 7, epoch_len=10**6, **eval_common)
    train_seen_ds = ProteinEpisodeDataset(train_ids, seed=args.seed + 13, epoch_len=10**6,
                                          **common)

    mk = lambda ds, w: torch.utils.data.DataLoader(  # noqa: E731
        ds, batch_size=1, num_workers=w, collate_fn=collate_episode,
        persistent_workers=w > 0, prefetch_factor=2 if w > 0 else None)
    train_loader = mk(train_ds, args.num_workers)
    held_loader = mk(held_ds, max(2, args.num_workers // 2))
    seen_loader = mk(train_seen_ds, max(2, args.num_workers // 2))
    held2_loader = None
    if args.eval_snr2_max is not None:
        held2_ds = ProteinEpisodeDataset(
            held_ids, seed=args.seed + 7, epoch_len=10**6,
            **{**common, "snr_range": (args.eval_snr2_min, args.eval_snr2_max)})
        held2_loader = mk(held2_ds, 2)

    model = RefConditionedPoseNet(size=args.size, n_stages=args.n_stages,
                                  img_in_ch=INPUT_MODES[args.input_mode]).to(device)
    global DENOISER
    if args.diffusion_head:
        if args.input_mode != "raw_flip_diff":
            raise SystemExit("--diffusion_head requires --input_mode raw_flip_diff; without it "
                             "the denoiser would be trained and then never read.")
        from archer.diffusion_head import DiffusionDenoiseHead
        _D = torch.load(args.noise_psd, map_location="cpu",
                        weights_only=False)["psd2d_full"].shape[-1]
        DENOISER = DiffusionDenoiseHead(noise_psd_pt=args.noise_psd, D=_D,
                                        base_ch=args.diff_head_base_ch,
                                        wiener=args.diff_head_wiener).to(device)
        DENOISER.null = args.diff_head_null
        print(f"diffusion head: RANDOM INIT, D={_D} base_ch={args.diff_head_base_ch} "
              f"params={sum(p.numel() for p in DENOISER.parameters())/1e6:.2f}M "
              f"t_eval={DENOISER.t_eval} loss_weight={args.diff_loss_weight} "
              f"NULL_CONTROL={args.diff_head_null}", flush=True)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model size={args.size}  params={nparams/1e6:.2f}M  "
          f"input_mode={args.input_mode} ({INPUT_MODES[args.input_mode]} ch)", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if DENOISER is not None:
        trainable += [p for p in DENOISER.parameters() if p.requires_grad]
    _tot = sum(p.numel() for p in model.parameters()) + (
        sum(p.numel() for p in DENOISER.parameters()) if DENOISER is not None else 0)
    print(f"trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M of "
          f"{_tot/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(args.lr_t_max if args.lr_t_max > 0 else args.steps))

    ckpt_path = osp.join(args.outdir, "last.pt")
    start = 0
    hist = []
    st = {}
    if args.resume and osp.isfile(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        if DENOISER is not None and st.get("denoiser") is not None:
            DENOISER.load_state_dict(st["denoiser"])
            print("denoiser state restored from checkpoint", flush=True)
        elif DENOISER is not None:
            raise SystemExit("--resume found a checkpoint with no denoiser state, but "
                             "--diffusion_head is on. Continuing would silently restart the "
                             "denoiser from random init while the optimiser carries its stale "
                             "moments. Use a fresh --outdir.")
        start = st["step"]; hist = st.get("hist", [])
        if args.reset_lr:
            # Building a fresh scheduler is NOT enough. opt.load_state_dict restores the
            # decayed per-group 'lr' from the finished run, and CosineAnnealingLR.get_lr() is
            # chainable -- it derives the next LR from group['lr'], not from base_lrs -- so a
            # continuation creeps up from ~5e-07 and never recovers. Stamp the LR back onto
            # the groups and rebuild.
            for gp in opt.param_groups:
                gp["lr"] = args.lr
                gp["initial_lr"] = args.lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=(args.lr_t_max if args.lr_t_max > 0 else args.steps))
            print(f"resumed from step {start}; LR schedule RESET "
                  f"(fresh cosine, T_max={args.lr_t_max or args.steps}, "
                  f"lr restamped to {opt.param_groups[0]['lr']:.2e})", flush=True)
        else:
            sched.load_state_dict(st["sched"])
            print(f"resumed from step {start}, scheduler restored "
                  f"(lr {sched.get_last_lr()[0]:.2e})", flush=True)
    elif args.init_from:
        # WEIGHTS ONLY, from a different run. `--resume` continues one run in place; this
        # seeds several runs from a common ancestor, with a fresh optimiser and schedule so
        # the arms do not inherit the ancestor's decayed LR and Adam moments and differ for
        # reasons unrelated to the variable under test.
        #
        # It works across BOX SIZES because both encoders are fully convolutional and end in
        # AdaptiveAvgPool2d(1): no parameter has a spatial extent tied to D, so a D=64 state
        # dict loads unchanged at D=128. What changes is the receptive field's physical
        # meaning, which is the adaptation being asked for.
        sd = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = sd.get("model", sd)

        # STEM WIDENING, so adding an input channel does not discard the ancestor. The first
        # conv is (C_out, C_in, 5, 5), and raw_flip (2 ch) -> raw_flip_diff (3 ch) changes
        # C_in. Copying the pretrained weights into the leading channels and ZEROING the new
        # one leaves the model numerically identical to its ancestor at step 0, so the channel
        # contributes nothing until training gives it a reason to. Random-initialising that
        # slice instead injects noise into a converged encoder and confounds "the channel
        # helps" with "the perturbation shook it out of a local minimum".
        k = "img_enc.body.0.weight"
        if k in sd and k in model.state_dict():
            old, new = sd[k], model.state_dict()[k]
            if old.shape != new.shape and old.shape[1] < new.shape[1]:
                grown = torch.zeros_like(new)
                grown[:, :old.shape[1]] = old
                sd = dict(sd)
                sd[k] = grown
                print(f"stem widened {tuple(old.shape)} -> {tuple(new.shape)}; "
                      f"{new.shape[1] - old.shape[1]} new channel(s) zero-initialised, so the "
                      f"model is identical to its ancestor at step 0", flush=True)

        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(f"--init_from state dict does not match the model: "
                             f"missing={list(missing)} unexpected={list(unexpected)}")
        print(f"initialised weights from {args.init_from} "
              f"(fresh optimiser, fresh schedule, step 0)", flush=True)

    def save_ckpt(step_now):
        # write-then-rename: with frequent saves, a kill mid-write would otherwise leave a
        # truncated last.pt and lose the whole run rather than one interval
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "denoiser": (DENOISER.state_dict() if DENOISER is not None else None),
                    "sched": sched.state_dict(), "step": step_now, "hist": hist,
                    "stage": want_stage, "stage_start_step": stage_start_step,
                    "stage_start_eval": stage_start_eval,
                    "args": vars(args), "grid_spacing": spacing}, tmp)
        os.replace(tmp, ckpt_path)

    t0 = time.time()
    running = []
    running_d = []
    def snr_for_stage(k):
        """Geometric anneal from the easy stage down to the target range."""
        if args.snr_curriculum <= 1:
            return (args.snr_min, args.snr_max)
        f = k / (args.snr_curriculum - 1)                      # 0 -> 1
        hi = args.snr_start_max * (args.snr_max / args.snr_start_max) ** f
        lo = max(args.snr_min, hi * (args.snr_min / args.snr_max))
        return (lo, hi)

    cur_stage = -1
    stage_len = max(1, args.steps // max(1, args.snr_curriculum)) if args.snr_curriculum else 0
    # Plateau-driven mode carries its own stage bookkeeping, which must survive --resume or a
    # continuation silently restarts the anneal from the easiest stage (as happened to
    # centered_curric_long, which went stage 2 -> stage 1 across its resume boundary).
    want_stage = st.get("stage", 0) if (args.resume and osp.isfile(ckpt_path)) else 0
    if args.start_stage is not None:
        want_stage = max(0, min(args.snr_curriculum - 1, args.start_stage - 1))
        # Forcing the stage also restarts the stage CLOCK. Without this, a resume keeps the
        # checkpoint's stage_start_step -- so a run resumed at step 80000 whose old stage began
        # at step 0 computes in_stage = 82500, instantly exceeds stage_max_steps, and advances
        # after 2500 steps of real training instead of the configured budget.
        _forced_stage_clock = True
    else:
        _forced_stage_clock = False
    _resumed = args.resume and osp.isfile(ckpt_path)
    stage_start_step = (start if _forced_stage_clock else
                        st.get("stage_start_step", start) if _resumed else start)
    stage_start_eval = (len(hist) if _forced_stage_clock else
                        st.get("stage_start_eval", len(hist)) if _resumed else len(hist))
    flat_windows = 0
    if args.curriculum_on_plateau and args.snr_curriculum:
        print(f"[curriculum] plateau-driven: stage advances when held-out <15deg flattens for "
              f"{args.plateau_patience} window(s) within the stage, bounded to "
              f"[{args.stage_min_steps}, {args.stage_max_steps}] steps. Starting at stage "
              f"{want_stage + 1}/{args.snr_curriculum}.", flush=True)

    it = iter(train_loader)
    for step in range(start, args.steps):
        if args.snr_curriculum:
            k = want_stage if args.curriculum_on_plateau else min(
                args.snr_curriculum - 1, step // stage_len)
            if k != cur_stage:
                cur_stage = k
                lo, hi = snr_for_stage(k)
                print(f"[curriculum] stage {k+1}/{args.snr_curriculum} at step {step}: "
                      f"SNR range ({lo:.3f}, {hi:.3f})", flush=True)
                ds = ProteinEpisodeDataset(train_ids, seed=args.seed + 1000 * k,
                                           epoch_len=10**6,
                                           **{**common, "snr_range": (lo, hi)})
                train_loader = mk(ds, args.num_workers)
                it = iter(train_loader)
                if args.stage_lr_restart and step > start:
                    for gp in opt.param_groups:
                        gp["lr"] = args.lr
                        gp["initial_lr"] = args.lr
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=args.stage_max_steps)
                    print(f"[curriculum] LR cycle restarted at {args.lr:.2e} "
                          f"(T_max={args.stage_max_steps})", flush=True)
        try:
            ep = next(it)
        except StopIteration:
            it = iter(train_loader); ep = next(it)

        global MARCH_R
        if args.freq_march_start > 0:
            frac = min(1.0, step / max(args.freq_march_full_at, 1))
            MARCH_R = args.freq_march_start + frac * (
                (ep["images"].shape[-1] // 2) - args.freq_march_start)
        vol_ft = ep["vol_ft"].to(device)
        images = ep["images"].to(device)
        ctf = ep["ctf"].to(device)
        R = ep["rotmats"].to(device)

        # Clean CTF-free slices for the denoiser's own objective, taken BEFORE augmentation.
        # The eps-prediction loss builds its own y_t from these, so it must see the unmodified
        # physics; augmentation belongs to the pose task, not to the forward model. Essentially
        # free -- centered_slice_batch is a gather, the same one render_templates uses.
        diff_clean_ft, diff_snr = None, None
        if DENOISER is not None:
            from archer.slicing import centered_slice_batch
            diff_clean_ft = centered_slice_batch(vol_ft, R, images.shape[-1])
            diff_snr = ep["snr"].to(device)
        g = grid.to(device)
        if args.inplane_aug > 0:
            # applied BEFORE tgt_full is computed, so the label follows the image
            from archer.augment import compose_inplane, rotate_images
            psi = (torch.rand(images.shape[0], device=device) * 2 - 1) * args.inplane_aug
            images = rotate_images(images, psi)
            R = compose_inplane(R, -psi, "left")
        if args.augment:
            from archer.augment import augment_appearance
            images = augment_appearance(images, seed=step, max_n=args.aug_max_ops)
        x = make_input(band_limit(images, MARCH_R), ctf, args.input_mode, WFILT, DENOISER)
        tgt_full = nearest_grid_index(R, g)

        if args.hard_neg_pool > 0 and step >= args.hard_neg_start:
            with torch.no_grad():
                img_emb_det = model.encode_images(x)
            pool = torch.from_numpy(
                rng.choice(g.shape[0], size=min(args.hard_neg_pool, g.shape[0]),
                           replace=False)).to(device)
            hard = mine_hard_negatives(model, img_emb_det, vol_ft, g, pool,
                                       args.n_train_templates // 2, device)
            unif = torch.from_numpy(
                rng.choice(g.shape[0], size=args.n_train_templates // 2, replace=False)
            ).to(device)
            # keep a uniform half so the softmax does not collapse onto a shrinking
            # neighbourhood and forget how to reject far-away poses
            keep = torch.unique(torch.cat([hard, unif, tgt_full]))
        else:
            keep = torch.unique(torch.cat([
                torch.from_numpy(rng.choice(g.shape[0], size=min(args.n_train_templates,
                                                                 g.shape[0]), replace=False)
                                 ).to(device), tgt_full]))

        if args.local_templates > 0:
            # Guarantee near-neighbour exposure rather than hoping mining supplies it. Mining
            # only surfaces a near neighbour that happened to land in its random sub-pool: at
            # hard_neg_pool=4096 the candidate set holds a competitor within 10 deg just 72.2%
            # of the time, and a step without one teaches nothing at the scale <5deg measures.
            # Drawing from the ball around the target makes exposure exactly 1.0 for ~10-30
            # extra templates.
            #
            # THE SHORTCUT RISK, and why --local_decoy exists. If the true pose were the only
            # candidate ever surrounded by a dense cluster, the model could identify it by
            # local density alone and never learn appearance discrimination -- a leak that
            # looks like success. --local_decoy centres an identically-sized cluster on a
            # random grid point too, so density stops being diagnostic. Run the decoy arm
            # before believing any gain from this flag.
            #
            # Neighbours are gathered for ALL of tgt_full: every image has its own pose and
            # they share one candidate set, so covering only tgt_full[0] would leave the rest
            # without a near competitor -- the deficiency this flag exists to remove.
            with torch.no_grad():
                nb = KNN_TABLE[tgt_full].reshape(-1)                  # (B*k,) neighbours of each
                if args.local_decoy:
                    c = torch.from_numpy(rng.integers(g.shape[0], size=tgt_full.numel())).to(device)
                    nb = torch.cat([nb, KNN_TABLE[c].reshape(-1)])
                if nb.numel() > args.local_templates:
                    sel = torch.from_numpy(rng.choice(nb.shape[0], size=args.local_templates,
                                                      replace=False)).to(device)
                    nb = nb[sel]
                keep = torch.unique(torch.cat([keep, nb]))

        pos = torch.full((g.shape[0],), -1, dtype=torch.long, device=device)
        pos[keep] = torch.arange(keep.numel(), device=device)
        target_idx = pos[tgt_full]
        cand_rots = g[keep]
        tscale = None
        if args.norm_mode == "per_volume":
            from archer.volume_ops import volume_projection_scale
            tscale = volume_projection_scale(vol_ft.cpu())
        templates = band_limit(render_templates(vol_ft, cand_rots, scale=tscale,
                                               centered=CENTERED).to(device), MARCH_R)

        img_emb = model.encode_images(x)
        logits = model.logits(img_emb, model.encode_templates(templates))
        if args.soft_target_sigma_deg > 0:
            if args.symmetry_aware:
                sid = ep["struct_id"]
                if sid not in SYM_CACHE:
                    ops = estimate_symmetry_ops(vol_ft, g)
                    ops, vc = verify_ops(vol_ft, g, ops, min_corr=args.sym_verify_min)
                    SYM_CACHE[sid] = ops
                    SYM_STATS["n"] += 1
                    SYM_STATS["sym"] += int(ops.shape[0] > 1)
                    SYM_STATS["ops"] += int(ops.shape[0])
                soft = symmetrized_soft_target(cand_rots, R, args.soft_target_sigma_deg,
                                               SYM_CACHE[sid])
            else:
                soft = geodesic_soft_target(cand_rots, R, args.soft_target_sigma_deg)
            if args.contrast_mode == "none":
                loss = soft_pose_loss(logits, soft)
            else:
                # DeltaFM (Stoica et al. ICCV 2025) transposed: repel the posterior from a
                # negative target as well as attracting it to the positive one. See
                # model.contrastive_pose_loss for why the transposition targets the measured
                # 2.851 deg isotropic residual rather than being an analogy.
                if args.contrast_mode == "batch":
                    j = (torch.arange(soft.shape[0], device=soft.device)
                         + torch.randint(1, max(2, soft.shape[0]), (soft.shape[0],),
                                         device=soft.device)) % soft.shape[0]
                    neg_soft = soft[j]
                else:
                    neg_soft = geodesic_soft_target(
                        cand_rots, offset_rotations(R, args.contrast_offset_deg),
                        args.soft_target_sigma_deg)
                loss, cpos, cneg, chit = contrastive_pose_loss(
                    logits, soft, neg_soft, lam=args.contrast_weight,
                    clamp_nats=args.contrast_clamp_nats)
                CONTRAST_STATS["pos"] = cpos.item()
                CONTRAST_STATS["neg"] = cneg.item()
                CONTRAST_STATS["clamp_hit"] = chit
        else:
            loss = pose_cross_entropy(logits, target_idx)

        # The REPORTED loss stays the pose loss alone. Both the denoiser and the contrastive
        # arms fold extra terms into `loss`, so `loss` is no longer the pose cross-entropy for
        # them; logging it would make those arms' history.json incomparable to the others and
        # print a systematically different number for a reason unrelated to model quality.
        # CONTRAST_STATS["pos"] is the positive cross-entropy alone, which every arm reports.
        pose_val = (CONTRAST_STATS["pos"] if args.contrast_mode != "none"
                    else float(loss.detach()))
        dloss_val = 0.0
        if DENOISER is not None:
            # Two gradients reach the denoiser: this eps-prediction term, and the pose loss
            # flowing back through the third input channel. That is the point of the arm -- the
            # denoiser is shaped by what the pose head needs, not only by pixel reconstruction.
            dloss = DENOISER.loss(diff_clean_ft, ctf, diff_snr)
            dloss_val = float(dloss.detach())
            loss = loss + args.diff_loss_weight * dloss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        running.append(pose_val)          # pose loss only -- comparable across all arms
        running_d.append(dloss_val)

        if (step + 1) % 100 == 0 or (step < 60 and (step + 1) % 20 == 0):
            # Peak allocation is reported so a smoke test can answer "does this config fit"
            # before a multi-day job finds out the hard way. torch tracks the high-water mark,
            # so this is the true peak since the last reset, not the instantaneous figure.
            mem = (f"  peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"
                   if device.type == "cuda" else "")
            dl = f"  dloss {np.mean(running_d[-100:]):.4f}" if DENOISER is not None else ""
            print(f"step {step+1:>7}  loss {np.mean(running[-100:]):.4f}{dl}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {(time.time()-t0)/60:.1f} min{mem}",
                  flush=True)

        if (step + 1) % args.ckpt_every == 0:
            save_ckpt(step + 1)

        if args.max_hours is not None and (time.time() - t0) / 3600.0 >= args.max_hours:
            save_ckpt(step + 1)
            print(f"MAX_HOURS reached at step {step+1}; checkpoint saved, exiting cleanly "
                  f"for the next chained job to resume", flush=True)
            print("ARCHER_TIME_EXIT", flush=True)
            return

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            held = evaluate(model, held_loader, grid, device,
                            max_episodes=args.eval_episodes, input_mode=args.input_mode,
                            norm_mode=args.norm_mode)
            seen = evaluate(model, seen_loader, grid, device,
                            max_episodes=max(5, args.eval_episodes // 3),
                            input_mode=args.input_mode, norm_mode=args.norm_mode)
            rec = {"step": step + 1, "loss": float(np.mean(running[-500:])),
                   "heldout_proteins": held, "train_proteins": seen}
            if held2_loader is not None:
                held2 = evaluate(model, held2_loader, grid, device,
                                 max_episodes=args.eval_episodes, input_mode=args.input_mode,
                                 norm_mode=args.norm_mode)
                rec["heldout_physical_snr"] = held2
            hist.append(rec)
            print("-" * 72, flush=True)
            print(f"  EVAL @ step {step+1}", flush=True)
            if args.symmetry_aware and SYM_STATS["n"]:
                print(f"    symmetry cache    : {SYM_STATS['sym']}/{SYM_STATS['n']} proteins "
                      f"symmetric ({SYM_STATS['sym']/SYM_STATS['n']:.1%}), "
                      f"mean |G| {SYM_STATS['ops']/SYM_STATS['n']:.2f}", flush=True)
            print(f"    HELD-OUT proteins : median {held['median_geo_degs']:.2f} deg | "
                  f"<5 {held.get('frac_within_5deg', float('nan')):.4f} | "
                  f"<10 {held.get('frac_within_10deg', float('nan')):.4f} | "
                  f"<15 {held['frac_within_15deg']:.4f} | "
                  f"frac_random_beaten {held['frac_random_beaten']:.4f}", flush=True)
            print(f"    train proteins    : median {seen['median_geo_degs']:.2f} deg | "
                  f"top1 {seen['top1_acc']:.4f} | "
                  f"frac_random_beaten {seen['frac_random_beaten']:.4f}", flush=True)
            if held2_loader is not None:
                print(f"    PHYSICAL-SNR held : median {held2['median_geo_degs']:.2f} deg | "
                      f"<15deg {held2['frac_within_15deg']:.4f} | "
                      f"frac_random_beaten {held2['frac_random_beaten']:.4f}"
                      f"   <- hard-noise eval", flush=True)
            print(f"    anchors           : chance 0.5000 / ~130 deg ; "
                  f"grid floor ~{spacing['median']/2:.2f} deg", flush=True)
            print("-" * 72, flush=True)

            save_ckpt(step + 1)
            with open(osp.join(args.outdir, "history.json"), "w") as f:
                json.dump({"grid": spacing, "args": vars(args), "history": hist}, f, indent=2)

            stage_mode = args.curriculum_on_plateau and args.snr_curriculum > 1
            if args.until_plateau or stage_mode:
                w = args.plateau_window
                # In stage mode the comparison is confined to evals since this stage began:
                # a stage change is a distribution change, so windows that straddle one are
                # comparing two different tasks and mean nothing.
                curve = [r[args.plateau_metric][args.plateau_key]
                         for r in (hist[stage_start_eval:] if stage_mode else hist)
                         if args.plateau_metric in r]
                in_stage = (step + 1) - stage_start_step
                flat = None
                if len(curve) >= 2 * w:
                    prev = float(np.median(curve[-2 * w:-w]))
                    cur = float(np.median(curve[-w:]))
                    flat = (cur - prev) <= args.plateau_min_delta
                    flat_windows = flat_windows + 1 if flat else 0
                    print(f"    PLATEAU CHECK     : prev-{w} {prev:.4f} -> last-{w} {cur:.4f} "
                          f"(delta {cur - prev:+.4f}, need > {args.plateau_min_delta}; "
                          f"flat {flat_windows}/{args.plateau_patience}"
                          + (f"; stage {cur_stage+1}/{args.snr_curriculum}, {in_stage} steps in"
                             if stage_mode else "") + ")", flush=True)

                converged = (flat_windows >= max(1, args.plateau_patience)
                             and (not stage_mode or in_stage >= args.stage_min_steps))
                if stage_mode and (converged or in_stage >= args.stage_max_steps):
                    why = ("plateaued" if converged else
                           f"hit the {args.stage_max_steps}-step cap")
                    if want_stage < args.snr_curriculum - 1:
                        want_stage += 1
                        stage_start_step = step + 1
                        stage_start_eval = len(hist)
                        flat_windows = 0
                        lo, hi = snr_for_stage(want_stage)
                        print(f"[curriculum] stage {cur_stage+1} {why} after {in_stage} steps "
                              f"-> ADVANCING to stage {want_stage+1}/{args.snr_curriculum}, "
                              f"SNR ({lo:.3f}, {hi:.3f})", flush=True)
                        continue
                    if converged and args.until_plateau:
                        print(f"PLATEAU REACHED at step {step+1} on the FINAL curriculum stage "
                              f"({cur_stage+1}/{args.snr_curriculum}, target SNR range): median "
                              f"held-out <15deg over the last {w} evals is {cur:.4f}. Stopping.",
                              flush=True)
                        print("ARCHER_PLATEAU", flush=True)
                        return
                elif converged and args.until_plateau:
                    print(f"PLATEAU REACHED at step {step+1}: median held-out <15deg over "
                          f"the last {w} evals is {cur:.4f} versus {prev:.4f} over the "
                          f"previous {w}, for {flat_windows} consecutive windows. Stopping.",
                          flush=True)
                    print("ARCHER_PLATEAU", flush=True)
                    return

    print("ARCHER_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Assign poses to real particles with a trained model, and score them.

Scores every particle against the SO(3) grid conditioned on a reference map, then reports
the geodesic error against the star file's consensus angles.

    python scripts/assign_poses.py --ckpt weights/archer_base_2M.pt \
        --star particles.star --particles_dir <dir> --ref_map ref.mrc --out poses.json

Inputs: a reference volume (any reconstruction -- it supplies the coordinate frame),
particles with consensus poses, and a box whose sampling lands in the training range of
2-10 A/px (Fourier-cropping 136 -> 64 at 1.5 A/px gives 3.13 A/px).

Reports two anchors alongside the result, since an angular error alone is not interpretable:
CHANCE (the same particles against shuffled ground truth) and WRONG-PROTEIN (conditioning on
a different target's map). A result no better than the wrong-protein arm means the model is
not reading the images.

The reference may be built from the particles being posed: that is circular for a resolution
claim but not for a pose claim, since predicted angles are scored against the star file and
the reference only supplies a frame. Pass a map from an independent half for resolution work.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.model import (INPUT_MODES, RefConditionedPoseNet, make_input, render_templates,  # noqa: E402
                   whiten_filter)
from archer.so3_grid import geodesic_deg, nearest_grid_index, so3_grid_rotmats  # noqa: E402

RELION_ANGLES = ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]


def fourier_crop_2d(img: torch.Tensor, d_out: int) -> torch.Tensor:
    """(N,D,D) real -> (N,d_out,d_out) real, keeping the low-frequency block.

    Must match how the training corpus was built: its volumes are Fourier crops, so real
    particles have to enter the network through the same operation or the spectral content
    the model was trained on is not what it receives.
    """
    d_in = img.shape[-1]
    if d_out == d_in:
        return img
    F = torch.fft.fftshift(torch.fft.fft2(img), dim=(-2, -1))
    s = (d_in - d_out) // 2
    F = F[..., s:s + d_out, s:s + d_out]
    return torch.fft.ifft2(torch.fft.ifftshift(F, dim=(-2, -1))).real


def load_map_as_ft(path: str, d_out: int):
    """Read an .mrc reference map, Fourier-crop to d_out, return (vol_ft, vox_size)."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        vol = np.asarray(m.data, dtype=np.float32)
        vox = float(m.voxel_size.x)
    v = torch.from_numpy(vol)
    D = v.shape[-1]
    ft = torch.fft.fftn(v)
    if D > d_out:
        fts = torch.fft.fftshift(ft)
        s = (D - d_out) // 2
        ft = torch.fft.ifftshift(fts[s:s + d_out, s:s + d_out, s:s + d_out])
        vox = vox * D / d_out
    v2 = torch.fft.ifftn(ft).real
    v2 = v2 / v2.std().clamp_min(1e-8)
    return torch.fft.fftn(v2), vox


def background_normalize(img: torch.Tensor, mask_frac=0.75) -> torch.Tensor:
    d = img.shape[-1]
    yy, xx = torch.meshgrid(torch.arange(d), torch.arange(d), indexing="ij")
    r = torch.sqrt((yy - d / 2).float() ** 2 + (xx - d / 2).float() ** 2)
    bg = r > (mask_frac * d / 2)
    m = img[..., bg].mean(dim=-1, keepdim=True)[..., None]
    s = img[..., bg].std(dim=-1, keepdim=True)[..., None].clamp_min(1e-8)
    return (img - m) / s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--star", required=True)
    ap.add_argument("--particles_dir", required=True)
    ap.add_argument("--ref_map", required=True)
    ap.add_argument("--wrong_ref_map", default=None, help="a DIFFERENT target's map (anchor)")
    ap.add_argument("--n_particles", type=int, default=4000)
    ap.add_argument("--shift_signs", nargs="*", type=float, default=[1.0, -1.0],
                    help="origin-shift sign convention(s) to try. RELION's is verified "
                         "empirically here, not assumed. Pass nothing to skip re-centring "
                         "entirely (reproduces the uncentred control).")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--synthetic_control", action="store_true",
                    help="ALSO evaluate SYNTHETIC particles generated from --ref_map. This is "
                         "the decisive disambiguation: 'real images are out of distribution' "
                         "and 'this reference map is mishandled' produce identical symptoms. "
                         "If synthetic-from-this-map works, the map/template path is sound and "
                         "the failure is the real images; if it fails too, the map handling is "
                         "broken and the real-data conclusion would be unfounded.")
    ap.add_argument("--invert_contrast", action="store_true",
                    help="also try sign-flipped real particles -- cryo-EM contrast convention "
                         "(protein dark vs light) is a common silent mismatch against "
                         "positive-density synthetic projections")
    ap.add_argument("--uncentered", action="store_true",
                    help="use the ORIGINAL uncentred rotation origin, to match a checkpoint "
                         "trained before the centring fix. MUST agree with how the checkpoint "
                         "was trained: this script renders templates AND (in the synthetic "
                         "control) generates particles, and mixing the two conventions makes "
                         "the task unsolvable rather than merely harder.")
    ap.add_argument("--transpose_pose", action="store_true", default=True,
                    help="R_ours = R_pares^T (cryoPARES computes R @ f_xyz, we compute "
                         "R^T @ f_xyz). intr_ZYZ(rot,tilt,psi).T is the only variant that "
                         "reconstructs above the shuffled floor.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    centered = not args.uncentered

    import mrcfile
    import starfile
    from scipy.spatial.transform import Rotation as R

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(args.ckpt, map_location=device, weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    D = 64
    grid = so3_grid_rotmats(targs["hp_order"]).to(device)
    model = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(device)
    model.load_state_dict(st["model"]); model.eval()
    print(f"ckpt step {st['step']}  grid N={grid.shape[0]}  input_mode={imode}", flush=True)

    d = starfile.read(args.star)
    parts, optics = d["particles"], d["optics"]
    rng = np.random.default_rng(0)
    take = min(args.n_particles, len(parts))
    idx = np.sort(rng.choice(len(parts), size=take, replace=False))
    sel = parts.iloc[idx]

    native_px = float(optics["rlnImagePixelSize"].iloc[0])
    native_box = int(optics["rlnImageSize"].iloc[0])
    eff_px = native_px * native_box / D
    print(f"{take} real particles, {native_box}px @ {native_px:.4f} A/px "
          f"-> Fourier-cropped to {D}px @ {eff_px:.3f} A/px", flush=True)

    # ---- load particle images from their .mrcs stacks ----
    from collections import defaultdict
    groups = defaultdict(list)
    for row_i, name in enumerate(sel["rlnImageName"].tolist()):
        n, f = name.split("@")
        groups[f].append((row_i, int(n) - 1))
    imgs = torch.empty(take, native_box, native_box)
    for f, items in groups.items():
        path = osp.join(args.particles_dir, osp.basename(f))
        with mrcfile.mmap(path, mode="r", permissive=True) as m:
            for row_i, k in items:
                imgs[row_i] = torch.from_numpy(np.asarray(m.data[k], dtype=np.float32))

    # Re-centre using the star file's origin shifts, BEFORE cropping. Training particles are
    # centred by construction; real ones carry a median 2.78 px residual shift (p95 ~8 px), so
    # feeding them uncentred puts them out of distribution and destroys pose prediction. Both
    # sign conventions are measured here rather than one being assumed.
    sx = torch.from_numpy(sel["rlnOriginXAngst"].to_numpy(np.float32) / native_px)
    sy = torch.from_numpy(sel["rlnOriginYAngst"].to_numpy(np.float32) / native_px)
    print(f"re-centring: median |shift| = {float(sx.abs().median()):.2f} px "
          f"(x), {float(sy.abs().median()):.2f} px (y) at native sampling", flush=True)

    from archer.conventions import apply_shift_correction

    imgs_by_sign = {}
    for sgn in (args.shift_signs or [1.0]):
        ft = apply_shift_correction(torch.fft.fft2(imgs), sx, sy, sign=float(sgn))
        im = torch.fft.ifft2(ft).real
        im = fourier_crop_2d(im, D)
        imgs_by_sign[sgn] = background_normalize(im)
        if args.invert_contrast:
            imgs_by_sign[f"{sgn}/inv"] = -imgs_by_sign[sgn]
    if args.shift_signs is None:
        imgs_by_sign = {None: background_normalize(fourier_crop_2d(imgs, D))}

    # ---- CTF on the cropped grid, from the star file's own values ----
    from archer.episodes import Optics, ctf_2d
    opt = Optics(voltage_kV=float(optics["rlnVoltage"].iloc[0]),
                 cs_mm=float(optics["rlnSphericalAberration"].iloc[0]),
                 amp_contrast=float(optics["rlnAmplitudeContrast"].iloc[0]),
                 pixel_size=eff_px)
    ctf = ctf_2d(D, sel["rlnDefocusU"].to_numpy(np.float32),
                 sel["rlnDefocusV"].to_numpy(np.float32),
                 sel["rlnDefocusAngle"].to_numpy(np.float32), opt, device="cpu")

    R_true = torch.from_numpy(
        (R.from_euler("ZYZ", sel[RELION_ANGLES].to_numpy(np.float64),
                      degrees=True).as_matrix().transpose(0, 2, 1)
         if args.transpose_pose else
         R.from_euler("ZYZ", sel[RELION_ANGLES].to_numpy(np.float64), degrees=True).as_matrix())
    ).float().to(device)

    results = {}
    base_refs = [("reference (10409 map)", args.ref_map)]
    if args.wrong_ref_map:
        base_refs.append(("WRONG protein map", args.wrong_ref_map))
    refs = [(f"{lab} [shift {sgn}]", path, sgn)
            for sgn in imgs_by_sign for lab, path in base_refs]

    for label, path, sgn in refs:
        imgs_use = imgs_by_sign[sgn]
        vol_ft, rvox = load_map_as_ft(path, D)
        print(f"\n{label}: {osp.basename(path)}  -> D={D} @ {rvox:.3f} A/px", flush=True)
        vol_ft = vol_ft.to(device)
        # no_grad is REQUIRED here, not merely an optimisation: without it the encoder retains
        # activations for every template against a backward pass that never comes. At hp_order 2
        # (4,608 templates) that fits; at hp_order 3 (36,864) it OOMs a 44 GB card.
        embs = []
        with torch.no_grad():
            for s in range(0, grid.shape[0], 1024):
                t = render_templates(vol_ft, grid[s:s + 1024], centered=centered).to(device)
                embs.append(model.encode_templates(t))
        tmpl = torch.cat(embs, 0)
        del embs
        torch.cuda.empty_cache()

        preds = []
        with torch.no_grad():
            for s in range(0, take, args.batch):
                x = make_input(imgs_use[s:s + args.batch].to(device),
                               ctf[s:s + args.batch].to(device), imode)
                preds.append(model.logits(model.encode_images(x), tmpl).argmax(dim=1))
        pred = grid[torch.cat(preds)]
        err = geodesic_deg(pred, R_true).cpu()
        results[label] = {"median": float(err.median()), "mean": float(err.mean()),
                          "frac15": float((err < 15).float().mean()),
                          "frac30": float((err < 30).float().mean()),
                          "frac60": float((err < 60).float().mean())}

    # ---- CONTROL: synthetic particles from the SAME reference map ----
    if args.synthetic_control:
        from archer.episodes import RealNoiseGenerator
        from archer.slicing import centered_slice_batch, extract_central_slice_batch
        vol_ft, rvox = load_map_as_ft(args.ref_map, D)
        n_syn = min(1024, take)
        Rs = torch.from_numpy(R.random(n_syn, random_state=0).as_matrix()).float()
        clean = (centered_slice_batch if centered else extract_central_slice_batch)(
            vol_ft, Rs, D)
        c = ctf[:n_syn]
        sig = torch.fft.ifft2(clean * c).real
        sig = sig / sig.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        ng = RealNoiseGenerator(osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))),
                                         "data", "noise_model_D64.pt"), device="cpu")
        obs = sig + ng.sample(n_syn, D) / np.sqrt(0.1)
        volg = vol_ft.to(device)
        embs = []
        with torch.no_grad():
            for s_ in range(0, grid.shape[0], 1024):
                t = render_templates(volg, grid[s_:s_ + 1024], centered=centered).to(device)
                embs.append(model.encode_templates(t))
        tmpl = torch.cat(embs, 0)
        preds = []
        with torch.no_grad():
            for s_ in range(0, n_syn, args.batch):
                x = make_input(obs[s_:s_ + args.batch].to(device),
                               c[s_:s_ + args.batch].to(device), imode)
                preds.append(model.logits(model.encode_images(x), tmpl).argmax(dim=1))
        e = geodesic_deg(grid[torch.cat(preds)], Rs.to(device)).cpu()
        results["CONTROL synth from ref_map"] = {
            "median": float(e.median()), "mean": float(e.mean()),
            "frac15": float((e < 15).float().mean()), "frac30": float((e < 30).float().mean()),
            "frac60": float((e < 60).float().mean())}

    # ---- chance anchor: same ground truth, shuffled pairing ----
    perm = torch.from_numpy(rng.permutation(take))
    ch = geodesic_deg(R_true, R_true[perm.to(device)]).cpu()
    results["CHANCE (shuffled GT)"] = {"median": float(ch.median()), "mean": float(ch.mean()),
                                       "frac15": float((ch < 15).float().mean()),
                                       "frac30": float((ch < 30).float().mean()),
                                       "frac60": float((ch < 60).float().mean())}

    print("\n" + "=" * 76)
    print("REAL PARTICLES vs RELION CONSENSUS POSES")
    print("=" * 76)
    print(f"{'condition':>24} {'median':>9} {'mean':>9} {'<15deg':>8} {'<30deg':>8} {'<60deg':>8}")
    for k, v in results.items():
        print(f"{k:>24} {v['median']:>9.1f} {v['mean']:>9.1f} {v['frac15']:>8.4f} "
              f"{v['frac30']:>8.4f} {v['frac60']:>8.4f}")

    chance = results["CHANCE (shuffled GT)"]
    real = max((v for k, v in results.items() if k.startswith("reference")),
               key=lambda v: v["frac15"])
    print("-" * 76)
    if real["frac15"] > 3 * max(chance["frac15"], 1e-4) and real["median"] < chance["median"] - 10:
        print("VERDICT: clears chance on real data.")
    else:
        print("VERDICT: does NOT clear chance on real data. Check the conventions first with")
        print("`python pipeline.py verify` -- a null here is usually a pipeline defect.")

    with open(args.out, "w") as f:
        json.dump({"ckpt": args.ckpt, "n_particles": take, "eff_px": eff_px,
                   "results": results}, f, indent=2)
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()

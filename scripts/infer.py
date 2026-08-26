#!/usr/bin/env python
"""Pose your own particles with a trained ARCHER model.

    python scripts/infer.py --star p.star --particles_dir <dir> --ref_map ref.mrc --out poses.star

Needs particles (angles optional) and a reference map of the same molecule. `--refine` adds the
off-grid step, `--iters N` alternates reconstruct/re-score, `--shuffled_control` runs the null.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer import conventions as CV  # noqa: E402
from archer.diffusion_head import restore_denoiser  # noqa: E402
from archer.model import (INPUT_MODES, RefConditionedPoseNet, make_input,  # noqa: E402
                          render_templates)
from archer.paths import DEFAULT_CKPT, require  # noqa: E402
from archer.refine import classical_refine  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.so3_grid import so3_grid_rotmats  # noqa: E402


def zscore(x):
    return (x - x.mean(dim=(-2, -1), keepdim=True)) / x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def rotmats_to_relion_euler(R: torch.Tensor) -> np.ndarray:
    """(N,3,3) -> (N,3) degrees [rot, tilt, psi], inverting conventions.py's mapping."""
    from scipy.spatial.transform import Rotation as Rot
    M = R.detach().cpu().numpy().astype(np.float64)
    if CV.TRANSPOSE_POSE:
        M = np.transpose(M, (0, 2, 1))
    return Rot.from_matrix(M).as_euler(CV.EULER_SEQ, degrees=True)


def geodesic_deg(A, B):
    tr = (A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1)))


@torch.no_grad()
def pose_once(net, imode, denoiser, obs, ctf, ref_ft, grid, dev, batch, refine, tchunk=1024):
    """Network argmax over the grid, optionally + the curvature step. Returns (R, confidence)."""
    embs = [net.encode_templates(render_templates(ref_ft, grid[s:s + tchunk]).to(dev))
            for s in range(0, grid.shape[0], tchunk)]
    temb = torch.cat(embs, 0)
    del embs

    N = obs.shape[0]
    R = torch.empty(N, 3, 3, device=dev)
    conf = torch.empty(N, device=dev)
    logM = float(np.log(grid.shape[0]))
    for s in range(0, N, batch):
        e = slice(s, min(s + batch, N))
        u = net.encode_images(make_input(obs[e], ctf[e], imode, denoiser=denoiser))
        lg = net.logits(u, temb)
        p = torch.softmax(lg, dim=1)
        conf[e] = 1.0 + (p * torch.log(p.clamp_min(1e-12))).sum(1) / logM
        R[e] = grid[lg.argmax(1)]
        if refine:
            R[e] = classical_refine(u, R[e], lambda rr: net.encode_templates(
                render_templates(ref_ft, rr).to(dev)))
    del temb
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return R, conf


def phase_scramble(vol_ft: torch.Tensor) -> torch.Tensor:
    """Same power spectrum, destroyed structure -- the reference-side null."""
    g = torch.Generator(device="cpu").manual_seed(0)
    ph = torch.rand(vol_ft.shape, generator=g).to(vol_ft.device) * 2 * np.pi
    return vol_ft.abs() * torch.exp(1j * ph)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--star", required=True, help="particles to pose")
    ap.add_argument("--particles_dir", required=True, help="directory holding the .mrcs stacks")
    ap.add_argument("--ref_map", required=True, help="reference volume (see the header)")
    ap.add_argument("--out", required=True, help="output star file")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--D", type=int, default=64, help="working box after Fourier cropping")
    ap.add_argument("--n", type=int, default=None,
                    help="pose only n particles -- a reproducible random subset (seed 0), "
                         "NOT the first n rows of the star file")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--refine", action="store_true", help="add the off-grid curvature step")
    ap.add_argument("--iters", type=int, default=0,
                    help="reconstruct/re-score rounds after the first pass (label-free)")
    ap.add_argument("--recon_snr", type=float, default=1.0, help="Wiener constant for --iters")
    ap.add_argument("--reconstruct", default=None, help="also write this reconstruction (.mrc)")
    ap.add_argument("--shuffled_control", action="store_true",
                    help="ALSO pose against a phase-scrambled reference (the null)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import starfile as sf
    from archer.scoring import score_against

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    require(a.star, "particle star file")
    require(a.ref_map, "reference map")
    require(a.ckpt, "checkpoint (run scripts/download_weights.py)")

    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    net = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(dev).eval()
    net.load_state_dict(st["model"])
    denoiser = restore_denoiser(st, dev)
    grid = so3_grid_rotmats(targs["hp_order"]).to(dev)
    print(f"model {osp.basename(a.ckpt)} @ step {st['step']}  |  {imode}  |  "
          f"grid {grid.shape[0]} (hp_order {targs['hp_order']})", flush=True)

    p = CV.load_real_particles(a.star, a.particles_dir, a.D, n=a.n, device=dev)
    # Two different samplings: load_map returns the REFERENCE's effective A/px, which only
    # equals the particles' when the map was built from these particles at this box.
    ref_ft, ref_apix = CV.load_map(a.ref_map, a.D, device=dev)
    apix = p["apix"]
    obs = zscore(torch.fft.ifft2(p["img_ft"]).real)
    ctf = p["ctf"]
    print(f"{p['n']} particles at {apix:.2f} A/px (working box {a.D}, Nyquist {2 * apix:.2f} A), "
          f"reference at {ref_apix:.2f} A/px", flush=True)
    if not (2.0 <= apix <= 10.0):
        print(f"  WARNING: {apix:.2f} A/px is outside the 2-10 A/px range the model was "
              f"trained on. Change --D so the cropped sampling lands inside it.", flush=True)

    R, conf = pose_once(net, imode, denoiser, obs, ctf, ref_ft, grid, dev, a.batch, a.refine)
    summary = {"n": int(p["n"]), "apix": float(apix), "ref_apix": float(ref_apix),
               "ckpt": osp.basename(a.ckpt),
               "step": int(st["step"]), "iters": int(a.iters), "refine": bool(a.refine),
               "mean_confidence": float(conf.mean())}
    print(f"  pass 0 (model argmax{'+refine' if a.refine else ''}): "
          f"mean confidence {conf.mean():.4f}", flush=True)

    for it in range(1, a.iters + 1):
        vol = centered_backproject(p["img_ft"], R, ctf, a.D, a.recon_snr, dev)
        vft = torch.fft.fftn(vol.real if torch.is_complex(vol) else vol)
        newR = torch.empty_like(R)
        for s in range(0, p["n"], a.batch):
            e = slice(s, min(s + a.batch, p["n"]))
            newR[e] = grid[score_against(vft, p["img_ft"][e], ctf[e], grid, a.D, dev).argmax(1)]
        moved = float(geodesic_deg(R, newR).median())
        R = newR
        print(f"  iter {it}: median pose movement {moved:.2f} deg", flush=True)
        summary[f"iter{it}_median_movement_deg"] = moved

    # If the star file already carried angles, say how far we landed from them. This is an
    # AGREEMENT number, not an accuracy: the star's own angles are themselves an estimate.
    if p["R"] is not None:
        d = geodesic_deg(R, p["R"])
        summary["agreement_with_input_angles"] = {
            "median_deg": float(d.median()), "frac_within_15deg": float((d < 15).float().mean())}
        print(f"  agreement with the star's existing angles: median {float(d.median()):.2f} deg, "
              f"{float((d < 15).float().mean()):.3f} within 15 deg", flush=True)

    if a.shuffled_control:
        Rn, cn = pose_once(net, imode, denoiser, obs, ctf, phase_scramble(ref_ft), grid, dev,
                           a.batch, False)
        summary["shuffled_reference_control"] = {"mean_confidence": float(cn.mean())}
        if p["R"] is not None:
            dn = geodesic_deg(Rn, p["R"])
            summary["shuffled_reference_control"]["median_deg"] = float(dn.median())
            print(f"  NULL (phase-scrambled reference): median {float(dn.median()):.2f} deg, "
                  f"mean confidence {float(cn.mean()):.4f}  <- your real run must beat this",
                  flush=True)
        else:
            print(f"  NULL (phase-scrambled reference): mean confidence {float(cn.mean()):.4f}",
                  flush=True)

    # ---------------------------------------------------------------- write
    eul = rotmats_to_relion_euler(R)
    rows = p["star_rows"].copy()
    rows["rlnAngleRot"], rows["rlnAngleTilt"], rows["rlnAnglePsi"] = eul[:, 0], eul[:, 1], eul[:, 2]
    rows["rlnArcherConfidence"] = conf.cpu().numpy()
    d = sf.read(a.star)
    os.makedirs(osp.dirname(osp.abspath(a.out)) or ".", exist_ok=True)
    sf.write({"optics": d["optics"], "particles": rows} if isinstance(d, dict) else rows,
             a.out, overwrite=True)
    print(f"\nwrote {a.out}  ({p['n']} particles)", flush=True)

    if a.reconstruct:
        vol = centered_backproject(p["img_ft"], R, ctf, a.D, a.recon_snr, dev)
        vol = vol.real if torch.is_complex(vol) else vol
        import mrcfile
        with mrcfile.new(a.reconstruct, overwrite=True) as m:
            m.set_data(vol.cpu().numpy().astype(np.float32))
            m.voxel_size = apix
        print(f"wrote {a.reconstruct}  ({a.D}^3 at {apix:.2f} A/px)", flush=True)

    js = osp.splitext(a.out)[0] + "_summary.json"
    json.dump(summary, open(js, "w"), indent=2)
    print(f"wrote {js}", flush=True)
    print("INFER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Run the scorer on a CESPED target and emit RELION starfiles its evaluator accepts.

    python scripts/predict_cesped_starfile.py --target 10409 \
        --ckpt weights/archer_base_2M.pt --refine --out_dir preds/

Writes two starfiles per arm, one per half-set, with rlnAngleRot/Tilt/Psi replaced and every
other column preserved. Shifts are kept as-is because this estimator does not solve for
translations and CESPED is scored with --prediction_type SO3, which supplies them from ground
truth for every method equally.

Arms: `raw` (grid argmax) and, with --refine, `newton` (curvature-scaled local ascent on the
frozen score field).

GOLD-STANDARD INDEPENDENCE IS ENFORCED. Half-set 1 particles are posed against a reference
reconstructed from half-set 2, and vice versa. Posing both halves against one shared reference
lets information cross between them, and the half2half FSC then measures reproducibility rather
than resolution -- it can improve while the poses sit at chance. `--shared_reference` exists
only to demonstrate that inflation and warns when used.

THE ANGLE CONVENTION IS CHECKED, NOT ASSUMED. The pose matrix here is
`from_euler("ZYZ", [rot, tilt, psi]).as_matrix().T`, so inverting it needs
`from_matrix(R.T).as_euler("ZYZ")`. A round-trip assertion runs on the ground-truth angles
before anything is written: a silent convention error would produce a plausible starfile and a
meaningless benchmark number.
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
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from archer.paths import ROOT, CESPED_ROOT  # noqa: E402

from archer import conventions as CV  # noqa: E402
from archer.slicing import centered_backproject  # noqa: E402
from archer.model import INPUT_MODES, RefConditionedPoseNet, make_input, render_templates  # noqa: E402
from archer.refine import classical_refine, newton_direction, so3_exp  # noqa: E402
from archer.so3_grid import geodesic_deg, so3_grid_rotmats  # noqa: E402


@torch.no_grad()
def classical_diag_score(vol_ft, y_ft, ctf, R, D, dev, shell_max=16, chunk=64):
    """Per-shell normalised correlation of particle i against the projection at ITS OWN R_i.

    `archer.scoring.score_against` scores every particle against every SHARED grid pose, which
    is what a global search needs. Curvature refinement needs the diagonal instead -- each
    particle at its own seven probe rotations -- so this computes only the matched pairs. The
    per-shell normalisation is identical to score_against's, so the refined scorer and the
    global search remain the same objective rather than two similar-looking ones.
    """
    from archer.slicing import centered_slice_batch
    f = torch.fft.fftfreq(D, device=dev) * D
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    sidx = torch.sqrt(fx ** 2 + fy ** 2).round().long().reshape(-1)
    out = torch.zeros(y_ft.shape[0], device=dev)
    for i in range(0, y_ft.shape[0], chunk):
        e = slice(i, min(i + chunk, y_ft.shape[0]))
        t = centered_slice_batch(vol_ft, R[e], D).reshape(R[e].shape[0], -1)
        yk_all = (y_ft[e].reshape(-1, D * D) * ctf[e].reshape(-1, D * D).to(torch.complex64))
        acc = torch.zeros(t.shape[0], device=dev)
        for k in range(1, min(shell_max, D // 2) + 1):
            m = sidx == k
            if m.sum() < 4:
                continue
            tk, yk = t[:, m], yk_all[:, m]
            num = (yk.real * tk.real).sum(1) + (yk.imag * tk.imag).sum(1)
            den = (yk.abs().pow(2).sum(1).sqrt().clamp_min(1e-20)
                   * tk.abs().pow(2).sum(1).sqrt().clamp_min(1e-20))
            acc = acc + num / den
        out[e] = acc
    return out


@torch.no_grad()
def classical_newton(vol_ft, y_ft, ctf, R0, D, dev, n_steps=4, eps_deg=1.0, shell_max=16):
    """Curvature-scaled refinement driven by the CLASSICAL correlation instead of a learned score.

    THIS IS THE SCORER-AGNOSTIC TEST. The curvature argument is about the shape of the alignment
    landscape, which is a property of the specimen and the band -- not of any network. If it is
    right, the same seven-projection Newton step must improve the classical matched filter too.
    If it only helps the learned model, the effect is a quirk of that embedding and the general
    claim collapses. Reported either way.
    """
    R = R0
    e = np.deg2rad(eps_deg)
    for _ in range(n_steps):
        s0 = classical_diag_score(vol_ft, y_ft, ctf, R, D, dev, shell_max)
        g, h = [], []
        for j in range(3):
            ax = torch.zeros(R.shape[0], 3, device=dev)
            ax[:, j] = e
            sp = classical_diag_score(vol_ft, y_ft, ctf, torch.bmm(R, so3_exp(ax)), D, dev,
                                      shell_max)
            sm = classical_diag_score(vol_ft, y_ft, ctf, torch.bmm(R, so3_exp(-ax)), D, dev,
                                      shell_max)
            g.append((sp - sm) / (2 * e))
            h.append((sp + sm - 2 * s0) / (e * e))
        R = torch.bmm(R, so3_exp(newton_direction(torch.stack(g, 1), torch.stack(h, 1))))
    return R


def rotmats_to_relion_euler(R: torch.Tensor) -> np.ndarray:
    """(N,3,3) -> (N,3) degrees [rot, tilt, psi], inverting conventions.py's documented mapping."""
    from scipy.spatial.transform import Rotation as Rot
    M = R.detach().cpu().numpy().astype(np.float64)
    if CV.TRANSPOSE_POSE:
        M = np.transpose(M, (0, 2, 1))
    return Rot.from_matrix(M).as_euler(CV.EULER_SEQ, degrees=True)


def relion_euler_to_rotmats(eul: np.ndarray) -> torch.Tensor:
    from scipy.spatial.transform import Rotation as Rot
    M = Rot.from_euler(CV.EULER_SEQ, np.asarray(eul, dtype=np.float64), degrees=True).as_matrix()
    if CV.TRANSPOSE_POSE:
        M = np.transpose(M, (0, 2, 1))
    return torch.from_numpy(M).float()


@torch.no_grad()
def score_and_pose(net, imode, part, ref_ft, grid, device, refine, args):
    """(R_raw, R_ref, conf). Templates are encoded once and reused across particle chunks."""
    img = torch.fft.ifft2(part["img_ft"].to(device)).real
    ctf = part["ctf"].to(device)
    embs = []
    for s in range(0, grid.shape[0], args.tchunk):
        t = render_templates(ref_ft, grid[s:s + args.tchunk], centered=True).to(device)
        embs.append(net.encode_templates(t))
    temb = torch.cat(embs, 0)
    del embs

    N = img.shape[0]
    R_raw = torch.empty(N, 3, 3, device=device)
    R_ref = torch.empty(N, 3, 3, device=device) if refine else None
    conf = torch.empty(N, device=device)
    logM = float(np.log(grid.shape[0]))

    for s in range(0, N, args.pchunk):
        e = slice(s, min(s + args.pchunk, N))
        u = net.encode_images(make_input(img[e], ctf[e], imode))
        lg = net.logits(u, temb)
        p = torch.softmax(lg, dim=1)
        conf[e] = 1.0 + (p * torch.log(p.clamp_min(1e-12))).sum(1) / logM
        R_raw[e] = grid[lg.argmax(1)]
        if refine:
            # The template encoder must be re-rendered at the CURRENT rotation each probe, which
            # is why refinement cannot reuse `temb`: it is defined only on grid points.
            def enc_at(Rx):
                return net.encode_templates(
                    render_templates(ref_ft, Rx, centered=True).to(device))
            R_ref[e] = classical_refine(u, R_raw[e], enc_at, n_steps=args.refine_steps,
                                        eps_deg=args.probe_eps_deg, mode="newton")
        del lg, p, u
        if (s // args.pchunk) % 20 == 0:
            print(f"    {min(s + args.pchunk, N)}/{N}", flush=True)
    del temb
    torch.cuda.empty_cache()
    return R_raw, R_ref, conf


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--target", default="10409")
    ap.add_argument("--cesped_root", default=CESPED_ROOT)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--n_per_half", type=int, default=20000,
                    help="particles scored per half-set, or 0 for ALL. CESPED's evaluator "
                         "requires ALL of them: it asserts the predicted rlnImageName column "
                         "`.equals()` the benchmark's, so any subset -- however large -- fails "
                         "with an id mismatch (203,000 per half-set for 10409). Use 0 for the "
                         "official metrics; a subset is only for quick angular-error checks, "
                         "and then the SAME value must be used for every method compared.")
    ap.add_argument("--n_ref", type=int, default=20000,
                    help="particles used to build the opposite half's reference")
    ap.add_argument("--hp_order", type=int, default=3)
    ap.add_argument("--recon_snr", type=float, default=1.0)
    ap.add_argument("--scorer", default="model", choices=["model", "classical"],
                    help="classical = per-shell normalised correlation (the matched filter), the "
                         "same objective used in the head-to-head where it scored 0.6035 against "
                         "the learned model's 0.4197. Running it through THIS script guarantees "
                         "identical particles, references and grid, so the only difference is "
                         "the scorer.")
    ap.add_argument("--refine", action="store_true",
                    help="also emit Newton-refined poses (the headline zero-parameter result)")
    ap.add_argument("--refine_steps", type=int, default=4)
    ap.add_argument("--probe_eps_deg", type=float, default=1.0)
    ap.add_argument("--shared_reference", action="store_true",
                    help="DEMONSTRATION ONLY: pose both halves against one shared reference, "
                         "which breaks gold-standard independence and inflates half2half FSC")
    ap.add_argument("--class_chunk", type=int, default=8192,
                    help="particles per classical-scoring chunk; the full score matrix is "
                         "N x |grid| and does not fit for a CESPED-sized halfset")
    ap.add_argument("--tchunk", type=int, default=2048)
    ap.add_argument("--pchunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: no CUDA device. This is GPU-only by project policy.")
    device = torch.device("cuda")
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    imode = targs.get("input_mode", "raw_flip")
    net = RefConditionedPoseNet(size=targs["size"], img_in_ch=INPUT_MODES[imode]).to(device).eval()
    net.load_state_dict(st["model"])
    print(f"FROZEN scorer {args.ckpt} @ step {st['step']} (size={targs['size']}, {imode})",
          flush=True)

    pdir = osp.join(args.cesped_root, args.target)
    star0 = osp.join(pdir, "particles_0.star")
    star1 = osp.join(pdir, "particles_1.star")
    for s in (star0, star1):
        if not osp.isfile(s):
            raise SystemExit(f"missing {s}")

    grid = so3_grid_rotmats(args.hp_order).to(device)

    # Load both half-sets once. CESPED stores them as separate star files, each already carrying
    # its own rlnRandomSubset, which is what the evaluator keys on.
    print("loading particles ...", flush=True)
    halves = {}
    for hid, star in ((0, star0), (1, star1)):
        halves[hid] = {
            # n=None keeps every particle in FILE ORDER, which is what the evaluator's
            # `.equals()` on the image-name column demands -- order as well as membership.
            "score": CV.load_real_particles(star, pdir, args.D,
                                            n=(args.n_per_half or None),
                                            seed=args.seed, device="cpu"),
            "ref": CV.load_real_particles(star, pdir, args.D, n=args.n_ref,
                                          seed=args.seed + 101, device="cpu"),
            "star": star,
        }
        print(f"  half{hid}: {halves[hid]['score']['img_ft'].shape[0]} to score, "
              f"{halves[hid]['ref']['img_ft'].shape[0]} for the reference", flush=True)

    # CONVENTION ROUND-TRIP, on real ground-truth poses, before anything is written.
    gt0 = halves[0]["score"]["R"]
    back = relion_euler_to_rotmats(rotmats_to_relion_euler(gt0))
    err = float(geodesic_deg(back.to(gt0.dtype), gt0).max())
    print(f"convention round-trip max error {err:.2e} deg", flush=True)
    # The 0.1 deg threshold is not arbitrary. In float64 this round-trip closes to 2.7e-6 deg,
    # so the convention is exact; in float32 the max rises to ~0.04 deg, which is the
    # conditioning of the metric rather than an error -- geodesic_deg takes arccos((tr-1)/2),
    # whose derivative diverges as theta -> 0. A genuinely wrong convention (missing transpose,
    # swapped rot/psi, extrinsic vs intrinsic) produces tens of degrees, so 0.1 deg separates
    # the two cases with a wide margin.
    if err > 0.1:
        raise SystemExit(f"FATAL: euler<->matrix round-trip is broken ({err} deg). "
                         "Writing a starfile now would produce a meaningless benchmark number.")

    def build_ref(hid):
        p = halves[hid]["ref"]
        v = centered_backproject(p["img_ft"].to(device), p["R"].to(device),
                                 p["ctf"].to(device), args.D, args.recon_snr, device)
        return torch.fft.fftn(v.real if torch.is_complex(v) else v)

    if args.shared_reference:
        print("WARNING --shared_reference: gold-standard independence is BROKEN on purpose",
              flush=True)
        shared = build_ref(0)
        refs = {0: shared, 1: shared}
    else:
        # half 0 is posed against a reference built from half 1, and vice versa
        refs = {0: build_ref(1), 1: build_ref(0)}
    print("references built", flush=True)

    import starfile as sf
    summary = {"ckpt": args.ckpt, "target": args.target, "args": vars(args), "halves": {}}

    for hid in (0, 1):
        print(f"scoring half{hid} ({args.scorer}) ...", flush=True)
        part = halves[hid]["score"]
        if args.scorer == "model":
            R_raw, R_ref, conf = score_and_pose(net, imode, part, refs[hid], grid, device,
                                                args.refine, args)
        else:
            from archer.scoring import score_against
            y_ft = part["img_ft"].to(device)
            ctf_c = part["ctf"].to(device)
            # CHUNK OVER PARTICLES. score_against returns the full (N, |grid|) score matrix, which
            # at the sizes CESPED actually requires is 203,000 x 36,864 x 4 B = 29.9 GiB and OOMs
            # a 44 GiB card. Only the argmax and the entropy are needed, so each chunk is reduced
            # before the next is scored and peak memory becomes chunk-sized (8192 -> 1.2 GiB).
            N = y_ft.shape[0]
            R_raw = torch.empty(N, 3, 3, device=device)
            conf = torch.empty(N, device=device)
            logM = float(np.log(grid.shape[0]))
            for s0 in range(0, N, args.class_chunk):
                sl = slice(s0, min(s0 + args.class_chunk, N))
                sc = score_against(refs[hid], y_ft[sl], ctf_c[sl], grid, args.D, device,
                                   shell_max=16)
                R_raw[sl] = grid[sc.argmax(1)]
                # confidence here is the softmax entropy of the CORRELATIONS, which is not on the
                # same scale as the model's logits; written only so the column exists, and CESPED
                # is run without --use_pred_confidence for every method.
                pr = torch.softmax(sc, dim=1)
                conf[sl] = 1.0 + (pr * torch.log(pr.clamp_min(1e-12))).sum(1) / logM
                del sc, pr
                torch.cuda.empty_cache()
                if (s0 // args.class_chunk) % 5 == 0:
                    print(f"    {min(s0 + args.class_chunk, N)}/{N}", flush=True)
            R_ref = (classical_newton(refs[hid], y_ft, ctf_c, R_raw, args.D, device,
                                      n_steps=args.refine_steps, eps_deg=args.probe_eps_deg)
                     if args.refine else None)
        R_true = part["R"].to(device)
        rec = {}
        for arm, Rp in (("raw", R_raw), ("newton", R_ref)):
            if Rp is None:
                continue
            e = geodesic_deg(Rp, R_true).cpu()
            rec[arm] = {"median_deg": float(e.median()), "mean_deg": float(e.mean()),
                        "lt2": float((e < 2).float().mean()),
                        "lt5": float((e < 5).float().mean()),
                        "lt15": float((e < 15).float().mean()), "n": int(e.numel())}
            print(f"  half{hid} {arm:7s} median {rec[arm]['median_deg']:6.2f}  "
                  f"<5deg {rec[arm]['lt5']:.4f}  <15deg {rec[arm]['lt15']:.4f}", flush=True)

            d = sf.read(halves[hid]["star"])
            # `star_rows` is the ALREADY-SUBSELECTED dataframe the loader used, in the same order
            # as img_ft. Re-reading the star and slicing it independently would risk a silent
            # row misalignment between predictions and metadata, which would look like a
            # plausible starfile and score as noise.
            parts = part["star_rows"].copy()
            if len(parts) != Rp.shape[0]:
                raise SystemExit(f"row mismatch: {len(parts)} star rows vs {Rp.shape[0]} poses")
            eul = rotmats_to_relion_euler(Rp)
            parts["rlnAngleRot"] = eul[:, 0]
            parts["rlnAngleTilt"] = eul[:, 1]
            parts["rlnAnglePsi"] = eul[:, 2]
            # CESPED weights particles by this only when --use_pred_confidence is passed; it is
            # written regardless so the option is available without re-running inference.
            parts["rlnParticleFigureOfMerit"] = conf.cpu().numpy()
            out = osp.join(args.outdir, f"preds_{arm}_half{hid}.star")
            sf.write({"optics": d["optics"], "particles": parts} if isinstance(d, dict)
                     else parts, out, overwrite=True)
            print(f"    wrote {out}", flush=True)
        summary["halves"][f"half{hid}"] = rec

    jp = osp.join(args.outdir, "prediction_summary.json")
    json.dump(summary, open(jp, "w"), indent=1)
    print(f"\nwritten {jp}", flush=True)
    print("Now score with scripts/cesped_official_eval.py using the SAME --prediction_type "
          "and --n_per_half as every other method in the table.", flush=True)


if __name__ == "__main__":
    main()

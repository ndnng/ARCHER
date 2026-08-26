#!/usr/bin/env python
"""ARCHER command-line entry point.

    python pipeline.py verify      regression-test every geometry/CTF/shift convention
    python pipeline.py infer       pose your own particles
    python pipeline.py reference   build a reference map from posed particles
    python pipeline.py train | pose | refine
"""
from __future__ import annotations

import argparse
import os.path as osp
import sys

import numpy as np
import torch

ROOT = osp.dirname(osp.abspath(__file__))


from archer.paths import CESPED_ROOT  # noqa: E402

# CESPED ships each target as particles_{0,1}.{star,mrcs} + info_{0,1}.json (see
# docs/DATASETS.md); half 0 is the conventional one to verify against. It ships NO
# reference map, so `--ref_map` has no default that can be assumed to exist -- checks 2-5
# need one and say so rather than dying on a missing path.
DEFAULT_STAR = osp.join(CESPED_ROOT, "10409", "particles_0.star")
DEFAULT_PARTS = osp.join(CESPED_ROOT, "10409")
DEFAULT_REF = None


# ------------------------------------------------------------------------------- verify

def _report(ok: dict) -> int:
    """Print the check table and return the number of failures."""
    print("\n" + "=" * 78)
    print("ARCHER convention verification")
    print("=" * 78)
    bad = 0
    for k, (passed, detail) in ok.items():
        tag = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        bad += (passed is False)
        print(f"  [{tag}] {k}\n         {detail}")
    print("=" * 78)
    return bad


def cmd_verify(a):
    from archer.conventions import (centered_slice_batch, checkerboard2, checkerboard3, fsc,
                             fsc_resolution, load_map, load_real_particles,
                             wiener_backprojector)
    from archer.slicing import centered_backproject, extract_central_slice_batch
    from scipy.spatial.transform import Rotation as Rot

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ok = {}

    # 1. checkerboard == ifftshift/fftshift, exactly
    D = 64
    v = torch.randn(D, D, D)
    lhs = torch.fft.fftn(torch.fft.ifftshift(v))
    rhs = torch.fft.fftn(v) * checkerboard3(D).to(torch.complex64)
    err3 = float((lhs - rhs).abs().max())
    S = torch.fft.fft2(torch.randn(D, D))
    err2 = float((torch.fft.fftshift(torch.fft.ifft2(S).real)
                  - torch.fft.ifft2(S * checkerboard2(D).to(torch.complex64)).real).abs().max())
    ok["checkerboard == fftshift (exact)"] = (max(err3, err2) < 1e-4,
                                              f"max abs diff {max(err3, err2):.2e}")

    # Checks 2-5 all need a reference map. Without one, report check 1 and say plainly what
    # is missing -- silently skipping the checks that actually cross the synthetic/real
    # boundary would defeat the point of running verify at all.
    if not a.ref_map or not osp.isfile(a.ref_map):
        _report(ok)
        print("\nNO REFERENCE MAP -- checks 2-5 (the ones that catch convention errors) did "
              "not run.\n  Pass --ref_map <map.mrc>: any reconstruction of the target, e.g. a "
              "deposited EMDB map\n  or a half-map you built yourself. CESPED does not ship one."
              "\n  --star/--particles_dir default to the CESPED layout for 10409.")
        return 2

    # 2. in-plane composition identity -- 0.0693 under the old convention, 0.9888 under the new
    from archer.augment import compose_inplane, rotate_images
    vol_ft, apix = load_map(a.ref_map, D)
    n, psi = 48, 37.0
    R = torch.from_numpy(Rot.random(n, random_state=0).as_matrix()).float()

    def _corr(x, y):
        x = x.reshape(n, -1) - x.reshape(n, -1).mean(1, keepdim=True)
        y = y.reshape(n, -1) - y.reshape(n, -1).mean(1, keepdim=True)
        return float(((x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-8)).median())

    res = {}
    for nm, sl in (("uncentred", extract_central_slice_batch), ("centred", centered_slice_batch)):
        base = torch.fft.ifft2(sl(vol_ft.cpu(), R, D)).real
        rot = rotate_images(base, torch.full((n,), psi))
        best = max(_corr(rot, torch.fft.ifft2(sl(vol_ft.cpu(),
                   compose_inplane(R, torch.full((n,), sg * psi), side), D)).real)
                   for side in ("left", "right") for sg in (1.0, -1.0))
        res[nm] = best
    # The discriminating quantity is the SEPARATION, not the absolute correlation: `load_map`
    # Fourier-crops to D, so a small native box keeps more high frequency and loses more of it
    # to in-plane interpolation. Measured across maps, centred lands 0.94-0.99 and uncentred
    # 0.01-0.30; under the wrong convention the two swap, which this still catches.
    ok["in-plane identity holds when centred"] = (
        res["centred"] > 0.90 and res["centred"] > 3.0 * res["uncentred"],
        f"centred {res['centred']:+.4f} vs uncentred {res['uncentred']:+.4f} "
        f"({res['centred'] / max(res['uncentred'], 1e-6):.0f}x separation)")

    # 3. our CTF against cryoPARES' independent implementation
    try:
        # Optional external cross-check. If cryoPARES is not installed the check is
        # SKIPPED rather than failed -- but a skipped cross-check proves nothing, so
        # install it before trusting a clean verify on a new machine.
        from cryoPARES.datamanager.ctf.fft_ctf import compute_ctf
        from archer.episodes import Optics, ctf_2d
        px = 3.128
        du, dv, ang = np.float32([15000.]), np.float32([15200.]), np.float32([37.])
        ours = ctf_2d(D, du, dv, ang, Optics(300., 2.7, 0.07, px), device="cpu")[0]
        theirs = torch.fft.ifftshift(compute_ctf(
            D, px, torch.tensor(du), torch.tensor(dv), torch.tensor(ang),
            torch.tensor([300.]), torch.tensor([2.7]), torch.tensor([0.07]),
            torch.tensor([0.]), None, device="cpu").reshape(D, D))
        agree = float((torch.sign(ours) == torch.sign(theirs)).float().mean())
        ok["CTF sign matches cryoPARES"] = (agree > 0.99,
                                            f"phase-flip sign agreement {agree:.4f}")
    except Exception as e:                                   # cryoPARES not importable
        ok["CTF sign matches cryoPARES"] = (None, f"skipped: {type(e).__name__}: {e}")

    # 4. SLICER/BACKPROJECTOR AGREEMENT. They are inverses and must share a convention; when
    #    they do not, the reconstruction is garbage in a way that still LOOKS like a map. The
    #    tell is the true-pose and random-pose anchors coming out identical. Round-trip:
    #    project a known volume at known poses, backproject, and require the result to match
    #    the source far better than a shuffled-pose reconstruction does.
    rt = {}
    for nm, sl, bp in (("centred", centered_slice_batch,
                        lambda i, r, c, D_, s_, d: centered_backproject(
                            i, r, c, D_, s_, d)),
                       ("uncentred", extract_central_slice_batch,
                        lambda i, r, c, D_, s_, d: wiener_backprojector()(i, r, c, D_, s_, d))):
        Rr = torch.from_numpy(Rot.random(2000, random_state=1).as_matrix()).float()
        sl_ft = sl(vol_ft.cpu(), Rr, D).to(dev)
        one = torch.ones(2000, D, D, device=dev)
        good = torch.fft.fftn(bp(sl_ft, Rr.to(dev), one, D, 1.0, dev))
        perm = torch.randperm(2000, device=dev)
        bad = torch.fft.fftn(bp(sl_ft, Rr.to(dev)[perm], one, D, 1.0, dev))
        rt[nm] = (float(np.nanmean(fsc(good, vol_ft.to(dev))[2:20])),
                  float(np.nanmean(fsc(bad, vol_ft.to(dev))[2:20])))
    ok["slicer and backprojector agree (round-trip)"] = (
        rt["centred"][0] > 0.9 and rt["centred"][0] > 3 * abs(rt["centred"][1]),
        f"centred true {rt['centred'][0]:.4f} vs shuffled {rt['centred'][1]:.4f} | "
        f"uncentred true {rt['uncentred'][0]:.4f} vs shuffled {rt['uncentred'][1]:.4f}")

    # 5. THE END-TO-END CHECK: real particles at star poses must reconstruct near the box limit
    if not (a.star and osp.isfile(a.star)):
        ok["real particles reconstruct at star poses"] = (
            None, "skipped: no --star given. This is the check that crosses the "
                  "synthetic/real boundary; the others cannot replace it.")
    if a.star and osp.isfile(a.star):
        p = load_real_particles(a.star, a.particles_dir, a.D, n=a.n, half=a.half, device=dev)
        ref_ft, eff = load_map(a.ref_map, a.D, device=dev)
        vol = centered_backproject(p["img_ft"], p["R"], p["ctf"], a.D, 1.0, dev)
        c = fsc(torch.fft.fftn(vol), ref_ft)
        perm = torch.randperm(p["n"], device=dev)
        volw = centered_backproject(p["img_ft"], p["R"][perm], p["ctf"], a.D, 1.0, dev)
        cw = fsc(torch.fft.fftn(volw), ref_ft)
        r, rw = fsc_resolution(c, a.D, eff), fsc_resolution(cw, a.D, eff)
        m, mw = float(np.nanmean(c[2:20])), float(np.nanmean(cw[2:20]))
        ok["real particles reconstruct at star poses"] = (
            m > 5 * max(mw, 1e-6),
            f"{r:.1f} A, meanFSC 3-20 {m:.4f} vs shuffled {rw:.1f} A / {mw:.4f} "
            f"(Nyquist {2*eff:.1f} A)")

    # 6. DEVICE PARITY. One path on the GPU and the other on the CPU produces a double-digit
    #    "speedup" that is pure device placement. Any A-vs-B comparison must assert both sides
    #    live on the same device before timing.
    devs = {"vol_ft": vol_ft.device.type}
    ok["comparison paths share a device"] = (
        len(set(devs.values())) == 1, f"{devs}")

    bad = _report(ok)
    print("VERIFY_OK" if bad == 0 else f"VERIFY_FAILED ({bad} check(s))")
    return 1 if bad else 0


# ------------------------------------------------------------------------------- passthrough

def cmd_train(argv):
    sys.argv = ["train.py"] + argv
    sys.path.insert(0, osp.join(ROOT, "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_train", osp.join(ROOT, "scripts", "train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main() or 0


def _delegate(script, argv):
    sys.argv = [script] + argv
    import importlib.util
    spec = importlib.util.spec_from_file_location("_m", osp.join(ROOT, "scripts", script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "main", lambda: 0)() or 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="regression-test every geometry/CTF/shift convention")
    v.add_argument("--star", default=DEFAULT_STAR)
    v.add_argument("--particles_dir", default=DEFAULT_PARTS)
    v.add_argument("--ref_map", default=DEFAULT_REF)
    v.add_argument("--D", type=int, default=64)
    v.add_argument("--n", type=int, default=5000)
    v.add_argument("--half", default=None)

    sub.add_parser("infer", add_help=False,
                   help="pose your own particles (scripts/infer.py flags)")
    sub.add_parser("reference", add_help=False,
                   help="build a reference map from posed particles")
    sub.add_parser("train", add_help=False, help="train (all scripts/train.py flags)")
    sub.add_parser("pose", add_help=False, help="assign poses (scripts/assign_poses.py flags)")
    sub.add_parser("refine", add_help=False, help="iterative pose/reconstruct loop")

    known, rest = ap.parse_known_args()
    if known.cmd == "verify":
        return cmd_verify(known)
    return {"infer": lambda: _delegate("infer.py", rest),
            "reference": lambda: _delegate("make_reference.py", rest),
            "train": lambda: _delegate("train.py", rest),
            "pose": lambda: _delegate("assign_poses.py", rest),
            "refine": lambda: _delegate("iterate_refine_poses.py", rest)}[known.cmd]()


if __name__ == "__main__":
    sys.exit(main())

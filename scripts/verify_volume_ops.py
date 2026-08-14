#!/usr/bin/env python
"""Verify archer.volume_ops numerically before it is allowed into training."""
import argparse, sys, os.path as osp, torch, numpy as np
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from archer.episodes import list_structures, load_volume
from archer.paths import FFT_CACHE
from archer.volume_ops import (CUBE_ROTATIONS, rotate_volume_cube, verify_rotcube_composition,
                               volume_projection_scale)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    structs = list_structures()
    if not structs:
        raise SystemExit(
            f"FATAL: no cached volumes under {FFT_CACHE}\n"
            "  This check needs the training corpus. See docs/DATASETS.md.")
    sid = structs[0]
    vol_ft, vox = load_volume(sid)
    print(f"{sid}  D={vol_ft.shape[-1]}  {vox:.2f} A/px\n")

    d = np.array([np.linalg.det(M) for M in CUBE_ROTATIONS])
    print(f"24 cube rotations: dets all +1 = {np.allclose(d, 1.0)}, "
          f"orthogonal = {all(np.allclose(M@M.T, np.eye(3)) for M in CUBE_ROTATIONS)}")

    vol = torch.fft.ifftn(vol_ft).real
    same = sum(int(torch.allclose(rotate_volume_cube(vol, k), vol)) for k in range(24))
    print(f"volume rotations that leave it unchanged: {same} (expect 1 -- the identity)")

    r = verify_rotcube_composition(vol_ft, n=12)
    print("\npose-composition candidates (median corr vs rotated-volume projection):")
    for k, v in sorted(r["per_candidate_median_corr"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:>6}: {v:+.4f}")
    print(f"  BEST {r['best']}  corr {r['best_corr']:.4f}")

    s = volume_projection_scale(vol_ft)
    print(f"\nper-volume projection scale = {s:.4f}")
    if r["best_corr"] > 0.99:
        print(f"\nROTCUBE_OK  use composition '{r['best']}'")
    else:
        print("\nROTCUBE_FAIL  no composition matches -- keep cube augmentation DISABLED")
        sys.exit(1)


if __name__ == "__main__":
    main()

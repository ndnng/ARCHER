#!/usr/bin/env python
"""Classical whitened matched-filter global pose search on real particles.

The classical baseline the learned model is measured against. Existing projection-matching
implementations cannot serve this role because they are built for +-4 deg local refinement; a
full 180 deg search with one costs an estimated 1927 GB peak memory.

    python scripts/classical_global_search.py --star particles.star \
        --particles_dir <dir> --ref_map ref.mrc --out classical.json

Scores every rotation on the same grid the model uses:

    score_ik = Re< W y_i , W ctf_i s_k >  /  || W ctf_i s_k ||

W is 1/sigma_noise(freq), estimated from the particles' own solvent ring. Both the numerator
and the norm are (N,P)x(P,M) matmuls -- the CTF multiplies the PARTICLE side, so the template
bank stays shared -- which is what makes an exhaustive search affordable.

A NULL HERE IS A PIPELINE BUG UNTIL PROVEN OTHERWISE. An early version of this script returned
chance and appeared to show that real data does not support global search. It did not: an
uncentred extractor, an inverted CTF sign and a wrongly-signed shift, any one of which nulls
the comparison on its own. Run `pipeline.py verify` before believing a null.

Anchored against shuffled ground truth on the same particles.
"""
import argparse, json, os.path as osp, sys
import numpy as np, torch
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from archer.slicing import centered_slice_batch
from archer.so3_grid import geodesic_deg, so3_grid_rotmats

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--star", required=True); ap.add_argument("--particles_dir", required=True)
ap.add_argument("--ref_map", required=True); ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--D", type=int, default=64); ap.add_argument("--hp_order", type=int, default=2)
ap.add_argument("--band_lo", type=int, default=2); ap.add_argument("--band_hi", type=int, default=28)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import mrcfile, starfile
from scipy.spatial.transform import Rotation as R
from archer.episodes import Optics, ctf_2d

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = starfile.read(a.star); parts, opt = d["particles"], d["optics"]
rng = np.random.default_rng(0)
sel = parts.iloc[np.sort(rng.choice(len(parts), min(a.n, len(parts)), replace=False))]
npx = float(opt["rlnImagePixelSize"].iloc[0]); nbox = int(opt["rlnImageSize"].iloc[0])

from collections import defaultdict
g = defaultdict(list)
for i, nm in enumerate(sel["rlnImageName"].tolist()):
    n_, f_ = nm.split("@"); g[f_].append((i, int(n_)-1))
real = torch.empty(len(sel), nbox, nbox)
for f_, items in g.items():
    with mrcfile.mmap(osp.join(a.particles_dir, osp.basename(f_)), mode="r", permissive=True) as m:
        for i, k in items: real[i] = torch.from_numpy(np.asarray(m.data[k], dtype=np.float32))

# re-centre with RELION origins at NATIVE sampling, then Fourier-crop
sx = torch.from_numpy(sel["rlnOriginXAngst"].to_numpy(np.float32)/npx)
sy = torch.from_numpy(sel["rlnOriginYAngst"].to_numpy(np.float32)/npx)
f1 = torch.fft.fftfreq(nbox); fy, fx = torch.meshgrid(f1, f1, indexing="ij")
# cryoPARES applies exp(-2i*pi*f*shift) (torch_fourier_shift/phase_shift_grids.py:58); the
# original + sign here measured WORSE than applying no shift at all (3-10 FSC 0.2950 vs 0.7873),
# and negating reached 0.9828.
ph = -2*np.pi*(fx[None]*sx[:,None,None] + fy[None]*sy[:,None,None])
realf = torch.fft.fft2(real)*torch.exp(1j*ph)
F = torch.fft.fftshift(realf, dim=(-2,-1)); s0 = (nbox-a.D)//2
Y = torch.fft.ifftshift(F[..., s0:s0+a.D, s0:s0+a.D], dim=(-2,-1)).to(dev)   # (N,D,D) complex

# reference map -> D^3 volume FT
with mrcfile.open(a.ref_map, permissive=True) as m:
    vol = torch.from_numpy(np.asarray(m.data, dtype=np.float32).copy()); rvox = float(m.voxel_size.x)
Dv = vol.shape[-1]; ftv = torch.fft.fftshift(torch.fft.fftn(vol)); s1 = (Dv-a.D)//2
v = torch.fft.ifftn(torch.fft.ifftshift(ftv[s1:s1+a.D, s1:s1+a.D, s1:s1+a.D])).real
vol_ft = torch.fft.fftn(v/v.std()).to(dev)
eff = rvox*Dv/a.D
print(f"{len(sel)} real particles, D={a.D} @ {eff:.3f} A/px; grid hp_order={a.hp_order}", flush=True)

# --- whitening filter W from the solvent ring, plus an annular band mask ---
yy, xx = torch.meshgrid(torch.arange(a.D), torch.arange(a.D), indexing="ij")
rr = torch.sqrt((yy-a.D/2).float()**2 + (xx-a.D/2).float()**2)
solvent = (rr > 0.75*a.D/2).float().to(dev)
realsp = torch.fft.ifft2(Y).real
amp = torch.fft.fft2(realsp*solvent).abs().mean(0)
W = 1.0/(amp + amp[amp>0].mean()*1e-3 + 1e-8)
fr = torch.fft.fftfreq(a.D, device=dev)*a.D
fyy, fxx = torch.meshgrid(fr, fr, indexing="ij")
rad = torch.sqrt(fxx**2+fyy**2)
W = W*((rad >= a.band_lo) & (rad <= a.band_hi)).float()      # band-limit, kill DC
print(f"whitening from solvent ring; band {a.band_lo}-{a.band_hi} shells "
      f"({a.D*eff/a.band_hi:.1f}-{a.D*eff/a.band_lo:.1f} A)", flush=True)

o = Optics(float(opt["rlnVoltage"].iloc[0]), float(opt["rlnSphericalAberration"].iloc[0]),
           float(opt["rlnAmplitudeContrast"].iloc[0]), eff)
ctf = ctf_2d(a.D, sel["rlnDefocusU"].to_numpy(np.float32), sel["rlnDefocusV"].to_numpy(np.float32),
             sel["rlnDefocusAngle"].to_numpy(np.float32), o, device=str(dev))

grid = so3_grid_rotmats(a.hp_order)
S = []
for i in range(0, grid.shape[0], 1024):
    S.append(centered_slice_batch(vol_ft.cpu(), grid[i:i+1024], a.D).to(dev))
S = torch.cat(S, 0).reshape(grid.shape[0], -1)                       # (M,P) complex
Sq = (S.real**2 + S.imag**2)                                          # (M,P)
print(f"rendered {S.shape[0]} templates", flush=True)

# score_ik = Re<W y_i, W ctf_i s_k> / ||W ctf_i s_k||   -- both terms are matmuls,
# because CTF multiplies the PARTICLE side so templates remain shared
W2 = (W**2).reshape(-1)
grid_d = grid.to(dev)
best = torch.empty(len(sel), dtype=torch.long, device=dev)
for i in range(0, len(sel), 256):
    y = Y[i:i+256].reshape(-1, a.D*a.D)
    c = ctf[i:i+256].reshape(-1, a.D*a.D)
    z = (torch.conj(y) * c * W2)                                      # (b,P)
    num = (z.real @ S.real.T) - (z.imag @ S.imag.T)                   # Re(z @ S^T)
    den = torch.sqrt(((c**2) * W2) @ Sq.T).clamp_min(1e-12)
    best[i:i+256] = (num/den).argmax(1)

# RELION-style code computes R @ f_xyz; this codebase computes R^T @ f_xyz, hence the transpose.
Rt = torch.from_numpy(R.from_euler("ZYZ", sel[["rlnAngleRot","rlnAngleTilt","rlnAnglePsi"]]
                                   .to_numpy(np.float64), degrees=True)
                       .as_matrix().transpose(0,2,1).copy()).float().to(dev)
err = geodesic_deg(grid_d[best], Rt).cpu()
perm = torch.from_numpy(rng.permutation(len(sel)))
ch = geodesic_deg(Rt, Rt[perm.to(dev)]).cpu()

print(f"\n{'':>12} {'median':>9} {'<15deg':>8} {'<30deg':>8} {'<60deg':>8}")
res={}
for nm, e in (("matched filt", err), ("CHANCE", ch)):
    res[nm] = {"median": float(e.median()), "f15": float((e<15).float().mean()),
               "f30": float((e<30).float().mean()), "f60": float((e<60).float().mean())}
    print(f"{nm:>12} {res[nm]['median']:>9.1f} {res[nm]['f15']:>8.4f} "
          f"{res[nm]['f30']:>8.4f} {res[nm]['f60']:>8.4f}")
ok = res["matched filt"]["f15"] > 3*max(res["CHANCE"]["f15"], 1e-4)
print("\nVERDICT: " + ("matched filter recovers poses well above the shuffled control"
      if ok else
      "matched filter is at the shuffled control -- check conventions before believing this;"
      "\n  see the module docstring, a null here is a pipeline bug until proven otherwise"))
json.dump(res, open(a.out, "w"), indent=2)

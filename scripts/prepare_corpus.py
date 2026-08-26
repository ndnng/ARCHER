#!/usr/bin/env python
"""Build the D=64 training corpus from EMDB half-maps listed in a metatable CSV.

    python scripts/prepare_corpus.py --data-list-path data/archer_train.csv --save-dir <cache>

Downloads each EMD-<id> half map, Fourier-crops it to D=64 and writes the cache entry
`archer.episodes.load_volume` reads. Resumable: entries with a .done marker are skipped.
"""
from __future__ import annotations

import argparse
import gzip
import os
import os.path as osp
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import FFT_CACHE  # noqa: E402

BASE_URL = "https://files.wwpdb.org/pub/emdb/structures"
HALF = "half_map_1"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-list-path", required=True,
                    help="CSV with an 'id' column of EMDB ids (data/archer_train.csv)")
    ap.add_argument("--save-dir", default=FFT_CACHE, help="cache destination")
    ap.add_argument("--D", type=int, default=64, help="box size after Fourier cropping")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--keep-maps", action="store_true",
                    help="keep the downloaded .map files (they are large; deleted by default)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N ids (for testing)")
    return ap.parse_args()


def entry_paths(save_dir: str, emd: str, D: int):
    stem = osp.join(save_dir, f"{emd}_fftvol_D{D}_{HALF}")
    return stem + ".pt", stem + ".done"


def download(emd: str, tmp_dir: str) -> str:
    """Fetch one EMDB half map, returning the local .map path."""
    num = emd.split("-")[-1]
    name = f"emd_{num}_{HALF}.map.gz"
    url = f"{BASE_URL}/{emd}/other/{name}"
    os.makedirs(tmp_dir, exist_ok=True)
    gz, out = osp.join(tmp_dir, name), osp.join(tmp_dir, name[:-3])
    if not osp.exists(out):
        urllib.request.urlretrieve(url, gz)
        with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(gz)
    return out


def _crop_axis(ft: torch.Tensor, dim: int, D: int) -> torch.Tensor:
    """Keep the D lowest frequencies along `dim` of an uncentred FFT."""
    ft = torch.fft.fftshift(ft, dim=dim)
    n = ft.shape[dim]
    s0 = (n - D) // 2
    ft = ft.narrow(dim, s0, D)
    return torch.fft.ifftshift(ft, dim=dim)


def fourier_crop(vol: np.ndarray, apix: float, D: int, chunk: int = 32,
                 percentile: float = 95.0):
    """Centre-crop the volume's FFT to D^3, one axis at a time.

    Fourier cropping is separable, so transforming and cropping axis by axis is exact and
    keeps peak memory at O(D*N^2) instead of O(N^3) -- a full N^3 complex FFT OOMs on the
    largest EMDB entries. The first axis is done in slabs so even that intermediate is bounded.
    """
    if len(set(vol.shape)) != 1:                      # pad non-cubic boxes before cropping
        m = max(vol.shape)
        pad = [((m - s) // 2, m - s - (m - s) // 2) for s in vol.shape]
        vol = np.pad(vol, pad, "constant")
    n = vol.shape[0]
    if n < D:
        raise ValueError(f"box {n} is smaller than D={D}")

    v = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))
    scale = float(np.percentile(np.abs(vol), percentile))
    if scale <= 0:
        raise ValueError("volume is empty at the chosen percentile")
    v /= scale

    out = torch.empty((D, n, n), dtype=torch.complex64)
    for s in range(0, n, chunk):                      # axis 0, in slabs
        e = min(s + chunk, n)
        out[:, s:e, :] = _crop_axis(torch.fft.fft(v[:, s:e, :], dim=0), 0, D)
    del v
    out = _crop_axis(torch.fft.fft(out, dim=1), 1, D)
    out = _crop_axis(torch.fft.fft(out, dim=2), 2, D)
    return out.to(torch.complex64), float(apix * n / D), 1.0 / scale, n


def process(emd: str, save_dir: str, D: int, keep: bool):
    pt, done = entry_paths(save_dir, emd, D)
    if osp.exists(done):
        return emd, "skipped", None
    tmp = osp.join(save_dir, "_download", emd)
    try:
        import mrcfile
        path = download(emd, tmp)
        with mrcfile.open(path, permissive=True) as m:
            data = np.asarray(m.data, dtype=np.float32)
            apix = float(m.voxel_size.x) or 1.0
        vol_ft, vox, norm_scale, native = fourier_crop(data, apix, D)
        torch.save({"vol_ft": vol_ft, "vox_size": vox, "D_vol": D,
                    "native_box": native, "native_vox_size": apix,
                    "norm_scale": norm_scale, "norm_percentile": 95.0}, pt)
        open(done, "w").close()          # marker written last: a .pt without one is ignored
        return emd, "ok", f"{vox:.3f} A/px"
    except Exception as e:
        return emd, "failed", f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    a = parse_args()
    import pandas as pd

    ids = pd.read_csv(a.data_list_path)["id"].astype(str).tolist()
    if a.limit:
        ids = ids[:a.limit]
    os.makedirs(a.save_dir, exist_ok=True)
    print(f"{len(ids)} entries from {a.data_list_path} -> {a.save_dir} (D={a.D})", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    failed = []
    with ThreadPoolExecutor(max_workers=a.num_workers) as ex:
        futs = {ex.submit(process, i, a.save_dir, a.D, a.keep_maps): i for i in ids}
        for k, f in enumerate(as_completed(futs), 1):
            emd, status, detail = f.result()
            counts[status] += 1
            if status == "failed":
                failed.append((emd, detail))
            if k % 50 == 0 or k == len(ids):
                print(f"  {k}/{len(ids)}  ok {counts['ok']}  skipped {counts['skipped']}  "
                      f"failed {counts['failed']}", flush=True)

    shutil.rmtree(osp.join(a.save_dir, "_download"), ignore_errors=True)
    print(f"\n{counts['ok']} written, {counts['skipped']} already present, "
          f"{counts['failed']} failed")
    for emd, why in failed[:20]:
        print(f"  {emd}: {why}")
    if failed:
        print("  (re-running skips what already succeeded)")
    return 1 if counts["ok"] == 0 and counts["skipped"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())

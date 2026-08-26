#!/usr/bin/env python
"""Download one small EMDB map and run the convention checks against it.

    python scripts/selftest.py

Needs no dataset and no checkpoint: fetches a ~6 MB map, caches it, and runs
`pipeline.py verify`. The real-particle check is skipped -- see --star to include it.
"""
from __future__ import annotations

import argparse
import gzip
import os
import os.path as osp
import shutil
import subprocess
import sys
import urllib.request

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import ROOT  # noqa: E402

# A small entry: 128^3, ~6 MB to download. Any map works -- checks 2-4 are self-consistency
# tests of the geometry, not of this structure.
DEFAULT_EMD = "EMD-0552"
BASE_URL = "https://files.wwpdb.org/pub/emdb/structures"


def fetch_map(emd: str, cache: str) -> str:
    num = emd.split("-")[-1]
    out = osp.join(cache, f"emd_{num}.map")
    if osp.exists(out):
        print(f"  cached: {out}")
        return out
    url = f"{BASE_URL}/{emd}/map/emd_{num}.map.gz"
    gz, part = out + ".gz", out + ".part"
    print(f"  downloading {emd} ...", flush=True)
    os.makedirs(cache, exist_ok=True)          # immediately before the write, not earlier
    urllib.request.urlretrieve(url, gz)
    with gzip.open(gz, "rb") as fi, open(part, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    os.remove(gz)
    os.replace(part, out)                      # the .map appears only once it is complete
    print(f"  {osp.getsize(out) / 1e6:.1f} MB -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emd", default=DEFAULT_EMD, help="EMDB entry to use as the reference")
    ap.add_argument("--cache", default=osp.join(ROOT, "data", "selftest"))
    ap.add_argument("--ref_map", default=None,
                    help="use this map instead of downloading one. REQUIRED with --star: the "
                         "reference must be of the same molecule as the particles")
    ap.add_argument("--star", default=None,
                    help="also run the real-particle check against this star file")
    ap.add_argument("--particles_dir", default=None)
    ap.add_argument("--keep", action="store_true", help="keep the downloaded map")
    a = ap.parse_args()

    if a.star and not a.ref_map:
        raise SystemExit(
            "FATAL: --star needs --ref_map.\n"
            "  The real-particle check reconstructs your particles at their star poses and\n"
            "  compares against the reference. A downloaded stand-in is a DIFFERENT molecule,\n"
            "  so it would fail for that reason alone and tell you nothing.\n"
            "  Pass a map of the same specimen:\n"
            "    python scripts/selftest.py --star p.star --particles_dir <dir> --ref_map ref.mrc")

    if a.ref_map:
        print(f"ARCHER self-test  (reference: {a.ref_map})")
        ref = a.ref_map
    else:
        print(f"ARCHER self-test  (reference: {a.emd})")
        ref = fetch_map(a.emd, a.cache)

    cmd = [sys.executable, osp.join(ROOT, "pipeline.py"), "verify", "--ref_map", ref]
    if a.star:
        cmd += ["--star", a.star]
        if a.particles_dir:
            cmd += ["--particles_dir", a.particles_dir]
    else:
        cmd += ["--star", ""]          # explicitly skip the real-particle check
    print()
    rc = subprocess.call(cmd)

    if not a.keep and not a.ref_map:
        shutil.rmtree(a.cache, ignore_errors=True)
    if rc == 0 and not a.star:
        print("\nThe real-particle check did NOT run -- it needs your own particles and a map\n"
              "of the same specimen.\n"
              "  python scripts/selftest.py --star <particles.star> --particles_dir <dir> "
              "--ref_map <ref.mrc>\n"
              "That check is the one that crosses the synthetic/real boundary, so run it before\n"
              "trusting numbers from your own data.")
    return rc


if __name__ == "__main__":
    sys.exit(main())

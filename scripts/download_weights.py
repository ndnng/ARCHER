#!/usr/bin/env python
"""Fetch the released checkpoints, which are hosted outside git.

    python scripts/download_weights.py --list
    python scripts/download_weights.py                      # the reported model
    python scripts/download_weights.py --all
    python scripts/download_weights.py --verify             # check what you already have

Checkpoints are 83-114 MB and do not belong in a git history, so `weights/MANIFEST.json`
records the sha256 and size of each and the download is verified against it. A checkpoint
that fails its checksum is deleted rather than left in place -- a silently truncated
download produces a model that loads and gives wrong answers, which is worse than no model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import sys
import urllib.request

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from archer.paths import ROOT  # noqa: E402

MANIFEST = osp.join(ROOT, "weights", "MANIFEST.json")
DEFAULT = "archer_base_2M.pt"
PLACEHOLDER = "TODO"


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest() -> dict:
    if not osp.exists(MANIFEST):
        raise SystemExit(f"FATAL: no manifest at {MANIFEST}")
    return json.load(open(MANIFEST))["files"]


def cmd_list(files):
    print(f"{'checkpoint':<32}{'size':>10}{'step':>12}  input mode")
    for name, m in files.items():
        print(f"  {name:<30}{m['bytes'] / 1e6:>8.1f} MB{m['step']:>12,}  {m['input_mode']}")
    print(f"\nDestination: {osp.join(ROOT, 'weights')}")


def cmd_verify(files):
    ok = True
    for name, m in files.items():
        dst = osp.join(ROOT, "weights", name)
        if not osp.exists(dst):
            print(f"  {name}: missing")
            ok = False
            continue
        size = osp.getsize(dst)
        if size != m["bytes"]:
            print(f"  {name}: WRONG SIZE ({size:,} vs {m['bytes']:,}) -- re-download")
            ok = False
            continue
        got = sha256(dst)
        good = got == m["sha256"]
        print(f"  {name}: {'ok' if good else 'CHECKSUM MISMATCH'}")
        ok &= good
    return 0 if ok else 1


def fetch(name: str, m: dict) -> None:
    dst = osp.join(ROOT, "weights", name)
    if osp.exists(dst) and osp.getsize(dst) == m["bytes"] and sha256(dst) == m["sha256"]:
        print(f"  {name}: already present and verified")
        return

    url = m.get("url", "")
    if not url or url.startswith(PLACEHOLDER):
        raise SystemExit(
            f"FATAL: no download URL recorded for {name}.\n"
            f"  Add a direct-download link to the 'url' field in {MANIFEST},\n"
            f"  or place the file at {dst} by hand and re-run with --verify.")

    os.makedirs(osp.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    print(f"  {name}: downloading {m['bytes'] / 1e6:.1f} MB ...", flush=True)
    urllib.request.urlretrieve(url, tmp)

    got = sha256(tmp)
    if got != m["sha256"]:
        os.remove(tmp)
        raise SystemExit(
            f"FATAL: checksum mismatch for {name}\n"
            f"  expected {m['sha256']}\n  got      {got}\n"
            "  The partial file has been deleted. If the host is Google Drive, make sure the\n"
            "  link is a DIRECT download and not the HTML confirmation page for large files.")
    os.replace(tmp, dst)
    print(f"  {name}: ok -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the checkpoints and exit")
    ap.add_argument("--verify", action="store_true", help="checksum what is already present")
    ap.add_argument("--all", action="store_true", help="fetch every checkpoint, not just the default")
    ap.add_argument("--only", nargs="+", help="fetch these checkpoints by name")
    a = ap.parse_args()

    files = load_manifest()
    if a.list:
        return cmd_list(files)
    if a.verify:
        return cmd_verify(files)

    if a.only:
        unknown = [n for n in a.only if n not in files]
        if unknown:
            raise SystemExit(f"FATAL: unknown checkpoint(s) {unknown}; known: {sorted(files)}")
        want = a.only
    else:
        want = list(files) if a.all else [DEFAULT]

    for name in want:
        fetch(name, files[name])


if __name__ == "__main__":
    sys.exit(main())

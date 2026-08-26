#!/usr/bin/env python
"""Fetch the released checkpoints, which are hosted outside git.

    python scripts/download_weights.py [--list | --all | --only NAME | --verify]

Each download is checked against the sha256 in weights/MANIFEST.json; a file that fails is
deleted rather than kept.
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
# The advertised model: longest-trained two-channel arm. `archer_base_2M.pt` is the
# checkpoint the paper's numbers were measured with and is still fetchable by name.
DEFAULT = "archer_base_ctrl_4M.pt"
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
        tag = "" if published(m) else "   (not published yet)"
        print(f"  {name:<30}{m['bytes'] / 1e6:>8.1f} MB{m['step']:>12,}  {m['input_mode']}{tag}")
    print(f"\nDestination: {osp.join(ROOT, 'weights')}")


def published(m: dict) -> bool:
    """A manifest entry with no real URL is announced but not yet downloadable."""
    url = m.get("url", "")
    return bool(url) and not url.startswith(PLACEHOLDER)


def cmd_verify(files):
    ok = True
    for name, m in files.items():
        dst = osp.join(ROOT, "weights", name)
        if not osp.exists(dst):
            # Not having a checkpoint that was never published is not the user's problem,
            # so it must not turn --verify into a failure.
            print(f"  {name}: {'missing' if published(m) else 'not published yet (no URL)'}")
            ok &= not published(m)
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
        want = a.only          # asked for by name -- a missing URL is worth failing on
    else:
        want = [n for n in files if published(files[n])] if a.all else [DEFAULT]
        skipped = [n for n in files if not published(files[n])] if a.all else []
        for n in skipped:
            print(f"  {n}: skipped, not published yet (no URL in the manifest)")

    for name in want:
        fetch(name, files[name])


if __name__ == "__main__":
    sys.exit(main())

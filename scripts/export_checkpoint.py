#!/usr/bin/env python
"""Strip a training checkpoint down to what inference needs.

A training checkpoint carries the Adam moments, which are two extra copies of every
parameter and typically two thirds of the file. Nothing outside `train.py --resume` reads
them, so the released weights drop them along with the scheduler and the eval history.

    python scripts/export_checkpoint.py runs/my_run/last.pt weights/archer_base.pt

The `args` block is kept, because the loaders reconstruct the architecture from it (box
size, input mode, model preset). Absolute paths inside it are rewritten to repo-relative
ones -- a training run records wherever its inputs happened to live, and those paths mean
nothing on another machine. `--keep_paths` disables that.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp

import torch

KEEP = ("model", "denoiser", "step", "args", "grid_spacing")

# Path-valued args, and what they become in a released checkpoint. Anything ending in a
# recognised basename is rewritten to its repo-relative home; the rest are dropped, since a
# stale absolute path is worse than an absent one -- it fails late and confusingly.
REBASE = {"noise_psd": "data/{basename}"}
DROP_PATHS = ("outdir", "init_from", "diff_ckpt", "ctf_star", "resume")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep_hist", action="store_true",
                    help="also retain the evaluation history (small, useful for plots)")
    ap.add_argument("--keep_paths", action="store_true",
                    help="leave absolute paths in args untouched")
    a = ap.parse_args()

    st = torch.load(a.src, map_location="cpu", weights_only=False)
    keep = KEEP + (("hist",) if a.keep_hist else ())
    out = {k: st[k] for k in keep if k in st}

    missing = [k for k in ("model", "args") if k not in out]
    if missing:
        raise SystemExit(f"FATAL: {a.src} has no {missing} -- is it an ARCHER checkpoint?")

    rewritten = []
    if not a.keep_paths:
        args = dict(out["args"])
        for k, v in list(args.items()):
            if not (isinstance(v, str) and osp.isabs(v)):
                continue
            if k in REBASE:
                args[k] = REBASE[k].format(basename=osp.basename(v))
                rewritten.append(f"{k}: -> {args[k]}")
            elif k in DROP_PATHS:
                args[k] = None
                rewritten.append(f"{k}: dropped")
            else:
                args[k] = None
                rewritten.append(f"{k}: dropped (unrecognised path arg)")
        out["args"] = args

    os.makedirs(osp.dirname(osp.abspath(a.dst)), exist_ok=True)
    torch.save(out, a.dst)

    before, after = osp.getsize(a.src) / 1e6, osp.getsize(a.dst) / 1e6
    dropped = ", ".join(k for k in st if k not in out) or "nothing"
    print(f"{a.src} -> {a.dst}")
    print(f"  {before:.1f} MB -> {after:.1f} MB  ({before / max(after, 1e-9):.1f}x smaller)")
    print(f"  kept:    {', '.join(out)}")
    print(f"  dropped: {dropped}")
    for r in rewritten:
        print(f"  path     {r}")
    print(f"  step {out.get('step', '?')}, size={out['args'].get('size')}, "
          f"input_mode={out['args'].get('input_mode', 'raw_flip')}")


if __name__ == "__main__":
    main()

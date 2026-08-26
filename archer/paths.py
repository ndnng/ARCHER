"""Where things live, in one place.

Every data location is an environment variable with a repo-relative default:
ARCHER_CESPED_ROOT, ARCHER_FFT_CACHE. See docs/DATASETS.md.
"""
from __future__ import annotations

import os
import os.path as osp

#: Repository root -- the directory containing `archer/`, `scripts/` and `weights/`.
ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))

#: CESPED benchmark targets, one directory per EMPIAR id (10166, 10280, 10409, ...).
CESPED_ROOT = os.environ.get("ARCHER_CESPED_ROOT", osp.join(ROOT, "data", "cesped"))

#: Cached D=64 FFT volumes for cross-protein training.
FFT_CACHE = os.environ.get("ARCHER_FFT_CACHE", osp.join(ROOT, "data", "fft_cache_normalized"))

#: The advertised two-channel model: the longest-trained run, and what
#: `scripts/download_weights.py` fetches by default.
DEFAULT_CKPT = osp.join(ROOT, "weights", "archer_base_ctrl_4M.pt")

#: The checkpoint the paper's numbers were measured with. Use it to reproduce them.
PAPER_CKPT = osp.join(ROOT, "weights", "archer_base_2M.pt")

#: Measured noise models, shipped with the code (small).
NOISE_MODEL_D64 = osp.join(ROOT, "data", "noise_model_D64.pt")
NOISE_MODEL_D128 = osp.join(ROOT, "data", "noise_model_D128.pt")


def require(path: str, what: str) -> str:
    """Fail early and legibly when a dataset has not been downloaded."""
    if not osp.exists(path):
        raise SystemExit(
            f"FATAL: {what} not found at {path}\n"
            f"  The datasets are not shipped with the code. See docs/DATASETS.md, "
            f"or run scripts/download_data.py --help"
        )
    return path


def resolve(path: str) -> str:
    """Make a checkpoint-recorded data path absolute.

    `scripts/export_checkpoint.py` rewrites absolute training paths to repo-relative ones
    (`data/noise_model_D64.pt`), which Python then resolves against the *current working
    directory* -- so a released checkpoint loaded from anywhere but the repo root fails with
    a bare FileNotFoundError. Anchoring to ROOT is what the rewrite meant all along.
    """
    return path if osp.isabs(path) else osp.join(ROOT, path)

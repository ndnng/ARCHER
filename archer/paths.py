"""Where things live, in one place.

None of the datasets ship with the code, so every data location is an environment
variable with a repo-relative default. Set the variables once and no script needs a flag:

    export ARCHER_CESPED_ROOT=/path/to/cesped        # CESPED benchmark targets
    export ARCHER_FFT_CACHE=/path/to/fft_cache       # cached D=64 FFT volumes (training)

See `docs/DATASETS.md` for what each one should contain and how to build it.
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

#: The released two-channel model reported in the paper.
DEFAULT_CKPT = osp.join(ROOT, "weights", "archer_base_2M.pt")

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

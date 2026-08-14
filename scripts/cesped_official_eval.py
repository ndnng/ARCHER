#!/usr/bin/env python
"""Score predicted poses with the CESPED benchmark's own evaluator.

Wraps `cesped.evaluateEntry.Evaluator` so results are directly comparable with anything
else published on the benchmark. Emits meanAngularError, wMeanAngularError, shiftsRMSE,
half2half correlation/resolution, mapVsGT correlation/resolution (masked and unmasked),
and cor_diff / res_diff against a reconstruction from the deposited poses.

    python scripts/cesped_official_eval.py --target 10409 --poses poses.star --out eval.json

Two flags decide whether the comparison is meaningful:

  --mask_cache      The evaluator re-downloads the mask on every run. Caching it keeps
                    unattended jobs off the network and guarantees every method is scored
                    against a byte-identical mask; a different mask changes masked
                    correlation and makes the methods incomparable.

  --prediction_type Must be the same for every method compared. SO3 supplies ground-truth
                    shifts, which is correct here because this estimator does not solve for
                    translations. Scoring one method as SO3xR2 and another as SO3 compares a
                    harder task against an easier one.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import shutil
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="CESPED target name, e.g. 10409")
    ap.add_argument("--half0", required=True, help="starfile of predicted poses, rlnRandomSubset 1")
    ap.add_argument("--half1", required=True, help="starfile of predicted poses, rlnRandomSubset 2")
    ap.add_argument("--benchmark_dir", required=True)
    ap.add_argument("--relion_bin", default="/software/relion-4.0.1-el8-x86_64/bin")
    ap.add_argument("--mask_cache", default=None,
                    help="pre-downloaded mask; patched in so compute nodes need no network")
    ap.add_argument("--prediction_type", default="SO3", choices=["S2", "SO3", "SO3xR2"])
    ap.add_argument("--use_pred_confidence", action="store_true",
                    help="weight particles by predicted confidence at reconstruction time. OFF by "
                         "default: a method that emits no confidence would otherwise be compared "
                         "against one that does, on a different reconstruction.")
    ap.add_argument("--n_cpus", type=int, default=12)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True, help="method name, recorded in the output json")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)

    if a.mask_cache and osp.isfile(a.mask_cache):
        # VALIDATE BY PARSING, not by size. cesped's own download_mask writes chunks to a
        # NamedTemporaryFile and shutil.copyfile's it WITHOUT FLUSHING, so the last partial
        # buffer is lost: the 10409 mask arrived as exactly 40 x 204800 = 8,192,000 bytes
        # against a true 10,062,848, with a perfectly valid header advertising 136^3. A size
        # check passes, `mrcfile.open(..., permissive=True)` passes, and the failure only
        # surfaces deep inside RELION-adjacent code after ~13 minutes of reconstruction.
        # Opening strictly and touching .data is the check that actually bites.
        import mrcfile
        import numpy as np
        with mrcfile.open(a.mask_cache) as _f:
            _d = np.asarray(_f.data)
        print(f"[mask] cache validated: shape {_d.shape}, "
              f"frac>0.5 {float((_d > 0.5).mean()):.4f}", flush=True)

        import cesped.evaluateEntry as EE

        def _cached(targetName, mask_fname):
            shutil.copyfile(a.mask_cache, mask_fname)
            print(f"[mask] copied cache {a.mask_cache} -> {mask_fname}", flush=True)

        EE.download_mask = _cached
    else:
        raise SystemExit(
            f"FATAL: no validated mask at {a.mask_cache}. Refusing to fall back to cesped's "
            "downloader, which truncates (missing flush before copyfile) and would silently "
            "score every method against a different, broken mask.")

    # PATCH cesped's own json.dump. `runEvaluate` computes every metric, then writes them with a
    # bare `json.dump(metrics, f)` BEFORE printing its report -- and the values are numpy float32,
    # so it raises "Object of type float32 is not JSON serializable" and the entire evaluation is
    # lost after RELION has already reconstructed four maps. Adding a default= coercion is the
    # whole fix; without it the run costs ~10 minutes and returns nothing.
    import cesped.evaluateEntry as EE
    _orig_dump = EE.json.dump

    def _dump_np(obj, fp, **kw):
        kw.setdefault("default", float)
        return _orig_dump(obj, fp, **kw)

    EE.json.dump = _dump_np

    from cesped.evaluateEntry import evaluate

    print(f"[eval] target={a.target} tag={a.tag} type={a.prediction_type}", flush=True)
    m = evaluate(targetName=a.target,
                 half0PredsFname=a.half0, half1PredsFname=a.half1,
                 predictionType=a.prediction_type,
                 usePredConfidence=a.use_pred_confidence,
                 benchmarkDir=a.benchmark_dir,
                 relionBinDir=a.relion_bin,
                 mpirun="mpirun",
                 relionSingularity=None,
                 n_cpus=a.n_cpus,
                 outdir=a.outdir)

    m = dict(m)
    m["_tag"] = a.tag
    m["_target"] = a.target
    m["_prediction_type"] = a.prediction_type
    m["_use_pred_confidence"] = a.use_pred_confidence
    out = osp.join(a.outdir, f"cesped_metrics_{a.tag}_{a.target}.json")
    json.dump(m, open(out, "w"), indent=1, default=float)
    print(f"\n[eval] written {out}", flush=True)
    for k in ("meanAngularError", "wMeanAngularError", "half2half_resolution",
              "mapVsGT_resolution", "mapVsGT_correlaton_masked",
              "mapVsGT_correlaton_diff_masked"):
        if k in m:
            print(f"  {k:34s} {m[k]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

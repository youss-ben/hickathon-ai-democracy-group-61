"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Environment-sensitivity baseline for the reconstructed v4 LightGBM stage.

Refits the v4 LightGBM stage on the cached v4 inputs (same tabular features, Ridge OOF columns,
targets, weights and folds) with only `n_jobs` changed, predicts the test set, and compares the
result with the main v4 reconstruction. `--n-jobs -1` repeats the original setting (determinism
check); `--n-jobs 4` measures how much thread count alone moves the predictions on this machine.
Outputs go to models/reconstructed/lowmem/sensitivity/<tag>/ only.

    python -m src.experiments.lowmem_sensitivity --n-jobs -1
    python -m src.experiments.lowmem_sensitivity --n-jobs 4
"""
import argparse
import json
import shutil
import types
from pathlib import Path

from src.config import ROOT_DIR
from src.experiments import reconstruct_lgbm_lowmem as R

INPUTS = ["X_tab.parquet", "y_mat.npy", "sample_weight.npy", "oof_ridge.npy", "folds.npz", "base_cols.json", "source"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, required=True)
    args = ap.parse_args()
    tag = f"v4_njobs{args.n_jobs}"
    root = R.LOWMEM / "sensitivity" / tag
    name = R.VERSIONS["v4"][0]
    work, model = root / "work" / "v4", root / name
    work.mkdir(parents=True, exist_ok=True); model.mkdir(parents=True, exist_ok=True)
    main_work, main_model = R.LOWMEM / "work" / "v4", R.LOWMEM / name
    for f in INPUTS:
        if not (work / f).exists():
            (work / f).symlink_to(main_work / f)
    for f in ("unsupervised_va.joblib", "tfidf_ridge.joblib"):
        if not (model / f).exists():
            shutil.copy2(main_model / f, model / f)

    original = R.historical_module

    def patched(version, w):
        H = original(version, w)
        real = H.lgb

        def regressor(**kw):
            return real.LGBMRegressor(**{**kw, "n_jobs": args.n_jobs})
        H.lgb = types.SimpleNamespace(LGBMRegressor=regressor, early_stopping=real.early_stopping)
        return H

    R.historical_module = patched
    if not (model / "metadata.json").exists():
        R.stage_lgbm("v4", root)
    out = ROOT_DIR / "submissions" / "reconstructed" / "sensitivity" / f"{name}_{tag}.csv"
    if not out.exists():
        R.historical_module = original      # prediction does not depend on n_jobs settings
        R.stage_predict("v4", root, R.TEST, out)
    res = {"vs_main_reconstruction": R.compare(out, ROOT_DIR / "submissions" / "reconstructed" / f"{name}_lowmem.csv"),
           "vs_historical": R.compare(out, ROOT_DIR / "submissions" / "reference" / f"{name}.csv")}
    (root / "comparison.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Live Code Assessment Entrypoint (10,000 rows) — Group 61.

Runs our Task 1 Unsupervised -> Supervised pipeline (TF-IDF Word+Char -> Ridge
-> LightGBM -> Lin's CCC calibration) live on 10,000 rows (sample_x_test.csv)
and verifies all output format invariants (columns, row count, ID order, finite values).

Usage:
    # Fast inference using saved models (~5-7 seconds):
    python run_live_assessment.py

    # Full end-to-end train + predict on 10,000 rows (~25-35 seconds):
    python run_live_assessment.py --retrain
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DATA_DIR, ID_COL, MODELS_DIR, SUBMISSIONS_DIR, TARGET_COLS
from src.modeling.predict import run_inference
from src.modeling.train import train_pipeline


def resolve_models_dir(preferred: Path | None = None) -> Path:
    """Locate the best available trained model directory."""
    if preferred is not None and (preferred / "metadata.json").exists():
        return preferred
    for candidate in [MODELS_DIR / "lgbm_v4", MODELS_DIR / "lgbm_v3", MODELS_DIR]:
        if (candidate / "metadata.json").exists():
            return candidate
    return MODELS_DIR / "live_10k"


def verify_predictions(pred_df: pd.DataFrame, input_df: pd.DataFrame) -> None:
    """Strictly verify schema, row count, ID alignment, and numerical validity."""
    expected_cols = [ID_COL] + TARGET_COLS
    assert list(pred_df.columns) == expected_cols, (
        f"Column mismatch: got {list(pred_df.columns)}, expected {expected_cols}"
    )
    assert len(pred_df) == len(input_df), (
        f"Row count mismatch: got {len(pred_df)}, expected {len(input_df)}"
    )
    assert (pred_df[ID_COL].values == input_df[ID_COL].values).all(), (
        "ID alignment mismatch between input and predictions!"
    )
    for col in TARGET_COLS:
        assert not pred_df[col].isna().any(), f"Found NaNs in {col}!"
        assert np.isfinite(pred_df[col].values).all(), f"Found inf values in {col}!"


def print_model_scores(models_dir: Path) -> None:
    """Display saved CV Lin's CCC, RMSE, and MAE scores from metadata.json."""
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    metrics = meta.get("metrics", {})
    print("\n[live] Model Cross-Validation Scores (GroupKFold OOF):")
    print(f"  Mode: {meta.get('mode')} | Backend: {meta.get('backend')} | Folds: {meta.get('n_splits')}")
    for tcol in TARGET_COLS:
        m = metrics.get(tcol, {})
        print(
            f"  - {tcol:30s} | raw CCC={m.get('raw_ccc', 0):.4f} "
            f"-> calibrated CCC={m.get('calibrated_ccc', 0):.4f} "
            f"| RMSE={m.get('rmse', 0):.5f} | MAE={m.get('mae', 0):.5f}"
        )
    print(f"  ==> Mean OOF Lin's CCC: {meta.get('mean_oof_ccc', 0):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hi!ckathon #7 Live Code Assessment (10k rows).")
    parser.add_argument(
        "--input",
        default=str(DATA_DIR / "sample_x_test.csv"),
        help="Input 10k test file (default: data/sample_x_test.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(SUBMISSIONS_DIR / "preds_10k_live.csv"),
        help="Output predictions CSV path.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Train a fresh 3-fold model live on 10,000 rows before predicting.",
    )
    parser.add_argument(
        "--train-data",
        default=str(DATA_DIR / "x_train_final.parquet"),
        help="Training dataset used when --retrain is set (falls back to CSV or input).",
    )
    args = parser.parse_args()

    t0 = time.time()
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    models_dir = resolve_models_dir()
    need_train = args.retrain or not (models_dir / "metadata.json").exists()

    if need_train:
        train_path = Path(args.train_data)
        if not train_path.exists():
            alt_csv = DATA_DIR / "x_train_final.csv"
            train_path = alt_csv if alt_csv.exists() else input_path
        models_dir = MODELS_DIR / "live_10k"
        print(f"[live] Training fresh 3-fold pipeline on 10,000 rows from {train_path.name} ...")
        train_pipeline(
            train_path=train_path,
            models_dir=models_dir,
            n_splits=3,
            max_rows=10_000,
            use_tfidf=True,
        )
    else:
        print(f"[live] Using trained model artifacts in {models_dir}")

    pred_df = run_inference(input_path=input_path, output_path=output_path, models_dir=models_dir)
    input_df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path, usecols=[ID_COL])
    verify_predictions(pred_df, input_df)

    print_model_scores(models_dir)
    print("\n[live] VERIFICATION PASSED!")
    print(pred_df[TARGET_COLS].describe().round(4))
    print(f"[live] Total elapsed time: {time.time() - t0:.2f}s -> {output_path}")


if __name__ == "__main__":
    main()

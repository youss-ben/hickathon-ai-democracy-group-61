"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Modular inference entrypoint for Task 1 Valence & Arousal prediction.
Applies shared feature engineering, TF-IDF + Ridge meta-features, K-Fold GBDT
fold-averaged inference, Lin's CCC calibration, and coverage-weighted blending.
"""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

from src.config import ID_COL, MODELS_DIR, TARGET_COLS, TEXT_COL
from src.modeling.features import build_tabular_features
from src.modeling.train import apply_ccc_calibrator, transform_unsupervised_va


def predict_dataframe(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    targets: list[str] | None = None,
) -> pd.DataFrame:
    """Apply feature engineering, TF-IDF Ridge, K-Fold GBDT, and CCC calibration to a DataFrame.

    Args:
        df: Input DataFrame containing parliamentary speech features and `clean_text`.
        models_dir: Directory containing `metadata.json` and saved `.joblib` model artifacts.
        targets: Optional subset of target column names to predict (defaults to both V and A).

    Returns:
        DataFrame with `id` and requested target prediction columns bounded in [0, 1].
    """
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No trained model metadata found at {meta_path}. Run src/modeling/train.py first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    target_list = targets if targets is not None else list(TARGET_COLS)

    X_tab, _ = build_tabular_features(df, feature_cols=meta["base_cols"])

    if meta.get("use_tfidf", False):
        bundle = joblib.load(models_dir / "tfidf_ridge.joblib")
        clean_texts = df[TEXT_COL].fillna("").astype(str)
        X_tfidf = hstack([
            bundle["word_vec"].transform(clean_texts),
            bundle["char_vec"].transform(clean_texts),
        ]).tocsr()
        ridge_preds = bundle["ridge"].predict(X_tfidf).astype(np.float32)
        X_tab = pd.concat(
            [X_tab, pd.DataFrame({"oof_ridge_valence": ridge_preds[:, 0], "oof_ridge_arousal": ridge_preds[:, 1]}, index=X_tab.index)],
            axis=1,
        )

    # Align exact column order expected by GBDT
    missing_cols = {col: 0.0 for col in meta["feature_cols"] if col not in X_tab.columns}
    if missing_cols:
        X_tab = pd.concat([X_tab, pd.DataFrame(missing_cols, index=X_tab.index)], axis=1)
    X_tab = X_tab[meta["feature_cols"]]

    # In unsupervised->supervised mode, blend calibrated text-model predictions with the
    # multi-family unsupervised VA score weighted by NRC word coverage.
    lex_est = None
    cov_w = None
    va_path = models_dir / "unsupervised_va.joblib"
    if meta.get("mode") == "unsupervised_to_supervised" and va_path.exists():
        va_bundle = joblib.load(va_path)
        lex_est = transform_unsupervised_va(df, va_bundle)
        cov_w = (0.5 * df["nrc_word_coverage"].fillna(0.0).clip(0.0, 1.0).values).astype(np.float32)

    out = pd.DataFrame({ID_COL: df[ID_COL]})
    calibrators = meta.get("calibrators", {})

    for tcol in target_list:
        j = TARGET_COLS.index(tcol)
        fold_models = joblib.load(models_dir / f"lgbm_{tcol}.joblib")
        preds = np.mean([m.predict(X_tab) for m in fold_models], axis=0).astype(np.float32)
        if tcol in calibrators:
            preds = apply_ccc_calibrator(preds, calibrators[tcol])
        if lex_est is not None and cov_w is not None:
            preds = ((1.0 - cov_w) * preds + cov_w * lex_est[:, j]).astype(np.float32)
        out[tcol] = np.clip(preds, 0.0, 1.0).astype(np.float32)

    return out


def run_inference(
    input_path: Path,
    output_path: Path,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Load input speeches, apply feature engineering + trained models + CCC calibration, save predictions."""
    t0 = time.time()
    print(f"[predict] Loading {input_path} ...")
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path, low_memory=False)
    out = predict_dataframe(df, models_dir=models_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"[predict] Wrote {len(out):,} predictions to {output_path} in {time.time() - t0:.2f}s")
    return out


def main() -> None:
    """Parse CLI arguments and run batch inference on an input Parquet or CSV file."""
    parser = argparse.ArgumentParser(description="Run inference for Hi!ckathon #7.")
    parser.add_argument("--input", required=True, help="Input CSV or Parquet file.")
    parser.add_argument("--output", required=True, help="Output predictions CSV path.")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory containing saved models.")
    args = parser.parse_args()
    run_inference(Path(args.input), Path(args.output), Path(args.models_dir))


if __name__ == "__main__":
    main()

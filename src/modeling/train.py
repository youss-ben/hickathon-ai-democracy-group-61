"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Task 1 Baseline Pipeline (No pre-trained models, No AutoML):
  Stage 1: Word + Char TF-IDF -> Out-of-Fold Ridge predictions (Valence & Arousal)
  Stage 2: 5-Fold LightGBM on tabular + engineered features + TF-IDF Ridge OOF meta-features

Saves all artifacts to models/ for reproducible inference via predict.py.
"""
import argparse
import json
import time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold

from src.config import MODELS_DIR, SOURCE_COL, TARGET_COLS, TEXT_COL
from src.modeling.features import build_tabular_features


def load_dataframe(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, nrows=max_rows)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
    return df


def fit_tfidf_ridge_oof(
    texts: pd.Series,
    y_mat: np.ndarray,
    folds: list,
    max_word_features: int = 50_000,
    max_char_features: int = 30_000,
    alpha: float = 3.0,
):
    """Fit word + char TF-IDF and compute leak-free OOF Ridge predictions for both targets."""
    clean_texts = texts.fillna("").astype(str)
    word_vec = TfidfVectorizer(
        max_features=max_word_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        max_features=max_char_features,
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=5,
        dtype=np.float32,
    )

    print("[stage 1] Fitting Word + Char TF-IDF ...")
    X_tfidf = hstack([word_vec.fit_transform(clean_texts), char_vec.fit_transform(clean_texts)]).tocsr()

    oof_ridge = np.zeros_like(y_mat, dtype=np.float32)
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ridge = Ridge(alpha=alpha, solver="lsqr", random_state=42 + fold_idx)
        ridge.fit(X_tfidf[tr_idx], y_mat[tr_idx])
        oof_ridge[va_idx] = ridge.predict(X_tfidf[va_idx]).astype(np.float32)

    # Fit full Ridge model for test-time inference
    full_ridge = Ridge(alpha=alpha, solver="lsqr", random_state=42)
    full_ridge.fit(X_tfidf, y_mat)

    for j, tcol in enumerate(TARGET_COLS):
        rmse = root_mean_squared_error(y_mat[:, j], oof_ridge[:, j])
        r2 = r2_score(y_mat[:, j], oof_ridge[:, j])
        print(f"  [Ridge OOF] {tcol}: RMSE={rmse:.5f} | R2={r2:.4f}")

    return oof_ridge, {"word_vec": word_vec, "char_vec": char_vec, "ridge": full_ridge}


def train_pipeline(
    train_path: Path,
    models_dir: Path,
    n_splits: int = 5,
    max_rows: int | None = None,
    use_tfidf: bool = True,
) -> dict:
    t0 = time.time()
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] Loading {train_path} ...")
    df = load_dataframe(train_path, max_rows=max_rows)
    for tcol in TARGET_COLS:
        if tcol not in df.columns:
            raise ValueError(f"Target column '{tcol}' not found in {train_path}!")

    y_mat = df[TARGET_COLS].values.astype(np.float32)
    X_tab, base_cols = build_tabular_features(df)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(kf.split(X_tab))

    # Stage 1: TF-IDF + Ridge OOF meta-features
    tfidf_bundle = None
    if use_tfidf and TEXT_COL in df.columns:
        oof_ridge, tfidf_bundle = fit_tfidf_ridge_oof(df[TEXT_COL], y_mat, folds)
        X_tab["oof_ridge_valence"] = oof_ridge[:, 0]
        X_tab["oof_ridge_arousal"] = oof_ridge[:, 1]
        joblib.dump(tfidf_bundle, models_dir / "tfidf_ridge.joblib", compress=3)

    # Stage 2: LightGBM per target
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 2000,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    metrics = {}
    oof_preds = np.zeros_like(y_mat, dtype=np.float32)

    for j, tcol in enumerate(TARGET_COLS):
        print(f"\n[stage 2] Training {n_splits}-fold LightGBM for {tcol} ...")
        fold_models = []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            model = lgb.LGBMRegressor(**{**lgb_params, "random_state": 42 + fold_idx})
            model.fit(
                X_tab.iloc[tr_idx],
                y_mat[tr_idx, j],
                eval_set=[(X_tab.iloc[va_idx], y_mat[va_idx, j])],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            oof_preds[va_idx, j] = model.predict(X_tab.iloc[va_idx]).astype(np.float32)
            fold_models.append(model)
            f_rmse = root_mean_squared_error(y_mat[va_idx, j], oof_preds[va_idx, j])
            print(f"  Fold {fold_idx + 1}/{n_splits} | best_iter={model.best_iteration_} | RMSE={f_rmse:.5f}")

        rmse = float(root_mean_squared_error(y_mat[:, j], oof_preds[:, j]))
        mae = float(mean_absolute_error(y_mat[:, j], oof_preds[:, j]))
        r2 = float(r2_score(y_mat[:, j], oof_preds[:, j]))
        metrics[tcol] = {"rmse": rmse, "mae": mae, "r2": r2}
        print(f"==> [LGBM OOF] {tcol}: RMSE={rmse:.5f} | MAE={mae:.5f} | R2={r2:.4f}")

        joblib.dump(fold_models, models_dir / f"lgbm_{tcol}.joblib", compress=3)

    # Save metadata for predict.py
    meta = {
        "base_cols": base_cols,
        "feature_cols": list(X_tab.columns),
        "use_tfidf": use_tfidf and tfidf_bundle is not None,
        "n_splits": n_splits,
        "metrics": metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[train] Done in {meta['elapsed_sec']}s. Artifacts saved to {models_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Task 1 baseline model.")
    parser.add_argument("--train", required=True, help="Path to x_train_final.parquet or .csv")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory to save model artifacts")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick debugging")
    parser.add_argument("--no-tfidf", action="store_true", help="Skip TF-IDF Ridge stage")
    args = parser.parse_args()

    train_pipeline(
        train_path=Path(args.train),
        models_dir=Path(args.models_dir),
        n_splits=args.folds,
        max_rows=args.max_rows,
        use_tfidf=not args.no_tfidf,
    )


if __name__ == "__main__":
    main()

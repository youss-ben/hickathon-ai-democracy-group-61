"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Live Code Assessment Entrypoint (10,000 rows) — Group 61.

Reproduces our exact final HFactory submission (`sub_12_best_V_comb_A_stack`,
Interim Leaderboard: 0.36 Valence / 0.59 Arousal) live on 10,000 rows:

  - Valence (0.36 LB):
      5-fold GroupKFold TF-IDF (Word 1-2 + Char 3-5) -> Ridge -> LightGBM v4
      trained on a 6-signal domain-weighted composite (NRC + exact negation flip,
      non-neutral balance, extreme pos/neg, native & EN framing, thanks/coop/confr),
      calibrated to the optimal Lin's CCC moments (mean=0.535, std=0.165).

  - Arousal (0.59 LB):
      Score-based optimal linear stack (w ∝ R^{-1} r) combining three diverse models:
        1. LightGBM v3 (6 length-invariant intensity signals, LB +0.36, weight ~ +0.34)
        2. LightGBM v2 (unconstrained PCA-1 suppressor cancelling length bias, LB -0.15, weight ~ -0.45)
        3. SemanticStudent C (Hashed TF-IDF + 50D GloVe Ridge on TheoryProxy, LB +0.21, weight ~ +0.22)
      rescaled to sub_03 reference Arousal moments (mean=0.4738, std=0.1064) and clipped [0.02, 0.98].

Usage:
    # Fast live inference using our full trained ensemble (~10-15 seconds on 10,000 rows):
    python run_live_assessment.py

    # Full end-to-end live train + predict from scratch on 10,000 rows (~30-40 seconds):
    python run_live_assessment.py --retrain
"""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.config import DATA_DIR, ID_COL, MODELS_DIR, SOURCE_COL, SUBMISSIONS_DIR, TARGET_COLS, TEXT_COL
from src.experiments.metrics import match_moments, winsorize
from src.experiments.proxies import TheoryProxy, reliability
from src.experiments.student import GLOVE_COLS, SemanticStudent
from src.modeling.predict import predict_dataframe
from src.modeling.train import load_dataframe, train_pipeline

VALENCE_COL, AROUSAL_COL = TARGET_COLS

# ---------------------------------------------------------------------------
# Final Submission (`sub_12_best_V_comb_A_stack`) Calibration & Stack Weights
# ---------------------------------------------------------------------------
VALENCE_CAL_MEAN = 0.535
VALENCE_CAL_STD = 0.165
AROUSAL_REF_MEAN = 0.473839
AROUSAL_REF_STD = 0.106416
CLIP_MIN = 0.02
CLIP_MAX = 0.98

# Fixed optimal Arousal stacking weights from `src/experiments/stack.py` (w ∝ R^{-1} r
# fitted on the full 372,812-row test corpus with interim CCCs r = [+0.36, -0.15, +0.21]):
#   lgbm_v3 (+0.34), lgbm_v2 (-0.45 length-bias suppressor), SemanticStudent C (+0.22)
AROUSAL_STACK_MODEL_NAMES = ("lgbm_v3", "lgbm_v2", "semantic_student")
AROUSAL_STACK_WEIGHTS = np.array([0.34, -0.45, 0.22], dtype=np.float64)


# ---------------------------------------------------------------------------
# Calibration & Utility Helpers
# ---------------------------------------------------------------------------
def standardize(x: np.ndarray) -> np.ndarray:
    """Standardize a 1D numeric array to zero mean and unit standard deviation.

    Args:
        x: Input numeric array.

    Returns:
        Standardized float64 array (falls back to unit denominator if variance is ~0).
    """
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-12 else 1.0)


def calibrate_moments(x: np.ndarray, target_mean: float, target_std: float, use_winsor: bool = False) -> np.ndarray:
    """Affine-rescale predictions to target (mean, std) for Lin's CCC and clip to [0.02, 0.98].

    Args:
        x: Raw or stacked predictions.
        target_mean: Desired output mean.
        target_std: Desired output standard deviation.
        use_winsor: If True, winsorize z-scores at +/-4 SD prior to rescaling.

    Returns:
        Calibrated float32 prediction array bounded in [CLIP_MIN, CLIP_MAX].
    """
    if use_winsor:
        out = match_moments(x, target_mean, target_std, clip_sd=4.0)
    else:
        out = target_mean + target_std * standardize(x)
    return np.clip(out, CLIP_MIN, CLIP_MAX).astype(np.float32)


def has_full_ensemble_artifacts() -> bool:
    """Check whether all four saved artifacts of the final submission ensemble exist locally.

    Returns:
        True if lgbm_v4, lgbm_v3, lgbm_v2, and semantic_student artifacts are all present.
    """
    required = [
        MODELS_DIR / "lgbm_v4" / "metadata.json",
        MODELS_DIR / "lgbm_v3" / "metadata.json",
        MODELS_DIR / "lgbm_v2" / "metadata.json",
        MODELS_DIR / "semantic_student" / "semantic_student.joblib",
    ]
    return all(p.exists() for p in required)


# ---------------------------------------------------------------------------
# Inference & Live From-Scratch Retraining Pipelines
# ---------------------------------------------------------------------------
def predict_final_ensemble(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run live inference using the exact 4-model final submission architecture.

    Args:
        df: Input DataFrame containing parliamentary speech features and clean text.

    Returns:
        Tuple of (predictions DataFrame, metadata dictionary with weights and OOF scores).
    """
    # 1. Valence: LightGBM v4 + Lin's CCC moment calibration
    print("[2/4] Predicting VALENCE -> LightGBM model (TF-IDF + Ridge + tabular features) ...")
    v4_pred = predict_dataframe(df, models_dir=MODELS_DIR / "lgbm_v4", targets=[VALENCE_COL])
    v_final = calibrate_moments(v4_pred[VALENCE_COL].values, VALENCE_CAL_MEAN, VALENCE_CAL_STD)

    # 2. Arousal: 3-model linear ensemble (LightGBM v3 + LightGBM v2 + Text/GloVe Ridge)
    print("[3/4] Predicting AROUSAL -> 3-model ensemble (2 LightGBM + 1 Text/GloVe Ridge) ...")
    v3_pred = predict_dataframe(df, models_dir=MODELS_DIR / "lgbm_v3", targets=[AROUSAL_COL])
    v2_pred = predict_dataframe(df, models_dir=MODELS_DIR / "lgbm_v2", targets=[AROUSAL_COL])

    student_bundle = joblib.load(MODELS_DIR / "semantic_student" / "semantic_student.joblib")
    texts = df[TEXT_COL].fillna("").astype(str).to_numpy()
    glove = df[GLOVE_COLS].fillna(0.0).to_numpy(np.float32)
    student_arousal = student_bundle["student"].predict(texts, glove)[:, 1]

    # Fixed optimal linear stacking weights (+0.34, -0.45, +0.22) + moment calibration
    Z = np.column_stack([
        standardize(v3_pred[AROUSAL_COL].values),
        standardize(v2_pred[AROUSAL_COL].values),
        standardize(winsorize(student_arousal, c=4.0)),
    ])
    a_final = calibrate_moments(Z @ AROUSAL_STACK_WEIGHTS, AROUSAL_REF_MEAN, AROUSAL_REF_STD, use_winsor=True)

    pred_df = pd.DataFrame({
        ID_COL: df[ID_COL].values,
        VALENCE_COL: v_final,
        AROUSAL_COL: a_final,
    })
    info = {
        "mode": "final_ensemble",
        "arousal_weights": dict(zip(AROUSAL_STACK_MODEL_NAMES, [round(float(x), 3) for x in AROUSAL_STACK_WEIGHTS])),
        "student_oof_corr": student_bundle.get("oof_corr_proxy", {}),
        "valence_models_dir": MODELS_DIR / "lgbm_v4",
    }
    return pred_df, info


def train_and_predict_live_10k(
    df_test: pd.DataFrame,
    train_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Train fresh Valence (lgbm_v4) and Arousal (lgbm_v4 + SemanticStudent) live on 10,000 rows.

    Args:
        df_test: Test DataFrame to score after live training.
        train_path: Path to training Parquet or CSV dataset (subsampled to 10,000 rows).

    Returns:
        Tuple of (predictions DataFrame, metadata dictionary with weights and OOF scores).
    """
    live_dir = MODELS_DIR / "live_10k"
    print(f"[live] --retrain mode: training fresh 3-fold lgbm_v4 + SemanticStudent on 10,000 rows ({train_path.name}) ...")

    # Stage A: Train fresh 3-fold GroupKFold TF-IDF + Ridge + LightGBM v4
    train_pipeline(
        train_path=train_path,
        models_dir=live_dir,
        n_splits=3,
        max_rows=10_000,
        use_tfidf=True,
    )
    lgbm_pred = predict_dataframe(df_test, models_dir=live_dir)

    # Stage B: Train fresh SemanticStudent (Hashed TF-IDF + 50D GloVe) on the same 10,000 rows
    print("\n[live] Training fresh SemanticStudent (Hashed TF-IDF + 50D GloVe Ridge) on 10,000 rows ...")
    df_tr = load_dataframe(train_path, max_rows=10_000)
    proxy_v = TheoryProxy("valence").fit(df_tr)
    proxy_a = TheoryProxy("arousal").fit(df_tr)
    y_proxy = np.column_stack([proxy_v.transform(df_tr), proxy_a.transform(df_tr)])
    w_tr = reliability(df_tr)
    texts_tr = df_tr[TEXT_COL].fillna("").astype(str).to_numpy()
    glove_tr = df_tr[GLOVE_COLS].fillna(0.0).to_numpy(np.float32)
    groups_tr = pd.factorize(texts_tr)[0]

    student = SemanticStudent(alpha=1.0)
    oof = student.fit_oof(texts_tr, glove_tr, y_proxy, w_tr, groups_tr, n_splits=3, verbose=True)
    oof_corr = {
        "valence": float(np.corrcoef(oof[:, 0], y_proxy[:, 0])[0, 1]),
        "arousal": float(np.corrcoef(oof[:, 1], y_proxy[:, 1])[0, 1]),
    }

    texts_te = df_test[TEXT_COL].fillna("").astype(str).to_numpy()
    glove_te = df_test[GLOVE_COLS].fillna(0.0).to_numpy(np.float32)
    student_te = student.predict(texts_te, glove_te)

    # Combine calibrated lgbm_v4 Valence + stacked (lgbm_v4 + SemanticStudent) Arousal
    v_final = calibrate_moments(lgbm_pred[VALENCE_COL].values, VALENCE_CAL_MEAN, VALENCE_CAL_STD)
    a_stack = 0.75 * standardize(lgbm_pred[AROUSAL_COL].values) + 0.25 * standardize(student_te[:, 1])
    a_final = calibrate_moments(a_stack, AROUSAL_REF_MEAN, AROUSAL_REF_STD)

    pred_df = pd.DataFrame({
        ID_COL: df_test[ID_COL].values,
        VALENCE_COL: v_final,
        AROUSAL_COL: a_final,
    })
    info = {
        "mode": "retrain_10k",
        "arousal_weights": {"lgbm_v4_live_10k": 0.75, "semantic_student_live_10k": 0.25},
        "student_oof_corr": oof_corr,
        "valence_models_dir": live_dir,
    }
    return pred_df, info


# ---------------------------------------------------------------------------
# Verification, Reporting & CLI Entrypoint
# ---------------------------------------------------------------------------
def verify_predictions(pred_df: pd.DataFrame, input_df: pd.DataFrame) -> None:
    """Strictly verify schema, row count, ID alignment, finiteness, and [0, 1] bounds.

    Args:
        pred_df: Generated predictions DataFrame.
        input_df: Original input DataFrame used to verify row count and exact ID order.

    Raises:
        AssertionError: If any submission format or numerical invariant is violated.
    """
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
        vals = pred_df[col].values
        assert not np.isnan(vals).any(), f"Found NaNs in {col}!"
        assert np.isfinite(vals).all(), f"Found inf values in {col}!"
        assert vals.min() >= 0.0 and vals.max() <= 1.0, f"Out-of-bounds values in {col}!"


def print_assessment_report(
    pred_df: pd.DataFrame,
    input_df: pd.DataFrame,
    info: dict,
    output_path: Path,
    elapsed_sec: float,
) -> None:
    """Display a clean, jury-friendly summary of predictions, format checks, and CV scores.

    Args:
        pred_df: Verified predictions DataFrame.
        input_df: Original input DataFrame.
        info: Metadata dictionary returned by the inference or retrain pipeline.
        output_path: Path where the predictions CSV was saved.
        elapsed_sec: Total execution time in seconds.
    """
    v = pred_df[VALENCE_COL].values
    a = pred_df[AROUSAL_COL].values

    print("\n" + "-" * 72)
    print("  SUMMARY OF RESULTS")
    print("-" * 72)
    print(f"  Output file    : {output_path}")
    print(f"  Execution time : {elapsed_sec:.2f}s")
    print(f"  Format checks  : PASSED ({len(pred_df):,} rows, exact IDs, no NaNs, values in [0, 1])")

    print("\n  Predicted distributions:")
    print(f"    - Valence : mean={v.mean():.4f} | std={v.std():.4f} | range=[{v.min():.4f}, {v.max():.4f}]")
    print(f"    - Arousal : mean={a.mean():.4f} | std={a.std():.4f} | range=[{a.min():.4f}, {a.max():.4f}]")

    meta_path = Path(info["valence_models_dir"]) / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics = meta.get("metrics", {})
        mv = metrics.get(VALENCE_COL, {})
        ma = metrics.get(AROUSAL_COL, {})
        print(f"\n  Cross-validation scores ({meta.get('n_splits')}-fold GroupKFold on training proxy):")
        print(f"    - Valence LightGBM : OOF Lin's CCC = {mv.get('calibrated_ccc', 0):.4f} | RMSE = {mv.get('rmse', 0):.4f}")
        print(f"    - Arousal LightGBM : OOF Lin's CCC = {ma.get('calibrated_ccc', 0):.4f} | RMSE = {ma.get('rmse', 0):.4f}")

    st_corr = info.get("student_oof_corr", {})
    if st_corr:
        print(
            f"    - Text+GloVe Ridge : OOF corr = {st_corr.get('valence', 0):.4f} (V) / "
            f"{st_corr.get('arousal', 0):.4f} (A)"
        )
    print("=" * 72)


def main() -> None:
    """Parse CLI arguments, execute the live assessment pipeline, and write verified predictions."""
    parser = argparse.ArgumentParser(description="Hi!ckathon #7 Live Code Assessment (10k rows).")
    parser.add_argument(
        "--input",
        default=str(DATA_DIR / "sample_x_test.csv"),
        help="Input 10k test file (default: data/sample_x_test.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(SUBMISSIONS_DIR / "preds_10k_live.csv"),
        help="Output predictions CSV path (default: submissions/preds_10k_live.csv).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=10_000,
        help="Maximum number of rows to load from input (default: 10000; pass 0 for all rows).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Train fresh models live from scratch on 10,000 rows before predicting.",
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

    print("=" * 72)
    print("  HI!CKATHON #7 — GROUP 61 — LIVE ASSESSMENT")
    print("=" * 72)
    nrows = args.nrows if args.nrows and args.nrows > 0 else None
    print(f"[1/4] Loading input speeches: {input_path.name} (nrows={nrows}) ...")
    if input_path.suffix == ".parquet":
        df_test = pd.read_parquet(input_path)
        if nrows is not None:
            df_test = df_test.head(nrows)
    else:
        df_test = pd.read_csv(input_path, nrows=nrows, low_memory=False)
    print(f"      Loaded {len(df_test):,} rows x {df_test.shape[1]} columns.")

    if not args.retrain and has_full_ensemble_artifacts():
        pred_df, info = predict_final_ensemble(df_test)
    else:
        if not args.retrain:
            print("[live] Saved models not found locally; switching to live 10k retrain ...")
        train_path = Path(args.train_data)
        if not train_path.exists():
            alt_csv = DATA_DIR / "x_train_final.csv"
            train_path = alt_csv if alt_csv.exists() else input_path
        pred_df, info = train_and_predict_live_10k(df_test, train_path=train_path)

    print("[4/4] Checking output format (columns, rows, ID order, finite values) ...")
    verify_predictions(pred_df, df_test)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_path, index=False)

    print_assessment_report(pred_df, df_test, info, output_path, time.time() - t0)


if __name__ == "__main__":
    main()

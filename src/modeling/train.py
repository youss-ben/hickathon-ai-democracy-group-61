"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Task 1 Unsupervised -> Supervised Pipeline (No pre-trained models, No AutoML)
Optimizing Lin's Concordance Correlation Coefficient (CCC):

  Phase 1 (Unsupervised target construction, when y_train is absent):
    Build strictly positive domain-weighted Valence & Arousal composites from
    Feature Families B, F, G, H (NRC + exact negation flip, non-neutral balance,
    extreme pos/neg, native & EN framing, thanks/cooperation/confrontation,
    high-arousal & exclamation cues, and short-outburst length), standardize
    per parliament, and anchor to [0, 1] with calibrated dynamic range to avoid
    Lin's CCC variance penalty. Backward-compatible inference is also supported
    for v2 (PCA-1) and v3 (length-invariant) saved bundles used in Arousal stacking.

  Phase 2 (Supervised distillation with GroupKFold by clean_text):
    Stage 1: Word (1-2 gram) + Char (3-5 gram) TF-IDF -> Out-of-Fold Ridge predictions.
    Stage 2: K-Fold Gradient Boosted Trees (LightGBM, with HistGBM fallback).
    Stage 3: Closed-form OOF Lin's CCC mean/variance calibration.
"""
import argparse
import json
import time
from pathlib import Path
import joblib
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    lgb = None
    HAS_LGB = False
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import RobustScaler

from src.config import ID_COL, MODELS_DIR, SOURCE_COL, TARGET_COLS, TEXT_COL
from src.modeling.features import build_tabular_features


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Lin's Concordance Correlation Coefficient (CCC)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mu_t, mu_p = np.mean(y_true), np.mean(y_pred)
    var_t, var_p = np.var(y_true), np.var(y_pred)
    cov = np.mean((y_true - mu_t) * (y_pred - mu_p))
    denom = var_t + var_p + (mu_t - mu_p) ** 2
    return float((2.0 * cov) / denom) if denom > 1e-12 else 0.0


def fit_ccc_calibrator(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Closed-form linear calibration maximizing Lin's CCC (fixes variance shrinkage)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mu_t, std_t = float(np.mean(y_true)), float(np.std(y_true))
    mu_p, std_p = float(np.mean(y_pred)), float(np.std(y_pred))
    scale = (std_t / std_p) if std_p > 1e-8 else 1.0
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if std_p > 1e-8 and std_t > 1e-8 else 0.0
    if corr <= 0:
        scale = 1.0
    bias = mu_t - scale * mu_p
    return {
        "scale": round(scale, 6),
        "bias": round(bias, 6),
        "clip_min": round(float(np.min(y_true)), 6),
        "clip_max": round(float(np.max(y_true)), 6),
    }


def apply_ccc_calibrator(y_pred: np.ndarray, cal: dict) -> np.ndarray:
    """Apply saved linear CCC calibration and clip to valid bounds."""
    out = cal["scale"] * np.asarray(y_pred, dtype=np.float64) + cal["bias"]
    return np.clip(out, cal["clip_min"], cal["clip_max"]).astype(np.float32)


def _extract_va_signal_matrices(
    df: pd.DataFrame,
    v_dim: int = 6,
    a_dim: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build multi-family (B, F, G, H) signal matrices for unsupervised Valence & Arousal.

    Supports v4 (6-V / 4-A, default), v3 (8-V / 6-A), and v2 (9-V / 10-A) so saved
    stacking components (lgbm_v2, lgbm_v3, lgbm_v4) can all be scored cleanly at inference.
    """
    def col(name: str, default: float = 0.0) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default).values.astype(np.float64)
        return np.full(len(df), default, dtype=np.float64)

    if v_dim == 9:
        # v2 Valence signals (9 features, RobustScaler + PCA-1)
        v_feats = np.column_stack([
            col("nrc_V_mean", 0.5),
            col("nrc_V_median", 0.5),
            col("nrc_V_fraction_above_060", 0.0) - col("nrc_V_fraction_below_040", 0.0),
            col("ctx_extreme_positive_fraction", 0.0) - col("ctx_extreme_negative_fraction", 0.0),
            col("ctx_positive_high_arousal_fraction", 0.0) - col("ctx_negative_high_arousal_fraction", 0.0),
            col("ctx_negation_scope_negative_fraction", 0.0) - col("ctx_negation_scope_positive_fraction", 0.0),
            col("native_positive_frame_density", 0.0) - col("native_negative_frame_density", 0.0),
            col("en_positive_frame_density", 0.0) - col("en_negative_frame_density", 0.0),
            col("en_cooperation_density", 0.0) - col("en_confrontation_density", 0.0),
        ])
    elif v_dim == 8:
        # v3 Valence signals (8 features, RobustScaler + PCA-1)
        v_feats = np.column_stack([
            col("nrc_V_mean", 0.5),
            col("nrc_V_median", 0.5),
            col("nrc_V_fraction_above_060", 0.0) - col("nrc_V_fraction_below_040", 0.0),
            col("ctx_extreme_positive_fraction", 0.0) - col("ctx_extreme_negative_fraction", 0.0),
            col("ctx_positive_high_arousal_fraction", 0.0) - col("ctx_negative_high_arousal_fraction", 0.0),
            col("native_positive_frame_density", 0.0) - col("native_negative_frame_density", 0.0),
            col("en_positive_frame_density", 0.0) - col("en_negative_frame_density", 0.0),
            col("en_cooperation_density", 0.0) - col("en_confrontation_density", 0.0),
        ])
    else:
        # v4 Valence signals (all strictly positively oriented with higher valence, including exact negation flip)
        f_neg = col("ctx_negation_scope_hit_fraction", 0.0)
        v_neg = col("ctx_negation_scope_valence_mean", 0.5)
        v_feats = np.column_stack([
            col("nrc_V_mean", 0.5) + f_neg * (1.0 - 2.0 * v_neg),
            col("nrc_V_fraction_above_060", 0.0) - col("nrc_V_fraction_below_040", 0.0),
            col("ctx_extreme_positive_fraction", 0.0) - col("ctx_extreme_negative_fraction", 0.0),
            col("native_positive_frame_density", 0.0) - col("native_negative_frame_density", 0.0),
            col("en_positive_frame_density", 0.0) - col("en_negative_frame_density", 0.0),
            col("en_thanks_density", 0.0) + col("en_cooperation_density", 0.0) - col("en_confrontation_density", 0.0),
        ])

    if a_dim == 10:
        # v2 Arousal signals (10 features, unconstrained PCA-1 — used as negative suppressor in Arousal stack)
        a_feats = np.column_stack([
            col("nrc_A_mean", 0.5),
            col("nrc_A_median", 0.5),
            col("nrc_A_q90", 0.5),
            col("nrc_A_fraction_above_060", 0.0) - col("nrc_A_fraction_below_040", 0.0),
            col("ctx_high_arousal_fraction", 0.0),
            col("ctx_arousal_abs_neutral_q90", 0.0),
            col("ctx_lexical_emotional_magnitude_mean", 0.0),
            col("ctx_before_exclamation_arousal_mean", 0.5),
            np.log1p(np.maximum(col("exclamation_density", 0.0), 0.0)),
            col("en_emphasis_density", 0.0) + col("en_intensifier_density", 0.0),
        ])
    elif a_dim == 6:
        # v3 Arousal signals (6 strictly length-invariant intensity features)
        a_feats = np.column_stack([
            col("nrc_A_mean", 0.5),
            col("nrc_A_fraction_above_060", 0.0) - col("nrc_A_fraction_below_040", 0.0),
            col("ctx_high_arousal_fraction", 0.0),
            np.log1p(np.maximum(col("exclamation_density", 0.0), 0.0)),
            col("en_confrontation_density", 0.0),
            col("en_emphasis_density", 0.0) + col("en_intensifier_density", 0.0),
        ])
    else:
        # v4 Arousal signals (incorporating the 0.59 LB discovery: intense + exclamatory + short outbursts)
        a_feats = np.column_stack([
            col("nrc_A_mean", 0.5),
            col("ctx_high_arousal_fraction", 0.0),
            np.log1p(np.maximum(col("exclamation_density", 0.0), 0.0)) + np.log1p(np.maximum(col("repeated_punctuation_density", 0.0), 0.0)),
            -col("log_n_words", 3.0),
        ])

    v_feats = np.nan_to_num(v_feats, nan=0.0, posinf=0.0, neginf=0.0)
    a_feats = np.nan_to_num(a_feats, nan=0.0, posinf=0.0, neginf=0.0)
    return v_feats, a_feats


def fit_unsupervised_va_constructor(
    df: pd.DataFrame,
    target_std_v: float = 0.125,
    target_std_a: float = 0.105,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Phase 1 (Unsupervised v4 — best of both branches):
      - Valence: Strictly positive weighted composite of 6 signals (NRC + exact negation flip,
        non-neutral balance, extreme pos/neg, native FR/EN framing, EN framing, thanks/coop/confr),
        aligned per parliament and anchored at global NRC Valence mean.
      - Arousal: Strictly positive weighted composite of 4 signals incorporating the 0.59 LB
        discovery (NRC Arousal + high-arousal fraction + exclamations + short-outburst `-log_n_words`),
        aligned per parliament and anchored at global NRC Arousal mean.
    """
    v_mat, a_mat = _extract_va_signal_matrices(df)

    v_scaler = RobustScaler(quantile_range=(5.0, 95.0))
    a_scaler = RobustScaler(quantile_range=(5.0, 95.0))
    v_scaled = np.clip(v_scaler.fit_transform(v_mat), -4.0, 4.0)
    a_scaled = np.clip(a_scaler.fit_transform(a_mat), -4.0, 4.0)

    # Strictly positive domain weights (no blind PCA sign inversions)
    v_weights = np.array([0.28, 0.18, 0.14, 0.16, 0.12, 0.12], dtype=np.float64)
    a_weights = np.array([0.32, 0.18, 0.26, 0.24], dtype=np.float64)
    v_raw = v_scaled @ v_weights
    a_raw = a_scaled @ a_weights

    # Per-parliament standardization (keeps French >= English on Valence and aligns spread across FR/EN)
    sources = df[SOURCE_COL].astype(str).values if SOURCE_COL in df.columns else np.full(len(df), "all")
    parl_stats = {}
    v_z = np.zeros_like(v_raw)
    a_z = np.zeros_like(a_raw)
    global_v_mu, global_v_sd = float(np.mean(v_raw)), float(np.std(v_raw) + 1e-8)
    global_a_mu, global_a_sd = float(np.mean(a_raw)), float(np.std(a_raw) + 1e-8)

    for src in np.unique(sources):
        m = sources == src
        v_mu, v_sd = float(np.mean(v_raw[m])), float(np.std(v_raw[m]) + 1e-8)
        a_mu, a_sd = float(np.mean(a_raw[m])), float(np.std(a_raw[m]) + 1e-8)
        parl_stats[src] = {"v_mu": v_mu, "v_sd": v_sd, "a_mu": a_mu, "a_sd": a_sd}
        v_z[m] = (v_raw[m] - v_mu) / v_sd
        a_z[m] = (a_raw[m] - a_mu) / a_sd

    anchor_v = float(np.mean(df["nrc_V_mean"].fillna(0.5).values))
    anchor_a = float(np.mean(df["nrc_A_mean"].fillna(0.5).values))

    v_target = np.clip(anchor_v + target_std_v * v_z, 0.02, 0.98)
    a_target = np.clip(anchor_a + target_std_a * a_z, 0.02, 0.98)
    y_pseudo = np.column_stack([v_target, a_target]).astype(np.float32)

    cov = df["nrc_word_coverage"].fillna(0.0).clip(0.0, 1.0).values if "nrc_word_coverage" in df.columns else np.ones(len(df))
    length_w = np.clip(df["log_n_words"].fillna(2.0).values / 4.0, 0.25, 1.0) if "log_n_words" in df.columns else np.ones(len(df))
    weights = (cov * length_w).astype(np.float32)

    bundle = {
        "v_scaler": v_scaler,
        "a_scaler": a_scaler,
        "v_weights": v_weights,
        "a_weights": a_weights,
        "parl_stats": parl_stats,
        "global_stats": {"v_mu": global_v_mu, "v_sd": global_v_sd, "a_mu": global_a_mu, "a_sd": global_a_sd},
        "anchor_v": anchor_v,
        "anchor_a": anchor_a,
        "target_std_v": target_std_v,
        "target_std_a": target_std_a,
    }
    corr_v_nrc = float(np.corrcoef(v_target, df["nrc_V_mean"].fillna(0.5).values)[0, 1])
    corr_a_nrc = float(np.corrcoef(a_target, a_mat[:, 0])[0, 1])
    corr_a_len = float(np.corrcoef(a_target, df["log_n_words"].fillna(0).values)[0, 1]) if "log_n_words" in df.columns else 0.0
    corr_a_excl = float(np.corrcoef(a_target, a_mat[:, 2])[0, 1])
    print(f"[phase 1] Valence sanity check  -> corr(nrc_V)={corr_v_nrc:+.3f}")
    print(
        f"[phase 1] Arousal sanity checks -> corr(nrc_A)={corr_a_nrc:+.3f} | "
        f"corr(log_n_words)={corr_a_len:+.3f} | corr(excl)={corr_a_excl:+.3f}"
    )
    print(
        f"[phase 1] Constructed targets -> "
        f"V: mean={v_target.mean():.4f} std={v_target.std():.4f} | "
        f"A: mean={a_target.mean():.4f} std={a_target.std():.4f}"
    )
    return y_pseudo, weights, bundle


def transform_unsupervised_va(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Apply saved Phase-1 unsupervised VA constructor (v2, v3, or v4) to new data (no leakage)."""
    v_dim = int(getattr(bundle["v_scaler"], "n_features_in_", 6))
    a_dim = int(getattr(bundle["a_scaler"], "n_features_in_", 4))
    v_mat, a_mat = _extract_va_signal_matrices(df, v_dim=v_dim, a_dim=a_dim)

    v_clip = 5.0 if "v_pca" in bundle else 4.0
    a_clip = 5.0 if "a_pca" in bundle else 4.0
    v_scaled = np.clip(bundle["v_scaler"].transform(v_mat), -v_clip, v_clip)
    a_scaled = np.clip(bundle["a_scaler"].transform(a_mat), -a_clip, a_clip)

    if "v_pca" in bundle:
        v_raw = bundle["v_pca"].transform(v_scaled).ravel() * bundle["v_sign"]
    else:
        v_raw = v_scaled @ bundle["v_weights"]

    if "a_pca" in bundle:
        a_raw = bundle["a_pca"].transform(a_scaled).ravel() * bundle["a_sign"]
    else:
        a_raw = a_scaled @ bundle["a_weights"]

    sources = df[SOURCE_COL].astype(str).values if SOURCE_COL in df.columns else np.full(len(df), "all")
    v_z = np.zeros_like(v_raw)
    a_z = np.zeros_like(a_raw)
    g = bundle["global_stats"]
    for src in np.unique(sources):
        m = sources == src
        st = bundle["parl_stats"].get(src, g)
        v_z[m] = (v_raw[m] - st["v_mu"]) / st["v_sd"]
        a_z[m] = (a_raw[m] - st["a_mu"]) / st["a_sd"]

    v_out = np.clip(bundle["anchor_v"] + bundle["target_std_v"] * v_z, 0.02, 0.98)
    a_out = np.clip(bundle["anchor_a"] + bundle["target_std_a"] * a_z, 0.02, 0.98)
    return np.column_stack([v_out, a_out]).astype(np.float32)


def load_dataframe(path: Path, max_rows: int | None = None, random_state: int = 42) -> pd.DataFrame:
    """Load a Parquet or CSV dataset with optional parliament-stratified subsampling.

    Args:
        path: Path to a `.parquet` or `.csv` file.
        max_rows: Optional maximum number of rows (stratified evenly across parliaments).
        random_state: Random seed for reproducible subsampling.

    Returns:
        Loaded (and optionally stratified-subsampled) DataFrame.
    """
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
    if max_rows is not None and len(df) > max_rows:
        if SOURCE_COL in df.columns:
            n_parl = df[SOURCE_COL].nunique()
            per_parl = max(1, max_rows // n_parl)
            parts = [
                g.sample(min(len(g), per_parl), random_state=random_state)
                for _, g in df.groupby(SOURCE_COL, sort=False)
            ]
            df = pd.concat(parts, ignore_index=True)
        else:
            df = df.sample(max_rows, random_state=random_state).reset_index(drop=True)
    return df


def fit_tfidf_ridge_oof(
    texts: pd.Series,
    y_mat: np.ndarray,
    folds: list,
    sample_weight: np.ndarray | None = None,
    max_word_features: int = 50_000,
    max_char_features: int = 25_000,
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
        sw = sample_weight[tr_idx] if sample_weight is not None else None
        ridge.fit(X_tfidf[tr_idx], y_mat[tr_idx], sample_weight=sw)
        oof_ridge[va_idx] = ridge.predict(X_tfidf[va_idx]).astype(np.float32)

    full_ridge = Ridge(alpha=alpha, solver="lsqr", random_state=42)
    full_ridge.fit(X_tfidf, y_mat, sample_weight=sample_weight)

    for j, tcol in enumerate(TARGET_COLS):
        ccc = lins_ccc(y_mat[:, j], oof_ridge[:, j])
        rmse = root_mean_squared_error(y_mat[:, j], oof_ridge[:, j])
        print(f"  [Ridge OOF] {tcol}: Lin's CCC={ccc:.4f} | RMSE={rmse:.5f}")

    return oof_ridge, {"word_vec": word_vec, "char_vec": char_vec, "ridge": full_ridge}


def train_pipeline(
    train_path: Path,
    models_dir: Path,
    y_train_path: Path | None = None,
    n_splits: int = 5,
    max_rows: int | None = None,
    use_tfidf: bool = True,
    weak_supervision: bool = False,
) -> dict:
    """Train the end-to-end Task 1 pipeline and persist all model artifacts and CV metrics.

    Args:
        train_path: Path to training features (Parquet or CSV).
        models_dir: Destination directory for saved models, scalers, and `metadata.json`.
        y_train_path: Optional path to ground-truth target labels if available.
        n_splits: Number of GroupKFold cross-validation folds (grouped by `clean_text`).
        max_rows: Optional parliament-stratified row cap for fast runs.
        use_tfidf: Whether to fit Word + Char TF-IDF Ridge out-of-fold meta-features.
        weak_supervision: Force unsupervised->supervised mode even if targets exist.

    Returns:
        Dictionary of training metadata, OOF Lin's CCC/RMSE/MAE metrics, and calibrators.
    """
    t0 = time.time()
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] Loading {train_path} ...")
    df = load_dataframe(train_path, max_rows=max_rows)

    if y_train_path is not None and y_train_path.exists():
        print(f"[train] Merging targets from {y_train_path} on '{ID_COL}' ...")
        y_df = pd.read_parquet(y_train_path) if y_train_path.suffix == ".parquet" else pd.read_csv(y_train_path)
        df = df.merge(y_df[[ID_COL] + TARGET_COLS], on=ID_COL, how="inner")

    has_true_targets = all(tcol in df.columns for tcol in TARGET_COLS)
    va_bundle = None
    if has_true_targets and not weak_supervision:
        mode = "supervised"
        y_mat = df[TARGET_COLS].values.astype(np.float32)
        sample_weight = None
        exclude_prefixes = ()
        print(f"[train] Mode: TRUE SUPERVISED on {len(df):,} rows.")
    else:
        mode = "unsupervised_to_supervised"
        print("[train] Mode: UNSUPERVISED -> SUPERVISED (Multi-Family PCA-1 + Per-Parliament Calibration).")
        if "nrc_word_coverage" in df.columns and "log_n_words" in df.columns:
            mask = (df["nrc_word_coverage"] >= 0.50) & (df["log_n_words"] >= 2.0)
            if mask.sum() >= 5_000:
                df = df.loc[mask].reset_index(drop=True)
        y_mat, sample_weight, va_bundle = fit_unsupervised_va_constructor(df)
        joblib.dump(va_bundle, models_dir / "unsupervised_va.joblib", compress=3)
        # Exclude NRC & ctx columns from Phase-2 inputs so the supervised model genuinely learns from text/GloVe/rhetoric
        exclude_prefixes = ("nrc_", "ctx_")
        print(f"[train] Training Phase-2 supervised models on {len(df):,} high-coverage speeches.")

    X_tab, base_cols = build_tabular_features(df)
    if exclude_prefixes:
        base_cols = [c for c in base_cols if not c.startswith(exclude_prefixes)]
        drop_cols = [c for c in X_tab.columns if c.startswith(exclude_prefixes) or "nrc" in c.lower()]
        X_tab = X_tab.drop(columns=drop_cols)

    # Use GroupKFold grouped by clean_text to prevent exact-duplicate text leakage across folds
    if TEXT_COL in df.columns:
        groups = pd.util.hash_pandas_object(df[TEXT_COL].fillna("").astype(str), index=False).values
        gkf = GroupKFold(n_splits=n_splits)
        folds = list(gkf.split(X_tab, groups=groups))
        print(f"[train] CV strategy: {n_splits}-fold GroupKFold grouped by clean_text (zero duplicate leakage).")
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(kf.split(X_tab))

    tfidf_bundle = None
    if use_tfidf and TEXT_COL in df.columns:
        oof_ridge, tfidf_bundle = fit_tfidf_ridge_oof(
            df[TEXT_COL], y_mat, folds, sample_weight=sample_weight
        )
        X_tab = pd.concat(
            [X_tab, pd.DataFrame({"oof_ridge_valence": oof_ridge[:, 0], "oof_ridge_arousal": oof_ridge[:, 1]}, index=X_tab.index)],
            axis=1,
        )
        joblib.dump(tfidf_bundle, models_dir / "tfidf_ridge.joblib", compress=3)

    backend = "lightgbm" if HAS_LGB else "hist_gbm"
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    metrics = {}
    calibrators = {}
    oof_preds = np.zeros_like(y_mat, dtype=np.float32)

    for j, tcol in enumerate(TARGET_COLS):
        print(f"\n[stage 2] Training {n_splits}-fold {backend} for {tcol} ...")
        fold_models = []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
            if HAS_LGB:
                model = lgb.LGBMRegressor(**{**lgb_params, "random_state": 42 + fold_idx})
                model.fit(
                    X_tab.iloc[tr_idx],
                    y_mat[tr_idx, j],
                    sample_weight=sw_tr,
                    eval_set=[(X_tab.iloc[va_idx], y_mat[va_idx, j])],
                    callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
                )
                n_iter = model.best_iteration_
            else:
                model = HistGradientBoostingRegressor(
                    max_iter=450,
                    learning_rate=0.05,
                    max_leaf_nodes=63,
                    min_samples_leaf=50,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=42 + fold_idx,
                )
                model.fit(X_tab.iloc[tr_idx], y_mat[tr_idx, j], sample_weight=sw_tr)
                n_iter = model.n_iter_
            oof_preds[va_idx, j] = model.predict(X_tab.iloc[va_idx]).astype(np.float32)
            fold_models.append(model)
            f_ccc = lins_ccc(y_mat[va_idx, j], oof_preds[va_idx, j])
            print(f"  Fold {fold_idx + 1}/{n_splits} | n_iter={n_iter} | Lin's CCC={f_ccc:.4f}")

        raw_ccc = lins_ccc(y_mat[:, j], oof_preds[:, j])
        cal = fit_ccc_calibrator(y_mat[:, j], oof_preds[:, j])
        cal_preds = apply_ccc_calibrator(oof_preds[:, j], cal)
        cal_ccc = lins_ccc(y_mat[:, j], cal_preds)
        rmse = float(root_mean_squared_error(y_mat[:, j], cal_preds))
        mae = float(mean_absolute_error(y_mat[:, j], cal_preds))

        calibrators[tcol] = cal
        metrics[tcol] = {
            "raw_ccc": round(raw_ccc, 5),
            "calibrated_ccc": round(cal_ccc, 5),
            "rmse": round(rmse, 5),
            "mae": round(mae, 5),
        }
        print(
            f"==> [GBDT OOF] {tcol}: raw CCC={raw_ccc:.4f} -> calibrated CCC={cal_ccc:.4f} "
            f"(scale={cal['scale']:.3f}) | RMSE={rmse:.5f}"
        )
        joblib.dump(fold_models, models_dir / f"lgbm_{tcol}.joblib", compress=3)

    mean_ccc = float(np.mean([metrics[t]["calibrated_ccc"] for t in TARGET_COLS]))
    print(f"\n[SUMMARY] Mode={mode} | Mean OOF Lin's CCC = {mean_ccc:.4f}")

    meta = {
        "mode": mode,
        "backend": backend,
        "base_cols": base_cols,
        "feature_cols": list(X_tab.columns),
        "use_tfidf": use_tfidf and tfidf_bundle is not None,
        "n_splits": n_splits,
        "calibrators": calibrators,
        "metrics": metrics,
        "mean_oof_ccc": round(mean_ccc, 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] Done in {meta['elapsed_sec']}s. Artifacts saved to {models_dir}")
    return meta


def main() -> None:
    """Parse CLI arguments and launch the Task 1 training pipeline."""
    parser = argparse.ArgumentParser(description="Train Task 1 model maximizing Lin's CCC.")
    parser.add_argument("--train", required=True, help="Path to x_train_final.parquet or .csv")
    parser.add_argument("--y-train", default=None, help="Optional path to separate y_train CSV/Parquet")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory to save model artifacts")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap")
    parser.add_argument("--no-tfidf", action="store_true", help="Skip TF-IDF Ridge stage")
    parser.add_argument("--weak-supervision", action="store_true", help="Force unsupervised->supervised mode")
    args = parser.parse_args()

    train_pipeline(
        train_path=Path(args.train),
        models_dir=Path(args.models_dir),
        y_train_path=Path(args.y_train) if args.y_train else None,
        n_splits=args.folds,
        max_rows=args.max_rows,
        use_tfidf=not args.no_tfidf,
        weak_supervision=args.weak_supervision,
    )


if __name__ == "__main__":
    main()

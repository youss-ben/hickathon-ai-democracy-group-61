"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Shared feature engineering for Task 1 (used identically in train.py and predict.py).
"""
from typing import List, Tuple
import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL, SOURCE_COL, TARGET_COLS, TEXT_COL

PARLIAMENT_MAP = {
    "assemblee": 0,
    "senat": 1,
    "uk_commons": 2,
    "us_congress": 3,
    "italia": 4,
}


def build_tabular_features(
    df: pd.DataFrame,
    feature_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build a clean, leak-free numeric feature matrix shared identically by train and inference.

    Engineers calendar features from `date`, numeric parliament/language indicators from
    `source`, and domain interactions (NRC Valence/Arousal contrast, spread, and expressive
    punctuation density), while sanitizing infinities and missing values into float32.

    Args:
        df: Raw input DataFrame of parliamentary speeches.
        feature_cols: Optional list of base numeric feature names to retain (from training
            metadata) so train and inference columns match exactly.

    Returns:
        Tuple of (engineered float32 feature DataFrame, list of base numeric column names).
    """
    exclude = {ID_COL, TEXT_COL, DATE_COL, SOURCE_COL, *TARGET_COLS}
    if feature_cols is None:
        base_cols = [
            c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
    else:
        base_cols = [c for c in feature_cols if c in df.columns]

    X = df[base_cols].copy()

    # Date features
    if DATE_COL in df.columns:
        dt = pd.to_datetime(df[DATE_COL], errors="coerce")
        X["feat_year"] = dt.dt.year.fillna(2015).astype("float32")
        X["feat_month"] = dt.dt.month.fillna(6).astype("float32")
        X["feat_dayofyear"] = dt.dt.dayofyear.fillna(180).astype("float32")

    # Parliament categorical code
    if SOURCE_COL in df.columns:
        X["feat_source_id"] = (
            df[SOURCE_COL].astype(str).map(PARLIAMENT_MAP).fillna(-1).astype("int8")
        )
        X["feat_is_french"] = df[SOURCE_COL].isin(["assemblee", "senat"]).astype("int8")

    # High-signal domain interactions (if NRC & length columns exist)
    if {"nrc_V_mean", "nrc_A_mean"}.issubset(X.columns):
        X["feat_nrc_VA_diff"] = (X["nrc_A_mean"] - X["nrc_V_mean"]).astype("float32")
        X["feat_nrc_VA_prod"] = (X["nrc_A_mean"] * X["nrc_V_mean"]).astype("float32")
    if {"nrc_V_max", "nrc_V_min"}.issubset(X.columns):
        X["feat_nrc_V_range"] = (X["nrc_V_max"] - X["nrc_V_min"]).astype("float32")
    if {"nrc_A_max", "nrc_A_min"}.issubset(X.columns):
        X["feat_nrc_A_range"] = (X["nrc_A_max"] - X["nrc_A_min"]).astype("float32")
    if {"exclamation_density", "question_density"}.issubset(X.columns):
        X["feat_punct_expressive"] = (
            X["exclamation_density"] + X["question_density"]
        ).astype("float32")

    # Ensure finite float32 values
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in X.columns:
        if X[col].dtype == "float64":
            X[col] = X[col].astype("float32")

    return X, base_cols

"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Proxy targets for valence and arousal (no training labels are provided).

Valence  = nrc_V_mean (NRC-VAD word average).
Arousal  = "A6c": mean percentile of
             (1) nrc_A_mean                     word arousal
             (2) ctx_high_arousal_fraction      share of strongly arousing words
             (3) exclamation_density + repeated_punctuation_density,
                 ranked WITHIN each parliament  (French transcripts use "!" far more)
           then linearly rescaled to the mean/std of nrc_A_mean on train.

Percentiles are fitted on the training set and applied unchanged to any other set.
"""
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from src.config import ID_COL, SOURCE_COL, TARGET_COLS


def _exclam(df: pd.DataFrame) -> pd.Series:
    return df["exclamation_density"] + df["repeated_punctuation_density"]


def _percentile(ref_sorted: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of `values` within the reference distribution (ties -> middle)."""
    lo = np.searchsorted(ref_sorted, values, side="left")
    hi = np.searchsorted(ref_sorted, values, side="right")
    return (lo + hi) / (2.0 * len(ref_sorted))


@dataclass
class ArousalProxy:
    ref_lex: np.ndarray = None
    ref_high: np.ndarray = None
    ref_exclam: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_mean: float = 0.0
    raw_std: float = 1.0
    target_mean: float = 0.0
    target_std: float = 1.0

    def fit(self, train: pd.DataFrame) -> "ArousalProxy":
        self.ref_lex = np.sort(train["nrc_A_mean"].to_numpy())
        self.ref_high = np.sort(train["ctx_high_arousal_fraction"].to_numpy())
        ex = _exclam(train)
        self.ref_exclam = {s: np.sort(ex[train[SOURCE_COL] == s].to_numpy())
                           for s in train[SOURCE_COL].unique()}
        raw = self._raw(train)
        self.raw_mean, self.raw_std = float(raw.mean()), float(raw.std())
        self.target_mean = float(train["nrc_A_mean"].mean())
        self.target_std = float(train["nrc_A_mean"].std())
        return self

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        p_lex = _percentile(self.ref_lex, df["nrc_A_mean"].to_numpy())
        p_high = _percentile(self.ref_high, df["ctx_high_arousal_fraction"].to_numpy())
        ex = _exclam(df).to_numpy()
        p_ex = np.full(len(df), 0.5)
        src = df[SOURCE_COL].to_numpy()
        for s, ref in self.ref_exclam.items():
            m = src == s
            p_ex[m] = _percentile(ref, ex[m])
        return (p_lex + p_high + p_ex) / 3.0

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        z = (self._raw(df) - self.raw_mean) / self.raw_std
        return self.target_mean + self.target_std * z


def build_predictions(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Return a submission-shaped frame: id, valence, arousal."""
    arousal = ArousalProxy().fit(train)
    return pd.DataFrame({
        ID_COL: test[ID_COL].to_numpy(),
        TARGET_COLS[0]: test["nrc_V_mean"].to_numpy(),
        TARGET_COLS[1]: arousal.transform(test),
    })

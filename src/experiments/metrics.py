"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Metric, calibration and label-free validity tools.

Key identity (Lin's CCC):
    CCC = rho * 2v / (1 + v^2 + u^2),  v = sd_pred / sd_true,  u = (mean_pred - mean_true) / sd_true
so CCC = rho exactly when the prediction has the target's mean and standard deviation.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


# --------------------------------------------------------------------------- metric
def ccc(y_true, y_pred) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def ccc_calibration_factor(v: float, u: float = 0.0) -> float:
    """Share of the correlation kept by CCC for spread ratio v and standardized mean offset u."""
    return 2 * v / (1 + v ** 2 + u ** 2)


# --------------------------------------------------------------------------- transforms
class RankNormal:
    """Rank-based inverse-normal transform fitted on a reference sample (optionally per group).

    Robust to outliers and zero-inflation; the fitted reference is reused unchanged on new data.
    """

    def fit(self, x, groups=None):
        x = np.asarray(x, float)
        if groups is None:
            self.ref = {None: np.sort(x)}
        else:
            g = np.asarray(groups)
            self.ref = {k: np.sort(x[g == k]) for k in np.unique(g)}
        return self

    def transform(self, x, groups=None):
        x = np.asarray(x, float)
        out = np.zeros(len(x))
        keys = [None] if groups is None else np.unique(np.asarray(groups))
        for k in keys:
            m = np.ones(len(x), bool) if k is None else (np.asarray(groups) == k)
            ref = self.ref.get(k, self.ref.get(None, next(iter(self.ref.values()))))
            lo = np.searchsorted(ref, x[m], "left")
            hi = np.searchsorted(ref, x[m], "right")
            pct = (lo + hi) / (2.0 * len(ref))
            pct = np.clip(pct, 0.5 / len(ref), 1 - 0.5 / len(ref))
            out[m] = norm.ppf(pct)
        return out


def winsorize(z, c: float = 4.0) -> np.ndarray:
    """Cap standardized scores at +/- c sd (ridge on 1-2 word texts yields |z| up to 16;
    Pearson/CCC is sensitive to such outliers)."""
    z = np.asarray(z, float)
    z = (z - z.mean()) / z.std()
    return np.clip(z, -c, c)


def match_moments(p, mean: float, sd: float, clip_sd: float = 4.0) -> np.ndarray:
    """Winsorize at +/- clip_sd, then affine map to a given mean / sd
    (the affine part leaves every correlation unchanged)."""
    p = winsorize(p, clip_sd)
    return mean + sd * (p - p.mean()) / p.std()


# --------------------------------------------------------------------------- combining predictors
def optimal_blend(r, R):
    """Best linear combination of standardized predictors given their validities r (corr with truth)
    and their inter-correlation matrix R:  w ∝ R^{-1} r,  achievable corr = sqrt(r' R^{-1} r)."""
    r, R = np.asarray(r, float), np.asarray(R, float)
    w = np.linalg.solve(R, r)
    return w / w.sum(), float(np.sqrt(r @ w))


def equal_validity_gain(r12: float) -> float:
    """Gain factor of an equal-weight blend of two predictors with equal validity and correlation r12."""
    return float(np.sqrt(2.0 / (1.0 + r12)))


def optimal_spread_from_two_scores(c1, s1, c2, s2):
    """Same predictor, same mean, two spreads s1, s2 with leaderboard CCC c1, c2.
    CCC(s) = K s / (T + s^2)  =>  T = (c2 s2 - c1 s1) / (c1/s1 - c2/s2),  s* = sqrt(T)."""
    T = (c2 * s2 - c1 * s1) / (c1 / s1 - c2 / s2)
    if T <= 0:
        return np.nan, np.nan
    K = c1 * (T + s1 ** 2) / s1
    return float(np.sqrt(T)), float(K / (2 * np.sqrt(T)))


# --------------------------------------------------------------------------- label-free validity
MARKERS = {
    "low_arousal_procedural": r"^(?:la parole est à|quel est l'avis|je mets aux voix|l'amendement n|la séance est (?:levée|suspendue|reprise)|je suspends la séance|i beg to move|the question is|i ask unanimous consent|i yield|the clerk will|the speaker pro tempore|without objection)",
    "high_arousal_uproar": r"\((?:vives )?(?:applaudissements|exclamations|protestations|rires|murmures|huées|brouhaha|vifs applaudissements)|\[interruption|hon\. members: hear, hear|\bhear, hear\b|\(laughter\)|\[laughter\]",
    "pos_valence_congrats": r"\b(?:je (?:vous |te |les |la |le )?félicite|félicitations|bravo|congratulat\w*|i am (?:delighted|pleased)|je me réjouis|warmly welcome|pay tribute)\b",
    "neg_valence_condemn": r"\b(?:scandal\w*|c'est une honte|quelle honte|disgrace\w*|shameful|outrag\w*|inadmissible|unacceptable|inacceptable|mensonge\w*|lamentable|indécent)\b",
}


def text_markers(texts: pd.Series) -> pd.DataFrame:
    t = texts.fillna("").astype(str)
    return pd.DataFrame({k: t.str.contains(re.compile(p, re.IGNORECASE)) for k, p in MARKERS.items()},
                        index=texts.index)


def known_groups_auc(score, pos, neg, strata, min_n: int = 20) -> float:
    """AUC of `score` for pos vs neg speeches, computed within strata (e.g. parliament x length band)
    and averaged with weights min(n_pos, n_neg). 0.5 = chance."""
    score, pos, neg, strata = map(np.asarray, (score, pos, neg, strata))
    keep = (pos | neg) & ~(pos & neg)
    aucs, ws = [], []
    for s in np.unique(strata[keep]):
        m = keep & (strata == s)
        p = pos[m]
        if p.sum() >= min_n and (~p).sum() >= min_n:
            aucs.append(roc_auc_score(p, score[m]))
            ws.append(min(p.sum(), (~p).sum()))
    return float(np.average(aucs, weights=ws)) if aucs else float("nan")

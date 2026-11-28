"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Label-free proxy targets.

A  (baseline)      : NRC word average (nrc_V_mean / nrc_A_mean).
B  (theory-driven) : equal-weight average of rank-normal scores of DISTINCT constructs
                     (Dawes, 1979: unit weights are robust when no criterion is available).

  Valence constructs
    lexicon_negation : nrc_V_mean with words in negation scope flipped around 0.5
                       = nrc_V_mean + f * (1 - 2 * v_neg),  f = share of NRC hits after a negation
    framing          : - en_negative_positive_frame_ratio   (less crisis/threat framing)
    social_tone      : en_thanks + en_cooperation - en_confrontation

  Arousal constructs
    lexicon          : nrc_A_mean
    strong_words     : ctx_high_arousal_fraction  (share of words with arousal > 0.6)
    exclamation      : exclamation_density + repeated_punctuation_density,
                       ranked WITHIN parliament (French transcripts use "!" ~80x more than UK/US)

All rank references are fitted on train and reused unchanged on any other set.
"""
import numpy as np
import pandas as pd

from src.experiments.metrics import RankNormal

PROXY_FEATURES = [
    "nrc_V_mean", "nrc_A_mean", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
    "en_negative_positive_frame_ratio", "en_thanks_density", "en_cooperation_density",
    "en_confrontation_density", "ctx_high_arousal_fraction", "exclamation_density",
    "repeated_punctuation_density",
]


def valence_constructs(df: pd.DataFrame) -> dict:
    f, vn = df["ctx_negation_scope_hit_fraction"], df["ctx_negation_scope_valence_mean"]
    return {
        "lexicon_negation": df["nrc_V_mean"] + f * (1 - 2 * vn),
        "framing": -df["en_negative_positive_frame_ratio"],
        "social_tone": df["en_thanks_density"] + df["en_cooperation_density"] - df["en_confrontation_density"],
    }


def arousal_constructs(df: pd.DataFrame) -> dict:
    return {
        "lexicon": df["nrc_A_mean"],
        "strong_words": df["ctx_high_arousal_fraction"],
        "exclamation": df["exclamation_density"] + df["repeated_punctuation_density"],
    }


WITHIN_PARLIAMENT = {"exclamation"}


class TheoryProxy:
    """Equal-weight composite of rank-normal construct scores, standardized on train."""

    def __init__(self, target: str):
        assert target in ("valence", "arousal")
        self.target = target
        self.builder = valence_constructs if target == "valence" else arousal_constructs

    def _scores(self, df):
        out = {}
        for name, x in self.builder(df).items():
            g = df["source"].to_numpy() if name in WITHIN_PARLIAMENT else None
            out[name] = self.rn[name].transform(x.to_numpy(), g)
        return pd.DataFrame(out, index=df.index)

    def fit(self, train: pd.DataFrame):
        self.rn = {}
        for name, x in self.builder(train).items():
            g = train["source"].to_numpy() if name in WITHIN_PARLIAMENT else None
            self.rn[name] = RankNormal().fit(x.to_numpy(), g)
        comp = self._scores(train).mean(axis=1)
        self.mu, self.sd = float(comp.mean()), float(comp.std())
        return self

    def transform(self, df: pd.DataFrame, return_constructs: bool = False):
        sc = self._scores(df)
        z = (sc.mean(axis=1).to_numpy() - self.mu) / self.sd
        return (z, sc) if return_constructs else z


def lexicon_baseline(df: pd.DataFrame, target: str) -> np.ndarray:
    return df["nrc_V_mean" if target == "valence" else "nrc_A_mean"].to_numpy(float)


def reliability(df: pd.DataFrame, kappa: float = 5.0) -> np.ndarray:
    """lambda = h / (h + kappa), h = number of NRC-matched words (proxy noise variance ~ 1/h)."""
    h = np.expm1(df["nrc_hit_count_log"].to_numpy(float))
    return h / (h + kappa)

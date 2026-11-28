"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Controlled variants of a candidate, built from cached standardized predictions
(data/cache/experiments/candidates_test.parquet). Each variant changes ONE thing.

  within  : standardize within each parliament (removes between-parliament differences)
  spread  : multiply the spread by a factor (same mean, same correlation)

Usage:
  python -m src.experiments.variants --valence D --arousal C --within
  python -m src.experiments.variants --valence D --arousal C --spread 1.5 [--reference file.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, SUBMISSIONS_DIR, TARGET_COLS
from src.experiments.metrics import match_moments

CACHE = DATA_DIR / "cache" / "experiments"
OUT = SUBMISSIONS_DIR / "candidates"
TARGETS = ("valence", "arousal")


def within_parliament(x: np.ndarray, source: np.ndarray) -> np.ndarray:
    s = pd.Series(x)
    g = s.groupby(source)
    return ((s - g.transform("mean")) / g.transform("std")).to_numpy()


def main(a):
    cand = pd.read_parquet(CACHE / "candidates_test.parquet")
    if a.reference:
        ref = pd.read_csv(a.reference)
        moments = {t: {"mean": float(ref[c].mean()), "sd": float(ref[c].std())} for c, t in zip(TARGET_COLS, TARGETS)}
    else:
        moments = json.loads((OUT / "diagnostics.json").read_text())["default_moments"]
    source = pd.read_parquet(DATA_DIR / "parquet" / "x_test_final.parquet", columns=["id", "source"])
    source = cand[["id"]].merge(source, on="id", how="left")["source"].to_numpy()

    out = pd.DataFrame({"id": cand["id"]})
    for col, t, k in zip(TARGET_COLS, TARGETS, (a.valence, a.arousal)):
        x = cand[f"{k}_{t}"].to_numpy()
        if a.within:
            x = within_parliament(x, source)
        # same bounds as the reference pipeline (it clips its outputs to [0.02, 0.98])
        out[col] = np.clip(match_moments(x, moments[t]["mean"], moments[t]["sd"] * a.spread), 0.02, 0.98)
    tag = f"V-{a.valence}_A-{a.arousal}" + ("_within" if a.within else "") + (f"_spread{a.spread:g}" if a.spread != 1 else "")
    tag += "_matched" if a.reference else ""
    path = OUT / f"var_{tag}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} | moments used: {moments} | spread factor {a.spread}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--valence", default="D", choices=list("ABCD"))
    p.add_argument("--arousal", default="C", choices=list("ABCD"))
    p.add_argument("--within", action="store_true")
    p.add_argument("--spread", type=float, default=1.0)
    p.add_argument("--reference", type=Path, default=None)
    main(p.parse_args())

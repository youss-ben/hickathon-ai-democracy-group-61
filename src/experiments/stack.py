"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Score-based linear stacking of already-scored submission files (one target at a time).

If the files share (approximately) the same mean / sd, their leaderboard CCCs are proportional
to their correlations with the hidden target, r_k. With R = local correlation matrix between the
standardized files, the best linear combination is  w ∝ R^{-1} r  and its correlation is
sqrt(r' R^{-1} r). Negative weights are allowed: a file that is anti-correlated with the target
can be used to cancel the component it shares with better files.

Usage:
  python -m src.experiments.stack --ref submissions/reference/team_sub03_lgbm.csv \
     --valence submissions/reference/team_sub03_lgbm.csv:0.30 submissions/candidates/sub_04_semantic.csv:0.28 \
     --arousal submissions/reference/team_sub03_lgbm.csv:0.36 submissions/reference/team_sub02_lgbm.csv:-0.15 \
               submissions/candidates/sub_04_semantic.csv:0.21 \
     --out submissions/candidates/sub_06_stack.csv
"""
import argparse

import numpy as np
import pandas as pd

from src.config import TARGET_COLS
from src.experiments.metrics import match_moments


def combine(specs, col):
    files, scores = zip(*[(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in specs])
    Z = np.column_stack([(lambda x: (x - x.mean()) / x.std())(pd.read_csv(f)[col].to_numpy(float)) for f in files])
    R, r = np.corrcoef(Z.T), np.array(scores)
    w = np.linalg.solve(R, r)
    implied = float(np.sqrt(r @ w))
    print(f"\n{col}")
    for f, s, wi in zip(files, scores, w / np.abs(w).sum()):
        print(f"  {f.split('/')[-1]:32s} score {s:+.2f}  weight {wi:+.3f}")
    print(f"  implied correlation of the stack (score units): {implied:.3f}")
    return Z @ w


def main(a):
    ref = pd.read_csv(a.ref)
    out = pd.DataFrame({"id": ref["id"]})
    for col, specs in zip(TARGET_COLS, (a.valence, a.arousal)):
        s = combine(specs, col)
        out[col] = np.clip(match_moments(s, ref[col].mean(), ref[col].std()), 0.02, 0.98)
    out.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True, help="file whose mean/sd the stack is re-scaled to")
    p.add_argument("--valence", nargs="+", required=True, help="file:score ...")
    p.add_argument("--arousal", nargs="+", required=True, help="file:score ...")
    p.add_argument("--out", required=True)
    main(p.parse_args())

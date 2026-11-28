"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Step 2: blend two submissions with weights derived from their leaderboard scores.

If both files share the same mean/sd, CCC_k = rho_k * (common factor), so the scores are
proportional to the validities rho_k. With R = local correlation between the two files,
the best linear combination of the standardized predictions is  w ∝ R^{-1} r.
The blend is then re-scaled to the reference mean/sd (blending shrinks the spread).

Usage:
  python -m src.experiments.blend --a submissions/reference/youssef_sub01.csv --b submissions/candidates/var_V-D_A-C_matched.csv \
      --score-a 0.30 0.31 --score-b <V> <A>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import SUBMISSIONS_DIR, TARGET_COLS
from src.experiments.metrics import match_moments, optimal_blend


def main(a):
    A, B = pd.read_csv(a.a), pd.read_csv(a.b)
    assert (A["id"].to_numpy() == B["id"].to_numpy()).all()
    out = pd.DataFrame({"id": A["id"]})
    for j, col in enumerate(TARGET_COLS):
        za = (A[col] - A[col].mean()) / A[col].std()
        zb = (B[col] - B[col].mean()) / B[col].std()
        r12 = float(np.corrcoef(za, zb)[0, 1])
        r = np.array([a.score_a[j], a.score_b[j]])
        if a.equal:
            w = np.array([0.5, 0.5]); best = float(r.mean() * np.sqrt(2 / (1 + r12)))
        else:
            w, best = optimal_blend(r, np.array([[1, r12], [r12, 1]]))
        w = np.clip(w, 0, 1); w = w / w.sum()          # no negative weights (rounded scores are noisy)
        out[col] = match_moments(w[0] * za + w[1] * zb, A[col].mean(), A[col].std())
        print(f"{col}: corr(a,b)={r12:.3f} | scores a={r[0]} b={r[1]} | weights a={w[0]:.2f} b={w[1]:.2f} "
              f"| expected blended corr (in score units) ≈ {best:.3f}")
    path = Path(a.out) if a.out else SUBMISSIONS_DIR / "candidates" / "blend_step2.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--score-a", nargs=2, type=float, required=True, help="valence arousal")
    p.add_argument("--score-b", nargs=2, type=float, required=True, help="valence arousal")
    p.add_argument("--equal", action="store_true", help="force equal weights")
    p.add_argument("--out", default=None)
    main(p.parse_args())

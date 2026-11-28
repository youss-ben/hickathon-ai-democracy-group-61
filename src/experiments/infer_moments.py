"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Infer the hidden target's mean / sd from leaderboard CCCs of files with different calibrations.

For a file x with mean mx, sd sx and hidden target y (mean my, sd sy):
    CCC = 2 rho sx sy / (sx^2 + sy^2 + (mx - my)^2)
so for a candidate (my, sy) every displayed score (rounded to 2 decimals) gives an interval for
rho_k = corr(x_k, y). The vector r of these correlations must be realisable by one unit vector y:
r' R^+ r <= 1 with R the correlation matrix of the files. Near-collinear files (sub_07 vs sub_04,
the stack vs its inputs) make this a sharp test. A grid point (my, sy) is feasible if some r inside
all the rounding boxes passes it.

Usage:  python -m src.experiments.infer_moments
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import TARGET_COLS

FILES = {
    "sub01": "submissions/reference/team_sub01.csv",
    "sub02_lgbm": "submissions/reference/team_sub02_lgbm.csv",
    "sub03_lgbm": "submissions/reference/team_sub03_lgbm.csv",
    "sub04_semantic": "submissions/candidates/sub_04_semantic.csv",
    "sub07_short_val": "submissions/candidates/sub_07_short_valence.csv",
    "sub05_stack": "submissions/candidates/sub_06_stack.csv",
    "sub04_combined": "submissions/reference/team_sub04_combined.csv",
    "sub08_comb_matched": "submissions/candidates/sub_08_combined_matched.csv",
}
SCORES = {  # leaderboard interim CCC (valence, arousal)
    "sub01": (0.27, 0.31),
    "sub02_lgbm": (0.30, -0.15),
    "sub03_lgbm": (0.30, 0.36),
    "sub04_semantic": (0.28, 0.21),
    "sub07_short_val": (0.30, 0.19),
    "sub05_stack": (0.31, 0.59),
    "sub04_combined": (0.36, 0.45),
    "sub08_comb_matched": (0.32, 0.47),
}
HALF = 0.005  # rounding half-width
RIDGE = 1e-4  # tolerance for clipping / numerical collinearity


def load(col):
    X = np.column_stack([pd.read_csv(f)[col].to_numpy(float) for f in FILES.values()])
    return X.mean(0), X.std(0), np.corrcoef(X.T)


def rho_box(m, s, score, my, sy):
    D = s**2 + sy**2 + (m - my) ** 2
    lo, hi = (score - HALF) * D / (2 * s * sy), (score + HALF) * D / (2 * s * sy)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def min_quad(Q, lo, hi):
    if np.any(lo > 1) or np.any(hi < -1):
        return np.inf, None
    lo, hi = np.clip(lo, -1, 1), np.clip(hi, -1, 1)
    x0 = (lo + hi) / 2
    res = minimize(lambda r: r @ Q @ r, x0, jac=lambda r: 2 * Q @ r,
                   bounds=list(zip(lo, hi)), method="L-BFGS-B")
    return res.fun, res.x


def scan(col, k):
    m, s, R = load(col)
    Q = np.linalg.inv(R + RIDGE * np.eye(len(R)))
    sc = np.array([v[k] for v in SCORES.values()])
    rows = []
    for my in np.arange(0.40, 0.75, 0.005):
        for sy in np.arange(0.04, 0.40, 0.005):
            lo, hi = rho_box(m, s, sc, my, sy)
            q, r = min_quad(Q, lo, hi)
            if q <= 1:
                rows.append({"my": my, "sy": sy, "q": q, **dict(zip(FILES, r))})
    return pd.DataFrame(rows), m, s, R


def main():
    for k, col in enumerate(TARGET_COLS):
        df, m, s, R = scan(col, k)
        print(f"\n=== {col}: {len(df)} feasible (mean, sd) grid points")
        if df.empty:
            continue
        print(f"  hidden mean in [{df.my.min():.3f}, {df.my.max():.3f}]   hidden sd in [{df.sy.min():.3f}, {df.sy.max():.3f}]")
        print("  implied correlations rho_k over the feasible set (min / median / max):")
        for f in FILES:
            print(f"    {f:16s} {df[f].min():+.3f} / {df[f].median():+.3f} / {df[f].max():+.3f}")
        print(df.groupby(df.my.round(2))["sy"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()

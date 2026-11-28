"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Task 2 (Track 1): "Where Is Emotionality Rising? On which topics is emotionality
increasing, beyond what the topic alone explains?"

Computes:
  1. Multilingual theme tagging across the 10 parliamentary themes (FR/EN/IT).
  2. Shift-Share decomposition (Agenda / Composition shift vs. Within-Topic Escalation).
  3. Fixed-Effects OLS regression with Theme x Year interaction slopes (gamma_k + 95% CIs),
     controlling for parliament (source) and speech length (log_n_words).
  4. Residual "Excess Emotionality" (Y - Y_hat_topic_controls) by Theme x Year x Parliament.
  5. Exports clean JSON to web/data/trends.json for the interactive github.io dashboard.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.theme_tagger import load_theme_dictionary, tag_speeches
from src.config import DATE_COL, ROOT_DIR, SOURCE_COL, TARGET_COLS


def build_emotionality_outcome(df: pd.DataFrame, outcome_col: str | None = None) -> pd.Series:
    """
    Construct the emotionality index Y:
      - If valence & arousal targets exist: z(Arousal) - z(Valence) (high arousal + negativity)
      - Otherwise (proxy mode on sample_x_test): z(nrc_A_mean) - z(nrc_V_mean)
    """
    if outcome_col and outcome_col in df.columns:
        return df[outcome_col].astype(float)

    if set(TARGET_COLS).issubset(df.columns):
        v = df[TARGET_COLS[0]].astype(float)
        a = df[TARGET_COLS[1]].astype(float)
        print("[analysis] Using true/predicted Valence & Arousal targets -> z(Arousal) - z(Valence)")
    elif {"nrc_V_mean", "nrc_A_mean"}.issubset(df.columns):
        v = df["nrc_V_mean"].astype(float)
        a = df["nrc_A_mean"].astype(float)
        print("[analysis] Targets not present; using NRC proxy -> z(nrc_A_mean) - z(nrc_V_mean)")
    else:
        raise ValueError("Neither target columns nor NRC proxy columns found.")

    z_v = (v - v.mean()) / (v.std() + 1e-8)
    z_a = (a - a.mean()) / (a.std() + 1e-8)
    return (z_a - z_v).rename("emotionality_index")


def compute_shift_share(
    df: pd.DataFrame,
    theme_cols: list[str],
    early_range: tuple[int, int] = (2007, 2012),
    late_range: tuple[int, int] = (2019, 2026),
) -> dict:
    """Decompose total emotionality shift into Agenda Shift vs. Within-Topic Escalation."""
    early = df[(df["year"] >= early_range[0]) & (df["year"] <= early_range[1])]
    late = df[(df["year"] >= late_range[0]) & (df["year"] <= late_range[1])]

    # Assign each speech to its dominant theme (or 'other' if no theme hit)
    theme_hits = df[theme_cols]
    dom = theme_hits.idxmax(axis=1).where(theme_hits.sum(axis=1) > 0, "other")
    early_dom = dom.loc[early.index]
    late_dom = dom.loc[late.index]

    cats = theme_cols + ["other"]
    w0 = early_dom.value_counts(normalize=True).reindex(cats, fill_value=0.0)
    w1 = late_dom.value_counts(normalize=True).reindex(cats, fill_value=0.0)
    y0 = early.groupby(early_dom)["Y"].mean().reindex(cats, fill_value=early["Y"].mean())
    y1 = late.groupby(late_dom)["Y"].mean().reindex(cats, fill_value=late["Y"].mean())

    total_change = float(late["Y"].mean() - early["Y"].mean())
    # Symmetric Oaxaca-Blinder / Kitagawa decomposition
    agenda_shift = float(((w1 - w0) * 0.5 * (y0 + y1)).sum())
    within_topic = float((0.5 * (w0 + w1) * (y1 - y0)).sum())

    return {
        "early_period": list(early_range),
        "late_period": list(late_range),
        "n_early": int(len(early)),
        "n_late": int(len(late)),
        "total_change": round(total_change, 5),
        "agenda_shift_effect": round(agenda_shift, 5),
        "within_topic_escalation": round(within_topic, 5),
        "within_topic_share_pct": round(100.0 * within_topic / (abs(total_change) + 1e-8), 1),
    }


def _fit_ols_hc1(X_df: pd.DataFrame, y: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, np.ndarray]:
    """Fast OLS with HC1 heteroskedasticity-robust SEs using pure NumPy + SciPy."""
    X = np.column_stack([np.ones(len(X_df), dtype=np.float64), X_df.values.astype(np.float64)])
    col_names = ["const"] + list(X_df.columns)
    yv = y.values.astype(np.float64)

    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ yv)
    fitted = X @ beta
    resid = yv - fitted

    # HC1 robust covariance: (n / (n - k)) * (X'X)^-1 (X' diag(e^2) X) (X'X)^-1
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov = (n / max(n - k, 1)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    z = beta / se
    pvals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))

    return (
        pd.Series(beta, index=col_names),
        pd.Series(se, index=col_names),
        pd.Series(pvals, index=col_names),
        fitted,
    )


def fit_fixed_effects_slopes(
    df: pd.DataFrame,
    theme_cols: list[str],
    theme_labels: dict[str, str],
) -> tuple[list[dict], pd.Series]:
    """
    Fit OLS with parliament fixed effects + speech length + Theme_k + Year + (Theme_k x Year).
    Also computes topic-only baseline residuals r_i = Y_i - Y_hat(topic + controls).
    """
    t_centered = (df["year"] - df["year"].mean()) / 10.0  # per-decade slope for readability
    X_base = pd.get_dummies(df[SOURCE_COL].astype(str), prefix="parl", drop_first=True, dtype=float)
    if "log_n_words" in df.columns:
        X_base["log_n_words"] = df["log_n_words"].astype(float)

    theme_bin = (df[theme_cols] > 0).astype(float)
    X_topic_only = pd.concat([X_base, theme_bin], axis=1)
    _, _, _, fitted_topic_only = _fit_ols_hc1(X_topic_only, df["Y"])
    excess_residual = pd.Series(df["Y"].values - fitted_topic_only, index=df.index, name="excess_emotionality")

    # Full interaction model: add Year + Theme_k x Year
    interactions = theme_bin.mul(t_centered, axis=0)
    interactions.columns = [f"{c}_x_decade" for c in theme_cols]
    X_full = pd.concat([X_base, theme_bin, pd.Series(t_centered, name="decade"), interactions], axis=1)
    params, bse, pvalues, _ = _fit_ols_hc1(X_full, df["Y"])

    results = []
    for c in theme_cols:
        inter_col = f"{c}_x_decade"
        coef = float(params[inter_col])
        se = float(bse[inter_col])
        pval = float(pvalues[inter_col])
        base_charge = float(params[c])
        results.append({
            "theme_col": c,
            "theme_name": theme_labels.get(c, c),
            "baseline_topic_charge": round(base_charge, 4),
            "excess_slope_per_decade": round(coef, 4),
            "ci_low": round(coef - 1.96 * se, 4),
            "ci_high": round(coef + 1.96 * se, 4),
            "p_value": round(pval, 6),
            "significant_05": bool(pval < 0.05),
            "n_speeches": int((df[c] > 0).sum()),
        })

    results.sort(key=lambda r: r["excess_slope_per_decade"], reverse=True)
    return results, excess_residual


def run_analysis(
    input_path: Path,
    dict_path: Path,
    out_json: Path,
    exclude_polysemous: bool = True,
) -> dict:
    print(f"[analysis] Loading {input_path} ...")
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    df["year"] = pd.to_datetime(df[DATE_COL], errors="coerce").dt.year
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)
    df["Y"] = build_emotionality_outcome(df)

    print("[analysis] Tagging 10 parliamentary themes ...")
    themes_dict = load_theme_dictionary(dict_path)
    theme_labels = {f"theme_{k[:2]}": k for k in themes_dict.keys()}
    tags = tag_speeches(df, dict_path, exclude_polysemous=exclude_polysemous)
    theme_cols = list(tags.columns)
    df = pd.concat([df, tags], axis=1)

    print("[analysis] Computing Shift-Share decomposition ...")
    shift_share = compute_shift_share(df, theme_cols)

    print("[analysis] Fitting Fixed-Effects interaction slopes ...")
    slopes, excess_residual = fit_fixed_effects_slopes(df, theme_cols, theme_labels)
    df["excess_emotionality"] = excess_residual

    # Aggregate Theme x Year excess emotionality for heatmap
    heatmap_rows = []
    for c in theme_cols:
        sub = df[df[c] > 0]
        grp = sub.groupby("year")["excess_emotionality"].agg(["mean", "count"]).reset_index()
        grp = grp[grp["count"] >= 5]
        for _, row in grp.iterrows():
            heatmap_rows.append({
                "theme": theme_labels[c],
                "year": int(row["year"]),
                "excess_emotionality": round(float(row["mean"]), 4),
                "n": int(row["count"]),
            })

    # Parliament timeline
    parl_rows = []
    pgrp = df.groupby([SOURCE_COL, "year"])["Y"].agg(["mean", "count"]).reset_index()
    pgrp = pgrp[pgrp["count"] >= 10]
    for _, row in pgrp.iterrows():
        parl_rows.append({
            "parliament": str(row[SOURCE_COL]),
            "year": int(row["year"]),
            "emotionality": round(float(row["mean"]), 4),
            "n": int(row["count"]),
        })

    payload = {
        "n_speeches": int(len(df)),
        "exclude_polysemous": exclude_polysemous,
        "shift_share": shift_share,
        "theme_slopes": slopes,
        "heatmap": heatmap_rows,
        "parliament_timeline": parl_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[analysis] Saved dashboard JSON -> {out_json}")
    print("\nTop escalating themes (excess slope per decade, beyond topic baseline):")
    for r in slopes[:5]:
        sig = "*" if r["significant_05"] else " "
        print(f"  {sig} {r['theme_name']:32s} | slope={r['excess_slope_per_decade']:+.4f} (p={r['p_value']:.4f}, n={r['n_speeches']})")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 2 Track 1 emotionality trend analysis.")
    parser.add_argument("--input", required=True, help="CSV/Parquet with speeches (+ targets or proxies).")
    parser.add_argument("--dict", required=True, help="Path to dictionnaire_thematiques_parlement.xlsx")
    parser.add_argument("--out", default=str(ROOT_DIR / "web" / "data" / "trends.json"), help="Output JSON path")
    parser.add_argument("--include-polysemous", action="store_true", help="Include polysemous dictionary terms")
    args = parser.parse_args()

    run_analysis(
        input_path=Path(args.input),
        dict_path=Path(args.dict),
        out_json=Path(args.out),
        exclude_polysemous=not args.include_polysemous,
    )


if __name__ == "__main__":
    main()

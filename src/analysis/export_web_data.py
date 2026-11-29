"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Export rich per-parliament (Assemblée, Sénat, UK Commons, US Congress, Italia)
and per-theme (10 parliamentary themes) analytics + live browser model weights
to web/data/ for Deliverable 3 (Interactive Web Platform).
"""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.analysis.emotionality_trends import compute_shift_share, fit_fixed_effects_slopes
from src.analysis.theme_tagger import load_theme_dictionary, tag_speeches
from src.config import DATA_DIR, DATE_COL, MODELS_DIR, ROOT_DIR, SOURCE_COL, TEXT_COL
from src.modeling.train import transform_unsupervised_va

PARL_META = {
    "assemblee": {"label": "Assemblée Nationale", "country": "France", "flag": "🇫🇷", "lang": "fr"},
    "senat": {"label": "Sénat", "country": "France", "flag": "🇫🇷", "lang": "fr"},
    "uk_commons": {"label": "House of Commons", "country": "United Kingdom", "flag": "🇬🇧", "lang": "en"},
    "us_congress": {"label": "US Congress", "country": "United States", "flag": "🇺🇸", "lang": "en"},
    "italia": {"label": "Parlamento Italiano", "country": "Italy", "flag": "🇮🇹", "lang": "it"},
}


def compute_aggressivity(df: pd.DataFrame) -> np.ndarray:
    """
    Construct a 0-100 Aggressivity / Hostility index from non-pretrained linguistic
    and emotionality signals: negative high-arousal words, extreme negative words,
    confrontation framing, and exclamations.
    """
    def z01(series: pd.Series) -> np.ndarray:
        x = pd.to_numeric(series, errors="coerce").fillna(0.0).values.astype(float)
        p95 = np.percentile(x, 95)
        return np.clip(x / (p95 + 1e-8), 0.0, 1.5)

    score = (
        0.35 * z01(df["ctx_negative_high_arousal_fraction"])
        + 0.25 * z01(df["ctx_extreme_negative_fraction"])
        + 0.20 * z01(df["en_confrontation_density"])
        + 0.20 * z01(np.log1p(np.maximum(df["exclamation_density"].fillna(0.0), 0.0)))
    )
    return np.clip(score * 66.7, 0.0, 100.0)


def build_parliament_section(
    sub: pd.DataFrame,
    theme_cols: list[str],
    theme_labels: dict[str, str],
) -> dict:
    """Compute per-theme rankings, timeline, heatmap, shift-share, and sample quotes."""
    # Per-theme metrics
    themes_out = []
    for c in theme_cols:
        m = sub[c] > 0
        n_hits = int(m.sum())
        if n_hits < 10:
            continue
        tdf = sub.loc[m]
        # Simple per-decade slope for this parliament x theme
        yr = tdf["year"].values.astype(float)
        if np.std(yr) > 0.5 and n_hits >= 30:
            decade = (yr - yr.mean()) / 10.0
            agg_slope = float(np.cov(decade, tdf["aggressivity"].values)[0, 1] / (np.var(decade) + 1e-8))
            emo_slope = float(np.cov(decade, tdf["Y"].values)[0, 1] / (np.var(decade) + 1e-8))
        else:
            agg_slope, emo_slope = 0.0, 0.0

        # Pick 1 high-aggressivity and 1 high-positivity real speech snippet (>= 15 words)
        substantive = tdf[tdf["approx_words"] >= 15]
        if len(substantive) == 0:
            substantive = tdf
        top_agg_row = substantive.loc[substantive["aggressivity"].idxmax()]
        top_pos_row = substantive.loc[substantive["valence"].idxmax()]

        themes_out.append({
            "theme_col": c,
            "theme_name": theme_labels[c],
            "n_speeches": n_hits,
            "share_pct": round(100.0 * n_hits / max(len(sub), 1), 2),
            "aggressivity": round(float(tdf["aggressivity"].mean()), 2),
            "valence": round(float(tdf["valence"].mean()), 4),
            "arousal": round(float(tdf["arousal"].mean()), 4),
            "emotionality": round(float(tdf["Y"].mean()), 4),
            "agg_slope_decade": round(agg_slope, 2),
            "emo_slope_decade": round(emo_slope, 4),
            "quote_aggressive": {
                "year": int(top_agg_row["year"]),
                "aggressivity": round(float(top_agg_row["aggressivity"]), 1),
                "valence": round(float(top_agg_row["valence"]), 3),
                "arousal": round(float(top_agg_row["arousal"]), 3),
                "text": str(top_agg_row[TEXT_COL])[:260].replace("\n", " "),
            },
            "quote_positive": {
                "year": int(top_pos_row["year"]),
                "aggressivity": round(float(top_pos_row["aggressivity"]), 1),
                "valence": round(float(top_pos_row["valence"]), 3),
                "arousal": round(float(top_pos_row["arousal"]), 3),
                "text": str(top_pos_row[TEXT_COL])[:260].replace("\n", " "),
            },
        })

    themes_out.sort(key=lambda r: r["aggressivity"], reverse=True)

    # Yearly timeline (1995-2025)
    yr_grp = (
        sub[sub["year"].between(1995, 2025)]
        .groupby("year")
        .agg(
            n=("Y", "count"),
            aggressivity=("aggressivity", "mean"),
            valence=("valence", "mean"),
            arousal=("arousal", "mean"),
            emotionality=("Y", "mean"),
        )
        .reset_index()
    )
    yr_grp = yr_grp[yr_grp["n"] >= 20]
    timeline = [
        {
            "year": int(r["year"]),
            "n": int(r["n"]),
            "aggressivity": round(float(r["aggressivity"]), 2),
            "valence": round(float(r["valence"]), 4),
            "arousal": round(float(r["arousal"]), 4),
            "emotionality": round(float(r["emotionality"]), 4),
        }
        for _, r in yr_grp.iterrows()
    ]

    # Theme x Year aggressivity heatmap (2006-2025)
    hm_rows = []
    for c in theme_cols:
        tsub = sub[(sub[c] > 0) & sub["year"].between(2006, 2025)]
        g = tsub.groupby("year")["aggressivity"].agg(["mean", "count"]).reset_index()
        g = g[g["count"] >= 8]
        for _, r in g.iterrows():
            hm_rows.append({
                "theme": theme_labels[c],
                "year": int(r["year"]),
                "aggressivity": round(float(r["mean"]), 2),
                "n": int(r["count"]),
            })

    # Shift-share (2007-2012 vs 2019-2025, fallback for Italy 2006-2011 vs 2017-2022)
    if sub["year"].max() <= 2022:
        ss = compute_shift_share(sub, theme_cols, early_range=(2006, 2011), late_range=(2017, 2022))
    else:
        ss = compute_shift_share(sub, theme_cols, early_range=(2007, 2012), late_range=(2019, 2025))

    return {
        "n_speeches": int(len(sub)),
        "year_min": int(sub["year"].min()),
        "year_max": int(sub["year"].max()),
        "mean_aggressivity": round(float(sub["aggressivity"].mean()), 2),
        "mean_valence": round(float(sub["valence"].mean()), 4),
        "mean_arousal": round(float(sub["arousal"].mean()), 4),
        "themes": themes_out,
        "timeline": timeline,
        "heatmap": hm_rows,
        "shift_share": ss,
    }


def export_live_browser_model(models_dir: Path, dict_path: Path, out_path: Path) -> None:
    """Export top learned Word + Char TF-IDF Ridge weights, exact CCC calibrators & 10-theme keywords."""
    bundle_path = models_dir / "tfidf_ridge.joblib"
    meta_path = models_dir / "metadata.json"
    if not bundle_path.exists():
        print(f"[warn] {bundle_path} not found, skipping live model export.")
        return

    bundle = joblib.load(bundle_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    word_vec = bundle["word_vec"]
    char_vec = bundle["char_vec"]
    ridge = bundle["ridge"]

    n_word = len(word_vec.vocabulary_)
    coef_v_w = ridge.coef_[0, :n_word]
    coef_a_w = ridge.coef_[1, :n_word]
    inv_word = {idx: tok for tok, idx in word_vec.vocabulary_.items()}

    # Top 12,000 word/bigram tokens by combined magnitude (finer vocabulary coverage)
    imp_w = np.abs(coef_v_w) + np.abs(coef_a_w)
    top_w = np.argsort(imp_w)[-12000:]
    idf_w = word_vec.idf_
    vocab_word = {
        inv_word[int(idx)]: [round(float(idf_w[idx]), 3), round(float(coef_v_w[idx]), 5), round(float(coef_a_w[idx]), 5)]
        for idx in top_w
    }

    # Top 6,000 char_wb (3-5 gram) tokens so FR/EN/IT morphology & roots are captured finely
    coef_v_c = ridge.coef_[0, n_word:]
    coef_a_c = ridge.coef_[1, n_word:]
    inv_char = {idx: tok for tok, idx in char_vec.vocabulary_.items()}
    imp_c = np.abs(coef_v_c) + np.abs(coef_a_c)
    top_c = np.argsort(imp_c)[-6000:]
    idf_c = char_vec.idf_
    vocab_char = {
        inv_char[int(idx)]: [round(float(idf_c[idx]), 3), round(float(coef_v_c[idx]), 5), round(float(coef_a_c[idx]), 5)]
        for idx in top_c
    }

    # Export clean FR/EN/IT theme keywords for instant browser theme tagging
    themes_dict = load_theme_dictionary(dict_path)
    theme_keywords = {}
    for theme_name, lang_map in themes_dict.items():
        kws = set()
        for lang, entries in lang_map.items():
            for term, is_poly in entries:
                if not is_poly and len(term) >= 3:
                    kws.add(term)
        theme_keywords[theme_name] = sorted(kws)

    calibrators = meta.get("calibrators", {})
    payload = {
        "model_name": f"Task 1 v4 TF-IDF (Word+Char) + Ridge + Lin's CCC Calibration",
        "intercept_v": round(float(ridge.intercept_[0]), 5),
        "intercept_a": round(float(ridge.intercept_[1]), 5),
        "cal_v": calibrators.get("valence_chunks_weighted_mean", {"scale": 1.0, "bias": 0.0, "clip_min": 0.02, "clip_max": 0.98}),
        "cal_a": calibrators.get("arousal_chunks_weighted_mean", {"scale": 1.0, "bias": 0.0, "clip_min": 0.02, "clip_max": 0.98}),
        "vocab": vocab_word,
        "char_vocab": vocab_char,
        "themes": theme_keywords,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        f"[export] Saved calibrated live model ({len(vocab_word)} word + {len(vocab_char)} char tokens) "
        f"-> {out_path} ({out_path.stat().st_size/1e3:.1f} KB)"
    )


def main() -> None:
    t0 = time.time()
    dict_path = DATA_DIR / "dictionnaire_thematiques_parlement.xlsx"
    models_dir = MODELS_DIR / "lgbm_v4"
    if not (models_dir / "unsupervised_va.joblib").exists():
        models_dir = MODELS_DIR / "lgbm_v3"

    use_cols = [
        TEXT_COL, DATE_COL, "log_n_words", "nrc_word_coverage",
        "nrc_V_mean", "nrc_A_mean", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040",
        "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
        "ctx_negative_high_arousal_fraction", "ctx_high_arousal_fraction",
        "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
        "native_positive_frame_density", "native_negative_frame_density",
        "en_positive_frame_density", "en_negative_frame_density",
        "en_thanks_density", "en_cooperation_density", "en_confrontation_density",
        "exclamation_density", "repeated_punctuation_density",
    ]

    print("[export] Loading x_train_final.parquet & x_Italia.parquet ...")
    df_main = pd.read_parquet(DATA_DIR / "x_train_final.parquet", columns=use_cols + [SOURCE_COL])
    df_it = pd.read_parquet(DATA_DIR / "x_Italia.parquet", columns=use_cols)
    df_it[SOURCE_COL] = "italia"
    df_all = pd.concat([df_main, df_it], ignore_index=True)

    df_all["year"] = pd.to_datetime(df_all[DATE_COL], errors="coerce").dt.year
    df_all = df_all.dropna(subset=["year"]).copy()
    df_all["year"] = df_all["year"].astype(int)
    df_all["approx_words"] = np.expm1(df_all["log_n_words"].fillna(0.0))

    # Stratified sample: 25,000 speeches per parliament = 125,000 speeches total
    parts = [
        g.sample(min(len(g), 25_000), random_state=42)
        for _, g in df_all.groupby(SOURCE_COL, sort=False)
    ]
    df = pd.concat(parts, ignore_index=True)

    # Score Valence & Arousal using our saved Task 1 v4 constructor
    va_bundle = joblib.load(models_dir / "unsupervised_va.joblib")
    va_scores = transform_unsupervised_va(df, va_bundle)
    df["valence"] = va_scores[:, 0]
    df["arousal"] = va_scores[:, 1]
    z_v = (df["valence"] - df["valence"].mean()) / (df["valence"].std() + 1e-8)
    z_a = (df["arousal"] - df["arousal"].mean()) / (df["arousal"].std() + 1e-8)
    df["Y"] = (z_a - z_v).astype(float)
    df["aggressivity"] = compute_aggressivity(df)

    print("[export] Tagging 10 parliamentary themes (FR / EN / IT) ...")
    themes_dict = load_theme_dictionary(dict_path)
    theme_labels = {f"theme_{k[:2]}": k for k in themes_dict.keys()}
    tags = tag_speeches(df, dict_path, exclude_polysemous=True)
    theme_cols = list(tags.columns)
    df = pd.concat([df, tags], axis=1)

    print("[export] Computing global Fixed-Effects OLS slopes (controlling for parliament & length) ...")
    fe_slopes, _ = fit_fixed_effects_slopes(df, theme_cols, theme_labels)

    parliaments_out = {
        "all": {
            "label": "All 5 Parliaments",
            "country": "FR · UK · US · IT",
            "flag": "🌍",
            "lang": "multi",
            **build_parliament_section(df, theme_cols, theme_labels),
        }
    }
    for src, meta in PARL_META.items():
        sub = df[df[SOURCE_COL] == src].copy()
        print(f"[export] Aggregating {src} ({len(sub):,} speeches) ...")
        parliaments_out[src] = {
            **meta,
            **build_parliament_section(sub, theme_cols, theme_labels),
        }

    # Cross-parliament comparison summary
    cross_parl = [
        {
            "id": src,
            "label": meta["label"],
            "flag": meta["flag"],
            "aggressivity": parliaments_out[src]["mean_aggressivity"],
            "valence": parliaments_out[src]["mean_valence"],
            "arousal": parliaments_out[src]["mean_arousal"],
            "top_aggressive_theme": parliaments_out[src]["themes"][0]["theme_name"] if parliaments_out[src]["themes"] else "",
            "top_aggressive_score": parliaments_out[src]["themes"][0]["aggressivity"] if parliaments_out[src]["themes"] else 0,
        }
        for src, meta in PARL_META.items()
    ]

    web_data_dir = ROOT_DIR / "web" / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    out_dash = web_data_dir / "dashboard_data.json"
    dashboard_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "total_speeches_analyzed": int(len(df)),
        "fixed_effects_slopes": fe_slopes,
        "cross_parliament": cross_parl,
        "parliaments": parliaments_out,
    }
    out_dash.write_text(json.dumps(dashboard_payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[export] Saved dashboard data -> {out_dash} ({out_dash.stat().st_size/1e3:.1f} KB) in {time.time()-t0:.1f}s")

    export_live_browser_model(models_dir, dict_path, web_data_dir / "live_model.json")


if __name__ == "__main__":
    main()

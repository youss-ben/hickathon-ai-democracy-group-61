"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Build web/data/word_index.json: a fast, searchable multilingual (FR/EN/IT)
concept & word index from real parliamentary speeches across all 5 parliaments
(Assemblée, Sénat, UK Commons, US Congress, Italia).

For every policy term in dictionnaire_thematiques_parlement.xlsx (plus popular
debate terms), computes per-parliament usage count, Aggressivity (0-100),
Intensity/Arousal (0-100), Positivity/Valence (0-100), temporal trend, and
real speech excerpts.
"""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import openpyxl
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.analysis.export_web_data import PARL_META, compute_aggressivity
from src.config import DATA_DIR, DATE_COL, MODELS_DIR, ROOT_DIR, SOURCE_COL, TEXT_COL
from src.modeling.train import transform_unsupervised_va

# Built-in plain-French definitions for top debate words (instant offline fallback;
# unknown words also query Wikipedia REST API directly in the browser)
BUILTIN_DEFS_FR = {
    "inflation": "Hausse générale et durable des prix des biens et services, qui réduit le pouvoir d'achat des ménages.",
    "chômage": "Situation des personnes en âge de travailler qui sont sans emploi et en recherche active d'un poste.",
    "croissance": "Augmentation de la richesse produite par un pays (mesurée par le PIB) sur une période donnée.",
    "retraite": "Système permettant aux travailleurs de percevoir un revenu (pension) lorsqu'ils cessent leur activité professionnelle.",
    "immigration": "Entrée et installation dans un pays de personnes nées à l'étranger, encadrée par les lois sur le séjour et l'asile.",
    "asile": "Protection accordée par un État à une personne étrangère persécutée ou menacée dans son pays d'origine.",
    "dette": "Ensemble des sommes empruntées par l'État et les administrations publiques pour financer leurs dépenses.",
    "déficit": "Situation dans laquelle les dépenses publiques d'une année dépassent les recettes (impôts et taxes).",
    "budget": "Loi votée chaque année par le Parlement qui fixe les recettes et les dépenses de l'État.",
    "climat": "Ensemble des conditions météorologiques moyennes ; en débat public, désigne la lutte contre le réchauffement climatique.",
    "énergie": "Production et distribution d'électricité, de gaz ou de carburants (nucléaire, renouvelables, fossiles).",
    "santé": "Système de soins, hôpitaux publics, assurance maladie et politiques de prévention sanitaire.",
    "hôpital": "Établissement de soins publics ou privés au cœur des débats sur les moyens médicaux et les urgences.",
    "europe": "Union européenne, ses institutions (Commission, Parlement européen) et le partage de souveraineté entre États membres.",
    "souveraineté": "Capacité d'un État à décider librement de ses lois, de son économie et de sa politique sans dépendance extérieure.",
    "démocratie": "Régime politique dans lequel le pouvoir appartient aux citoyens, exercé via des représentants élus et l'État de droit.",
    "constitution": "Texte juridique suprême qui définit l'organisation des pouvoirs publics et les droits fondamentaux des citoyens.",
    "défense": "Politique militaire, armées et protection du territoire national face aux menaces extérieures.",
    "sécurité": "Protection des personnes et des biens, police, justice et lutte contre la délinquance ou le terrorisme.",
    "numérique": "Technologies digitales, réseaux, plateformes en ligne et transformation numérique de la société et de l'État.",
    "intelligence artificielle": "Systèmes informatiques capables d'analyser des données, d'apprendre et d'automatiser des tâches cognitives.",
    "emploi": "Activité professionnelle rémunérée ; cœur des politiques économiques visant à créer des postes et réduire le chômage.",
    "pouvoir d'achat": "Quantité de biens et de services qu'un ménage peut acheter avec son revenu disponible.",
    "impôt": "Prélèvement obligatoire perçu par l'État ou les collectivités pour financer les services publics.",
}


EXTRA_POPULAR_CONCEPTS = [
    ("démocratie", "democracy", "democrazia", "08 Institutions & démocratie"),
    ("inflation", "inflation", "inflazione", "01 Économie & emploi"),
    ("sécurité", "security", "sicurezza", "09 International & défense"),
    ("nucléaire", "nuclear", "nucleare", "06 Climat & énergie"),
    ("grève", "strike", "sciopero", "03 Retraites & social"),
    ("guerre", "war", "guerra", "09 International & défense"),
    ("paix", "peace", "pace", "09 International & défense"),
    ("liberté", "freedom", "libertà", "08 Institutions & démocratie"),
    ("justice", "justice", "giustizia", "08 Institutions & démocratie"),
    ("éducation", "education", "istruzione", "03 Retraites & social"),
    ("police", "police", "polizia", "09 International & défense"),
    ("logement", "housing", "casa", "03 Retraites & social"),
    ("impôt", "tax", "tassa", "02 Finances publiques"),
    ("dette", "debt", "debito", "02 Finances publiques"),
    ("déficit", "deficit", "deficit", "02 Finances publiques"),
    ("hôpital", "hospital", "ospedale", "07 Santé & crise sanitaire"),
    ("europe", "europe", "europa", "05 Europe & souveraineté"),
]


def load_multilingual_concepts(xlsx_path: Path) -> list[dict]:
    """Load all (FR, EN, IT) concept rows from dictionnaire_thematiques_parlement.xlsx + popular debate words."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    concepts = []
    seen_fr = set()
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        for row in ws.iter_rows(min_row=3, values_only=True):
            if row[0] is None:
                continue
            fr = str(row[1]).strip() if len(row) > 1 and row[1] else ""
            en = str(row[2]).strip() if len(row) > 2 and row[2] else ""
            it = str(row[3]).strip() if len(row) > 3 and row[3] else ""
            is_poly = str(row[5]).strip().lower() == "oui" if len(row) > 5 and row[5] else False
            if not fr or fr.lower() in seen_fr:
                continue
            seen_fr.add(fr.lower())
            concepts.append({
                "id": fr.lower(),
                "label_fr": fr,
                "label_en": en,
                "label_it": it,
                "theme": sheet_name,
                "is_polysemous": is_poly,
            })
    for fr, en, it, theme in EXTRA_POPULAR_CONCEPTS:
        if fr.lower() not in seen_fr:
            seen_fr.add(fr.lower())
            concepts.append({
                "id": fr.lower(),
                "label_fr": fr,
                "label_en": en,
                "label_it": it,
                "theme": theme,
                "is_polysemous": False,
            })
    return concepts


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

    print("[word_index] Loading 5 parliaments (25,000 stratified speeches each = 125,000 total) ...")
    df_main = pd.read_parquet(DATA_DIR / "x_train_final.parquet", columns=use_cols + [SOURCE_COL])
    df_it = pd.read_parquet(DATA_DIR / "x_Italia.parquet", columns=use_cols)
    df_it[SOURCE_COL] = "italia"
    df_all = pd.concat([df_main, df_it], ignore_index=True)
    df_all["year"] = pd.to_datetime(df_all[DATE_COL], errors="coerce").dt.year
    df_all = df_all.dropna(subset=["year"]).copy()
    df_all["year"] = df_all["year"].astype(int)
    df_all["approx_words"] = np.expm1(df_all["log_n_words"].fillna(0.0))

    parts = [
        g.sample(min(len(g), 25_000), random_state=42)
        for _, g in df_all.groupby(SOURCE_COL, sort=False)
    ]
    df = pd.concat(parts, ignore_index=True)

    va_bundle = joblib.load(models_dir / "unsupervised_va.joblib")
    va_scores = transform_unsupervised_va(df, va_bundle)
    df["valence"] = va_scores[:, 0] * 100.0
    df["arousal"] = va_scores[:, 1] * 100.0
    df["aggressivity"] = compute_aggressivity(df)
    df["text_lower"] = df[TEXT_COL].fillna("").astype(str).str.lower()

    # Build fast sparse document-term matrix per parliament using CountVectorizer(vocabulary=...)
    parl_dfs = {src: df[df[SOURCE_COL] == src].reset_index(drop=True) for src in PARL_META.keys()}
    parl_lang = {src: meta["lang"] for src, meta in PARL_META.items()}

    concepts = load_multilingual_concepts(dict_path)
    print(f"[word_index] Fast-indexing {len(concepts)} multilingual concepts with CountVectorizer ...")

    vocab_by_lang = {"fr": set(), "en": set(), "it": set()}
    for c in concepts:
        if c["label_fr"]: vocab_by_lang["fr"].add(c["label_fr"].lower())
        if c["label_en"]: vocab_by_lang["en"].add(c["label_en"].lower())
        if c["label_it"]: vocab_by_lang["it"].add(c["label_it"].lower())

    parl_dtm = {}
    parl_vmap = {}
    for src, pdf in parl_dfs.items():
        lang = parl_lang[src]
        vlist = sorted(t for t in vocab_by_lang[lang] if len(t) >= 2)
        vec = CountVectorizer(
            vocabulary=vlist,
            ngram_range=(1, 4),
            lowercase=True,
            binary=True,
            token_pattern=r"(?u)\b\w[\w'-]*\b",
        )
        parl_dtm[src] = vec.transform(pdf["text_lower"]).tocsc()
        parl_vmap[src] = {t: idx for idx, t in enumerate(vlist)}

    # Global baseline averages for comparison
    baseline = {
        "aggressivity": round(float(df["aggressivity"].mean()), 1),
        "arousal": round(float(df["arousal"].mean()), 1),
        "valence": round(float(df["valence"].mean()), 1),
    }

    entries = []
    for c in concepts:
        term_by_lang = {
            "fr": c["label_fr"].lower(),
            "en": c["label_en"].lower(),
            "it": c["label_it"].lower(),
        }
        per_parl = {}
        total_hits = 0
        all_agg, all_aro, all_val = [], [], []
        best_quote_agg = None
        best_quote_pos = None

        for src, pdf in parl_dfs.items():
            term = term_by_lang.get(parl_lang[src], "")
            col_idx = parl_vmap[src].get(term)
            if col_idx is None:
                continue
            row_ids = parl_dtm[src].getcol(col_idx).nonzero()[0]
            n = int(len(row_ids))
            if n < 1:
                continue
            sub = pdf.iloc[row_ids]
            total_hits += n
            all_agg.append(sub["aggressivity"].values)
            all_aro.append(sub["arousal"].values)
            all_val.append(sub["valence"].values)

            # Temporal split (before 2016 vs 2016+)
            early = sub[sub["year"] < 2016]
            late = sub[sub["year"] >= 2016]
            per_parl[src] = {
                "n": n,
                "pct": round(100.0 * n / len(pdf), 2),
                "aggressivity": round(float(sub["aggressivity"].mean()), 1),
                "arousal": round(float(sub["arousal"].mean()), 1),
                "valence": round(float(sub["valence"].mean()), 1),
                "agg_early": round(float(early["aggressivity"].mean()), 1) if len(early) >= 3 else None,
                "agg_late": round(float(late["aggressivity"].mean()), 1) if len(late) >= 3 else None,
            }

            substantive = sub[(sub["approx_words"] >= 25) & (sub["approx_words"] <= 180)]
            if len(substantive) == 0:
                substantive = sub[sub["approx_words"] >= 15]
            if len(substantive) > 0:
                # Pick a clean 95th-percentile aggressive speech (avoids noisy extreme outliers)
                agg_q95 = substantive["aggressivity"].quantile(0.95)
                r_agg = substantive.iloc[(substantive["aggressivity"] - agg_q95).abs().argsort()[:1]].iloc[0]
                if best_quote_agg is None or r_agg["aggressivity"] > best_quote_agg["aggressivity"]:
                    best_quote_agg = {
                        "parliament": PARL_META[src]["flag"] + " " + PARL_META[src]["label"],
                        "year": int(r_agg["year"]),
                        "aggressivity": round(float(r_agg["aggressivity"]), 1),
                        "arousal": round(float(r_agg["arousal"]), 1),
                        "valence": round(float(r_agg["valence"]), 1),
                        "text": str(r_agg[TEXT_COL])[:260].replace("\n", " "),
                    }
                # Pick a genuinely calm & constructive speech (low aggressivity + high positivity)
                calm_pool = substantive[substantive["aggressivity"] <= 8.0]
                if len(calm_pool) == 0:
                    calm_pool = substantive
                val_q92 = calm_pool["valence"].quantile(0.92)
                r_pos = calm_pool.iloc[(calm_pool["valence"] - val_q92).abs().argsort()[:1]].iloc[0]
                if best_quote_pos is None or r_pos["valence"] > best_quote_pos["valence"]:
                    best_quote_pos = {
                        "parliament": PARL_META[src]["flag"] + " " + PARL_META[src]["label"],
                        "year": int(r_pos["year"]),
                        "aggressivity": round(float(r_pos["aggressivity"]), 1),
                        "arousal": round(float(r_pos["arousal"]), 1),
                        "valence": round(float(r_pos["valence"]), 1),
                        "text": str(r_pos[TEXT_COL])[:260].replace("\n", " "),
                    }

        if total_hits < 3:
            continue

        agg_vec = np.concatenate(all_agg)
        aro_vec = np.concatenate(all_aro)
        val_vec = np.concatenate(all_val)
        entries.append({
            "id": c["id"],
            "fr": c["label_fr"],
            "en": c["label_en"],
            "it": c["label_it"],
            "theme": c["theme"],
            "definition": BUILTIN_DEFS_FR.get(c["id"], ""),
            "total_hits": total_hits,
            "aggressivity": round(float(agg_vec.mean()), 1),
            "arousal": round(float(aro_vec.mean()), 1),
            "valence": round(float(val_vec.mean()), 1),
            "parliaments": per_parl,
            "quote_agg": best_quote_agg,
            "quote_pos": best_quote_pos,
        })

    entries.sort(key=lambda e: e["total_hits"], reverse=True)
    out_path = ROOT_DIR / "web" / "data" / "word_index.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_speeches_indexed": int(len(df)),
        "baseline": baseline,
        "words": entries,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[word_index] Indexed {len(entries)} concepts -> {out_path} ({out_path.stat().st_size/1e3:.1f} KB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Run all local experiments:  python -m src.experiments.run
Re-match submission files to a reference file's moments (e.g. the teammate's submitted CSV):
    python -m src.experiments.run --match-reference path/to/submitted.csv

Outputs
  data/cache/experiments/   cached markers + standardized candidate predictions (gitignored)
  submissions/candidates/   valid submission CSVs + diagnostics.json  (not uploaded automatically)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew

from src.config import DATA_DIR, SUBMISSIONS_DIR, TARGET_COLS
from src.experiments.metrics import (equal_validity_gain, known_groups_auc, match_moments,
                                     text_markers)
from src.experiments.proxies import PROXY_FEATURES, TheoryProxy, lexicon_baseline, reliability
from src.experiments.student import GLOVE_COLS, SemanticStudent, tune_alpha

CACHE = DATA_DIR / "cache" / "experiments"
OUT = SUBMISSIONS_DIR / "candidates"
BASE_COLS = ["id", "source", "log_n_words", "nrc_hit_count_log", "nrc_word_coverage"]
TARGETS = ("valence", "arousal")
STUDENT_ROWS = 300_000          # memory budget for an 8 GB laptop
SEED = 42


def load(name: str, text: bool) -> pd.DataFrame:
    cols = BASE_COLS + PROXY_FEATURES + GLOVE_COLS + (["clean_text"] if text else [])
    return pd.read_parquet(DATA_DIR / "parquet" / f"{name}.parquet", columns=list(dict.fromkeys(cols)))


def std(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def main(args):
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    print("[1] loading train ...")
    tr = load("x_train_final", text=True)
    mk_path = CACHE / "train_markers.parquet"
    if mk_path.exists():
        mk = pd.read_parquet(mk_path)
    else:
        print("    computing text markers (one-off) ...")
        mk = text_markers(tr["clean_text"]); mk.to_parquet(mk_path)
    mk = mk.set_index(tr.index)
    edges = np.quantile(tr["log_n_words"], np.linspace(0, 1, 11)[1:-1])
    strata_of = lambda d: d["source"].astype(str).to_numpy() + "_" + np.digitize(d["log_n_words"], edges).astype(str)
    strata_tr = strata_of(tr)

    print("[2] proxies A (lexicon) and B (theory-driven) ...")
    proxy = {t: TheoryProxy(t).fit(tr) for t in TARGETS}
    cand_tr = {}
    for t in TARGETS:
        cand_tr[f"A_{t}"] = lexicon_baseline(tr, t)
        cand_tr[f"B_{t}"] = proxy[t].transform(tr)
    lam_tr = reliability(tr)

    def kg(score, target, rows=None):
        rows = np.ones(len(tr), bool) if rows is None else rows
        if target == "valence":
            pos, neg = mk["pos_valence_congrats"].to_numpy(), mk["neg_valence_condemn"].to_numpy()
            scope = rows
        else:
            pos, neg = mk["high_arousal_uproar"].to_numpy(), mk["low_arousal_procedural"].to_numpy()
            scope = rows & (tr["source"].to_numpy() == "assemblee")
        return known_groups_auc(score[scope], pos[scope], neg[scope], strata_tr[scope])

    print("[3] semantic student C on a stratified subsample ...")
    sub = (tr.groupby("source", group_keys=False)
             .apply(lambda g: g.sample(STUDENT_ROWS // 4, random_state=SEED)).index.to_numpy())
    sub_pos = tr.index.get_indexer(sub)
    texts = tr.loc[sub, "clean_text"].fillna("").to_numpy()
    glove = tr.loc[sub, GLOVE_COLS].to_numpy(np.float32)
    y = np.column_stack([cand_tr[f"B_{t}"][sub_pos] for t in TARGETS])
    w = lam_tr[sub_pos]
    groups = pd.factorize(tr.loc[sub, "clean_text"])[0]
    alpha, grid = tune_alpha(texts, glove, y, w, groups)
    print(f"    alpha grid (mean corr with proxy on a held-out group fold): {grid} -> alpha={alpha}")
    student = SemanticStudent(alpha=alpha)
    oof = student.fit_oof(texts, glove, y, w, groups)
    in_sub = np.zeros(len(tr), bool); in_sub[sub_pos] = True

    diag = {"student_alpha": alpha, "student_alpha_grid": grid, "student_rows": int(len(sub))}
    diag["student_oof_corr_with_proxy"] = {t: float(np.corrcoef(oof[:, j], y[:, j])[0, 1]) for j, t in enumerate(TARGETS)}

    # known-groups validity on the SAME subsample (C must be out-of-fold)
    diag["known_groups_auc_subsample"] = {}
    for j, t in enumerate(TARGETS):
        full_c = np.full(len(tr), np.nan); full_c[sub_pos] = oof[:, j]
        blend = np.full(len(tr), np.nan); blend[sub_pos] = std(std(cand_tr[f"B_{t}"][sub_pos]) + std(oof[:, j]))
        diag["known_groups_auc_subsample"][t] = {
            "A_lexicon": kg(cand_tr[f"A_{t}"], t, in_sub),
            "B_theory": kg(cand_tr[f"B_{t}"], t, in_sub),
            "C_semantic_oof": kg(np.nan_to_num(full_c), t, in_sub),
            "D_equal_blend_B_C": kg(np.nan_to_num(blend), t, in_sub),
        }
    diag["known_groups_auc_full_train"] = {t: {"A_lexicon": kg(cand_tr[f"A_{t}"], t),
                                                "B_theory": kg(cand_tr[f"B_{t}"], t)} for t in TARGETS}
    moments = {t: {"mean": float(np.mean(lexicon_baseline(tr, t))),
                   "sd": 0.12 if t == "valence" else 0.11} for t in TARGETS}
    del tr, texts, glove

    print("[4] test predictions ...")
    te = load("x_test_final", text=True)
    tmpl = pd.read_csv(DATA_DIR / "raw" / "y_test_zero.csv", usecols=["id"])
    te = tmpl.merge(te, on="id", how="left")
    c_te = student.predict(te["clean_text"].fillna("").to_numpy(), te[GLOVE_COLS].to_numpy(np.float32))
    lam_te = reliability(te)
    cand = pd.DataFrame({"id": te["id"]})
    for j, t in enumerate(TARGETS):
        cand[f"A_{t}"] = std(lexicon_baseline(te, t))
        cand[f"B_{t}"] = std(proxy[t].transform(te))
        cand[f"C_{t}"] = std(c_te[:, j])
        cand[f"D_{t}"] = std(cand[f"B_{t}"] + cand[f"C_{t}"])
        cand[f"Bshrunk_{t}"] = std(lam_te * cand[f"B_{t}"])
    cand.to_parquet(CACHE / "candidates_test.parquet")

    print("[5] diagnostics on test ...")
    src = te["source"].to_numpy()
    band = pd.cut(np.expm1(te["log_n_words"]), [0, 5, 20, 100, 1e6], labels=["<=5", "6-20", "21-100", ">100"])
    for t in TARGETS:
        cols = [f"{k}_{t}" for k in ("A", "B", "C", "D", "Bshrunk")]
        R = cand[cols].corr()
        diag[f"corr_test_{t}"] = R.round(3).to_dict()
        diag[f"equal_validity_gain_{t}"] = {"B+C": equal_validity_gain(R.loc[f"B_{t}", f"C_{t}"]),
                                            "A+C": equal_validity_gain(R.loc[f"A_{t}", f"C_{t}"])}
        diag[f"parliament_means_sd_units_{t}"] = cand.groupby(src)[cols].mean().round(3).to_dict()
        diag[f"sd_by_length_band_{t}"] = cand.groupby(band, observed=True)[cols].std().round(3).to_dict()
        diag[f"skewness_{t}"] = {c: float(skew(cand[c])) for c in cols}
    dup = te.duplicated("clean_text", keep=False).to_numpy()
    diag["identical_text_consistency_C"] = float((cand.loc[dup].groupby(te.loc[dup, "clean_text"])["C_valence"].std().fillna(0) < 1e-9).mean())
    diag["default_moments"] = moments

    write_submissions(cand, moments)
    (OUT / "diagnostics.json").write_text(json.dumps(diag, indent=2, default=float))
    print(json.dumps(diag, indent=2, default=float))
    print(f"[done] {time.time() - t0:.0f}s")


def write_submissions(cand: pd.DataFrame, moments: dict, tag: str = ""):
    for k, label in [("B", "theory"), ("C", "semantic"), ("D", "blendBC")]:
        out = pd.DataFrame({"id": cand["id"]})
        for col, t in zip(TARGET_COLS, TARGETS):
            out[col] = match_moments(cand[f"{k}_{t}"], moments[t]["mean"], moments[t]["sd"])
        path = OUT / f"cand_{k}_{label}{tag}.csv"
        out.to_csv(path, index=False)
        print(f"    wrote {path}")


def rematch(reference: Path):
    """Rebuild candidate files with the exact mean/sd of a reference submission (same calibration
    => leaderboard CCCs become directly comparable correlations)."""
    ref = pd.read_csv(reference)
    moments = {t: {"mean": float(ref[c].mean()), "sd": float(ref[c].std())} for c, t in zip(TARGET_COLS, TARGETS)}
    cand = pd.read_parquet(CACHE / "candidates_test.parquet")
    assert (cand["id"].to_numpy() == ref["id"].to_numpy()).all(), "reference id order differs from template"
    print("reference moments:", moments)
    write_submissions(cand, moments, tag="_matched")
    for c, t in zip(TARGET_COLS, TARGETS):
        print(f"corr(reference {t}, candidates):",
              {k: round(float(np.corrcoef(ref[c], cand[f'{k}_{t}'])[0, 1]), 3) for k in ("A", "B", "C", "D")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--match-reference", type=Path, default=None)
    a = p.parse_args()
    rematch(a.match_reference) if a.match_reference else main(a)

"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Train and apply the short-speech specialist: python -m src.experiments.short_valence --validate
The baseline prediction cache is produced by python -m src.experiments.run.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, ID_COL, MODELS_DIR, SOURCE_TO_LANG, SUBMISSIONS_DIR, TARGET_COLS, TEXT_COL
from src.experiments.metrics import match_moments
from src.experiments.student import GLOVE_COLS
from src.modeling.validate_submission import validate_submission

PARQUET = DATA_DIR / "parquet"
TEMPLATE = DATA_DIR / "raw" / "y_test_zero.csv"
CACHE = DATA_DIR / "cache" / "experiments" / "candidates_test.parquet"
OUTPUT = SUBMISSIONS_DIR / "candidates" / "sub_07_short_valence.csv"
MODEL = MODELS_DIR / "short_valence.joblib"


def read_short(path, *, training):
    columns = [ID_COL, TEXT_COL, "log_n_words", "nrc_hit_count_log", *GLOVE_COLS]
    if training:
        columns += ["source", "nrc_V_mean"]
    pieces = []
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32_768):
        frame = batch.to_pandas()
        words = np.expm1(frame.pop("log_n_words")).round()
        frame["hits"] = np.expm1(frame.pop("nrc_hit_count_log")).round()
        keep = words.between(1, 6)
        if not training:
            keep &= frame["hits"].between(0, 1)
        pieces.append(frame.loc[keep])
    rows = pd.concat(pieces, ignore_index=True)
    rows[TEXT_COL] = rows[TEXT_COL].fillna("")
    return rows


def training_examples(rows):
    rows = rows.assign(
        language=rows["source"].map(SOURCE_TO_LANG),
        family=(rows[TEXT_COL].str.normalize("NFKC").str.casefold()
                .str.replace(r"[\W_]+", " ", regex=True).str.strip()),
    )
    if rows["language"].isna().any():
        raise ValueError("Missing language mapping for a training source")
    rows = rows.loc[rows["family"].ne("")]
    keys = ["language", "family"]
    known = (rows.loc[rows["hits"] > 0].sort_values("hits", ascending=False, kind="stable")
             .drop_duplicates(keys).reset_index(drop=True))

    # For an independent check, retain naturally unmatched spellings that have
    # a dictionary-scored sibling. Both spellings are held out in the same fold.
    unmatched = (rows.loc[rows["hits"] == 0].drop_duplicates(keys + [TEXT_COL])
                 .drop(columns="nrc_V_mean").merge(known[keys + ["nrc_V_mean"]], on=keys))
    return known, unmatched


def fit_specialist(rows):
    features = ColumnTransformer([
        ("characters", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                                       max_features=90_000, sublinear_tf=True, dtype=np.float32), TEXT_COL),
        ("embeddings", StandardScaler(), GLOVE_COLS),
    ], transformer_weights={"embeddings": 0.15}, sparse_threshold=1.0)
    model = Pipeline([("features", features), ("ridge", Ridge(alpha=3.0, solver="lsqr"))])
    weights = rows["hits"].clip(upper=4).to_numpy() / 4.0
    return model.fit(rows, rows["nrc_V_mean"], ridge__sample_weight=weights)


def check_proxy(known, unmatched):
    def fold_for(rows):
        return pd.util.hash_pandas_object(rows["family"], index=False).to_numpy() % 5

    folds = fold_for(known)
    unmatched_folds = fold_for(unmatched)
    predictions = np.empty(len(known))
    language_mean = np.empty(len(known))
    sibling_predictions = np.empty(len(unmatched))
    for fold in range(5):
        holdout = folds == fold
        train = known.loc[~holdout]
        model = fit_specialist(train)
        predictions[holdout] = model.predict(known.loc[holdout])
        means = train.groupby("language")["nrc_V_mean"].mean()
        language_mean[holdout] = known.loc[holdout, "language"].map(means)
        siblings = unmatched_folds == fold
        if siblings.any():
            sibling_predictions[siblings] = model.predict(unmatched.loc[siblings])

    actual = known["nrc_V_mean"].to_numpy()
    for name, mask in [("all scored", known["hits"] > 0), ("one hit", known["hits"] == 1)]:
        if mask.any():
            error = np.abs(actual[mask] - predictions[mask]).mean()
            reference = np.abs(actual[mask] - language_mean[mask]).mean()
            print(f"{name}: {mask.sum():,} held-out phrases, proxy MAE {error:.4f}, language mean {reference:.4f}")
    if not unmatched.empty:
        pairs = (unmatched.assign(prediction=sibling_predictions)
                 .groupby(["language", "family"])[["nrc_V_mean", "prediction"]].mean())
        error = (pairs["nrc_V_mean"] - pairs["prediction"]).abs().mean()
        neutral = (pairs["nrc_V_mean"] - 0.5).abs().mean()
        print(f"Naturally unmatched: {len(pairs)} held-out families, sibling proxy MAE {error:.4f}, neutral {neutral:.4f}")


def rerank(baseline, specialist):
    """Redistribute existing values using 80% baseline rank and 20% specialist rank."""
    updated = baseline.copy()
    rank = 4 * rankdata(baseline) + rankdata(specialist)
    order = np.lexsort((baseline, rank))
    while order.size:
        values = np.sort(baseline[order])
        # Keep equal inputs equal. If a tied block straddles different output
        # values, reserve its original values and rerank the remaining rows.
        tied = ((baseline[order[1:]] == baseline[order[:-1]]) &
                (specialist[order[1:]] == specialist[order[:-1]]))
        split = tied & (values[1:] != values[:-1])
        if not split.any():
            updated[order] = values
            break
        block = np.r_[0, np.cumsum(~tied)]
        order = order[~np.isin(block, block[:-1][split])]
    return updated


def baseline_predictions(ids):
    if not CACHE.exists():
        raise FileNotFoundError("Build the baseline first with python -m src.experiments.run")
    candidates = pd.read_parquet(CACHE, columns=[ID_COL, "D_valence", "C_arousal"])
    candidates = candidates.set_index(ID_COL, verify_integrity=True)
    if not ids.is_unique or ids.hasnans or not candidates.index.sort_values().equals(ids.sort_values()):
        raise ValueError("Baseline and template must contain exactly the same unique IDs")
    candidates = candidates.loc[ids]
    nrc = pd.read_parquet(PARQUET / "x_train_final.parquet", columns=["nrc_V_mean", "nrc_A_mean"])
    means = nrc.astype(float).mean()
    result = pd.DataFrame(index=ids)
    for target, column, proxy, sd in [
        (TARGET_COLS[0], "D_valence", "nrc_V_mean", 0.12),
        (TARGET_COLS[1], "C_arousal", "nrc_A_mean", 0.11),
    ]:
        result[target] = np.clip(match_moments(candidates[column], means[proxy], sd), 0.02, 0.98)
    return result


def main(validate=False):
    ids = pd.Index(pd.read_csv(TEMPLATE, usecols=[ID_COL])[ID_COL])
    output = baseline_predictions(ids)
    test_path = PARQUET / "x_test_final.parquet"
    test_ids = pd.Index(pd.read_parquet(test_path, columns=[ID_COL])[ID_COL])
    if not test_ids.sort_values().equals(ids.sort_values()):
        raise ValueError("Test features and template have different IDs")
    known, unmatched = training_examples(read_short(PARQUET / "x_train_final.parquet", training=True))
    if validate:
        check_proxy(known, unmatched)
    model = fit_specialist(known)
    eligible = read_short(test_path, training=False).set_index(ID_COL, verify_integrity=True)
    original = output.loc[eligible.index, TARGET_COLS[0]].to_numpy()
    if len(eligible):
        special = model.predict(eligible)
        if not np.isfinite(special).all():
            raise ValueError("Non-finite specialist predictions")
        revised = rerank(original, special)
        output.loc[eligible.index, TARGET_COLS[0]] = revised
        print(f"Eligible: {len(eligible):,}. Changed valence: {np.count_nonzero(original != revised):,}.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as staging, TemporaryDirectory(dir=MODEL.parent) as model_staging:
        csv = Path(staging) / OUTPUT.name
        output.to_csv(csv)
        validate_submission(csv, TEMPLATE)
        artifact = Path(model_staging) / MODEL.name
        joblib.dump(model, artifact)
        artifact.replace(MODEL)
        csv.replace(OUTPUT)
    print(f"Wrote {OUTPUT} and {MODEL}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Also evaluate the specialist on held-out training phrase families")
    main(parser.parse_args().validate)

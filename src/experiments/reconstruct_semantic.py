"""Reconstruct the historical semantic student C without overwriting prior artifacts.

This is a reproducibility entrypoint for the pipeline introduced at commit
c7ea531. It preserves the original sampling, proxy, GroupKFold, Ridge and
full-test calibration logic. It does not submit predictions or optimize any
configuration.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn

from src.config import DATA_DIR, MODELS_DIR, ROOT_DIR, TARGET_COLS
from src.experiments.metrics import match_moments
from src.experiments.proxies import PROXY_FEATURES, TheoryProxy, reliability
from src.experiments.run import BASE_COLS, SEED, STUDENT_ROWS, TARGETS, std
from src.experiments.student import GLOVE_COLS, SemanticStudent


OUT = MODELS_DIR / "reconstructed" / "semantic_student_C"
PRED_OUT = ROOT_DIR / "submissions" / "reconstructed" / "sub_04_semantic.csv"
ORIGINAL = ROOT_DIR / "submissions" / "candidates" / "sub_04_semantic.csv"
REFERENCE = ROOT_DIR / "submissions" / "reference" / "team_sub03_lgbm.csv"


def load(name: str) -> pd.DataFrame:
    cols = BASE_COLS + PROXY_FEATURES + GLOVE_COLS + ["clean_text"]
    return pd.read_parquet(
        DATA_DIR / "parquet" / f"{name}.parquet",
        columns=list(dict.fromkeys(cols)),
    )


def comparison(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = np.asarray(actual, float) - np.asarray(expected, float)
    return {
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "pearson": float(np.corrcoef(actual, expected)[0, 1]),
        "max_abs_difference": float(np.max(np.abs(delta))),
        "exact_value_equality": bool(np.array_equal(actual, expected)),
        "reconstructed": {
            "mean": float(np.mean(actual)),
            "sample_sd": float(np.std(actual, ddof=1)),
            "min": float(np.min(actual)),
            "max": float(np.max(actual)),
        },
        "historical": {
            "mean": float(np.mean(expected)),
            "sample_sd": float(np.std(expected, ddof=1)),
            "min": float(np.min(expected)),
            "max": float(np.max(expected)),
        },
    }


def main() -> None:
    generated = [
        OUT / "semantic_student.joblib",
        OUT / "theory_proxies.joblib",
        OUT / "training_sample_ids.npy",
        OUT / "semantic_oof_predictions.npy",
        OUT / "raw_test_predictions.npy",
        OUT / "candidates_test.parquet",
        OUT / "reconstruction_report.json",
        PRED_OUT,
    ]
    existing = [str(path) for path in generated if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite reconstruction outputs: " + ", ".join(existing))

    OUT.mkdir(parents=True, exist_ok=True)
    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print("[semantic] Loading training columns ...")
    train = load("x_train_final")
    proxies = {target: TheoryProxy(target).fit(train) for target in TARGETS}
    proxy_train = {target: proxies[target].transform(train) for target in TARGETS}
    weights = reliability(train)

    # This intentionally matches src.experiments.run at commit c7ea531.
    sample_index = (
        train.groupby("source", group_keys=False)
        .apply(lambda group: group.sample(STUDENT_ROWS // 4, random_state=SEED))
        .index.to_numpy()
    )
    sample_position = train.index.get_indexer(sample_index)
    texts = train.loc[sample_index, "clean_text"].fillna("").to_numpy()
    glove = train.loc[sample_index, GLOVE_COLS].to_numpy(np.float32)
    targets = np.column_stack([proxy_train[target][sample_position] for target in TARGETS])
    sample_weights = weights[sample_position]
    groups = pd.factorize(train.loc[sample_index, "clean_text"])[0]

    # Alpha=1.0 is verified by the frozen historical diagnostics. No tuning is rerun.
    student = SemanticStudent(alpha=1.0)
    print("[semantic] Fitting five OOF folds and the full semantic student ...")
    oof = student.fit_oof(texts, glove, targets, sample_weights, groups)
    np.save(OUT / "training_sample_ids.npy", train.loc[sample_index, "id"].to_numpy())
    np.save(OUT / "semantic_oof_predictions.npy", oof)
    joblib.dump(student, OUT / "semantic_student.joblib", compress=3)
    joblib.dump(proxies, OUT / "theory_proxies.joblib", compress=3)

    del train, proxy_train, weights, texts, glove, targets, sample_weights, groups, oof

    print("[semantic] Predicting the frozen competition test set ...")
    test = load("x_test_final")
    template = pd.read_csv(DATA_DIR / "raw" / "y_test_zero.csv", usecols=["id"])
    test = template.merge(test, on="id", how="left")
    raw = student.predict(
        test["clean_text"].fillna("").to_numpy(),
        test[GLOVE_COLS].to_numpy(np.float32),
    )
    np.save(OUT / "raw_test_predictions.npy", raw)

    candidates = pd.DataFrame({"id": test["id"]})
    for column, target in enumerate(TARGETS):
        candidates[f"B_{target}"] = std(proxies[target].transform(test))
        candidates[f"C_{target}"] = std(raw[:, column])
        candidates[f"D_{target}"] = std(
            candidates[f"B_{target}"] + candidates[f"C_{target}"]
        )
    candidates.to_parquet(OUT / "candidates_test.parquet", index=False)

    reference = pd.read_csv(REFERENCE)
    if not np.array_equal(candidates["id"].to_numpy(), reference["id"].to_numpy()):
        raise ValueError("Reference and reconstructed candidates have different ID order")
    reconstructed = pd.DataFrame({"id": candidates["id"]})
    selected = ("D_valence", "C_arousal")
    for output_column, candidate_column in zip(TARGET_COLS, selected):
        reconstructed[output_column] = np.clip(
            match_moments(
                candidates[candidate_column],
                float(reference[output_column].mean()),
                float(reference[output_column].std()),
            ),
            0.02,
            0.98,
        )
    reconstructed.to_csv(PRED_OUT, index=False)

    historical = pd.read_csv(ORIGINAL)
    if not np.array_equal(reconstructed["id"].to_numpy(), historical["id"].to_numpy()):
        raise ValueError("Historical and reconstructed submissions have different ID order")
    report = {
        "pipeline": "semantic_student_C",
        "historical_source_commit": "c7ea531c379408536f5b36cfece2b94a5a0cd47d",
        "configuration": {
            "student_rows": STUDENT_ROWS,
            "rows_per_parliament": STUDENT_ROWS // 4,
            "seed": SEED,
            "ridge_alpha": 1.0,
            "glove_scale": 0.2,
            "hash_features": 2**20,
            "folds": 5,
            "selected_columns": {
                TARGET_COLS[0]: "D_valence",
                TARGET_COLS[1]: "C_arousal",
            },
            "calibration_reference": str(REFERENCE.relative_to(ROOT_DIR)),
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "elapsed_seconds": time.time() - started,
        "comparison": {
            column: comparison(
                reconstructed[column].to_numpy(float),
                historical[column].to_numpy(float),
            )
            for column in TARGET_COLS
        },
    }
    (OUT / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

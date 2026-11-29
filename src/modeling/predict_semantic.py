"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Task 1 live inference: reconstructed Semantic Student C (valence = D, arousal = C).

The historical pipeline (commit c7ea531) standardized, winsorized and moment-matched
its scores on the batch being predicted. Here every one of those batch statistics is
frozen once, on the full competition test batch that produced the historical file,
so prediction becomes a fixed row-by-row function: a speech gets the same score
whatever else is in the file. On the full test set this reproduces
submissions/candidates/sub_04_semantic.csv exactly (checked by `check`).

    python -m src.modeling.predict_semantic predict --input data/samples/sample_x_test.csv \
        --output submissions/live/sample_predictions.csv
    python -m src.modeling.predict_semantic freeze   # one-off, already done; refuses to overwrite
    python -m src.modeling.predict_semantic check    # reproduction + 10k-sample validation
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import DATA_DIR, MODELS_DIR, ROOT_DIR, TARGET_COLS
from src.experiments.proxies import PROXY_FEATURES
from src.experiments.student import GLOVE_COLS

BUNDLE = MODELS_DIR / "reconstructed" / "semantic_student_C"
STUDENT = BUNDLE / "semantic_student.joblib"
PROXIES = BUNDLE / "theory_proxies.joblib"
CALIBRATION = BUNDLE / "inference_calibration.json"
VALIDATION = BUNDLE / "inference_validation.json"
REFERENCE = ROOT_DIR / "submissions" / "reference" / "team_sub03_lgbm.csv"
HISTORICAL = ROOT_DIR / "submissions" / "candidates" / "sub_04_semantic.csv"
SAMPLE = DATA_DIR / "samples" / "sample_x_test.csv"
INPUT_COLS = ["id", "source", "clean_text"] + PROXY_FEATURES + GLOVE_COLS
TARGETS = ("valence", "arousal")
CLIP_SD, LOW, HIGH = 4.0, 0.02, 0.98


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_input(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in INPUT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Input lacks required columns: {missing}")
    df = df[INPUT_COLS].reset_index(drop=True)
    if df["id"].duplicated().any():
        raise ValueError("Input contains duplicate ids")
    bad = df[PROXY_FEATURES + GLOVE_COLS].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have missing numeric features")
    return df


def load_bundle(check_hashes: bool = True):
    calib = json.loads(CALIBRATION.read_text(encoding="utf-8")) if CALIBRATION.exists() else None
    if check_hashes and calib is not None:
        for path in (STUDENT, PROXIES):
            if sha256(path) != calib["artifacts"][path.name]:
                raise RuntimeError(f"{path} does not match the frozen bundle checksum")
    return joblib.load(STUDENT), joblib.load(PROXIES), calib


def raw_scores(df, student, proxies):
    """Pointwise model outputs: theory proxy B (per target) and semantic student C (2 columns)."""
    b = {t: proxies[t].transform(df) for t in TARGETS}
    c = student.predict(df["clean_text"].fillna("").to_numpy(), df[GLOVE_COLS].to_numpy(np.float32))
    return b, c


def zscore(x, mean_sd):
    m, s = mean_sd
    return (x - m) / s


def calibrated(b, c, calib) -> dict:
    """Historical selection and calibration with frozen constants, same arithmetic order as
    src/experiments/run.py std() and metrics.match_moments()."""
    out = {}
    for j, (t, col) in enumerate(zip(TARGETS, TARGET_COLS)):
        k = calib["constants"][t]
        cz = zscore(np.asarray(c[:, j], float), k["C"])
        if t == "valence":   # D = std(std(B) + std(C))
            p = zscore(zscore(np.asarray(b[t], float), k["B"]) + cz, k["D"])
        else:                # C
            p = cz
        w = np.clip(zscore(p, k["winsor"]), -CLIP_SD, CLIP_SD)
        mean, sd = k["target"]
        m, s = k["rescale"]
        out[col] = np.clip(mean + sd * (w - m) / s, LOW, HIGH)
    return out


def predict(df, student, proxies, calib) -> pd.DataFrame:
    b, c = raw_scores(df, student, proxies)
    pred = pd.DataFrame({"id": df["id"].to_numpy(), **calibrated(b, c, calib)})
    values = pred[TARGET_COLS].to_numpy()
    if len(pred) != len(df) or not np.isfinite(values).all():
        raise RuntimeError("Prediction failed: wrong length or non-finite values")
    return pred


# --------------------------------------------------------------------------- freeze (one-off)
def freeze() -> None:
    if CALIBRATION.exists():
        raise FileExistsError(f"Refusing to overwrite {CALIBRATION}")
    student, proxies, _ = load_bundle(check_hashes=False)
    template = pd.read_csv(DATA_DIR / "raw" / "y_test_zero.csv", usecols=["id"])
    test = template.merge(pd.read_parquet(DATA_DIR / "parquet" / "x_test_final.parquet",
                                          columns=INPUT_COLS), on="id", how="left")
    b, c = raw_scores(test, student, proxies)
    if not np.array_equal(c, np.load(BUNDLE / "raw_test_predictions.npy")):
        raise RuntimeError("Student output differs from the saved raw test predictions")
    b = {t: np.asarray(x, float) for t, x in b.items()}
    c = np.asarray(c, float)   # student outputs float32; historical std() cast to float64 first
    ref = pd.read_csv(REFERENCE)

    ms = lambda x: [float(np.mean(x)), float(np.std(x))]   # numpy ddof=0, as in run.std
    constants = {}
    for j, (t, col) in enumerate(zip(TARGETS, TARGET_COLS)):
        k = {"C": ms(c[:, j])}
        cz = zscore(c[:, j], k["C"])
        if t == "valence":
            k["B"] = ms(b[t])
            s = zscore(b[t], k["B"]) + cz
            k["D"] = ms(s)
            p = zscore(s, k["D"])
        else:
            p = cz
        k["winsor"] = ms(p)
        k["rescale"] = ms(np.clip(zscore(p, k["winsor"]), -CLIP_SD, CLIP_SD))
        k["target"] = [float(ref[col].mean()), float(ref[col].std())]   # pandas ddof=1, as historical
        constants[t] = k
    calib = {
        "pipeline": "semantic_student_C, valence=D (theory proxy B + student C), arousal=C",
        "historical_source_commit": "c7ea531c379408536f5b36cfece2b94a5a0cd47d",
        "reference_batch": "data/parquet/x_test_final.parquet in data/raw/y_test_zero.csv order "
                           f"({len(test)} rows, unlabeled features only)",
        "target_moments_source": {"file": str(REFERENCE.relative_to(ROOT_DIR)), "sha256": sha256(REFERENCE)},
        "clip_sd": CLIP_SD, "output_bounds": [LOW, HIGH],
        "artifacts": {p.name: sha256(p) for p in (STUDENT, PROXIES)},
        "constants": constants,
    }
    CALIBRATION.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(json.dumps(calib, indent=2))


# --------------------------------------------------------------------------- validation
def check() -> None:
    student, proxies, calib = load_bundle()
    report = {}

    # 1. Full-test replay against the historical submission.
    t0 = time.time()
    template = pd.read_csv(DATA_DIR / "raw" / "y_test_zero.csv", usecols=["id"])
    test = template.merge(pd.read_parquet(DATA_DIR / "parquet" / "x_test_final.parquet",
                                          columns=INPUT_COLS), on="id", how="left")
    full = predict(test, student, proxies, calib)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "replay.csv"
        full.to_csv(out, index=False)
        replay_sha = sha256(out)
    hist = pd.read_csv(HISTORICAL)
    report["full_test_replay"] = {
        "rows": len(full),
        "id_order_equal": bool(np.array_equal(full["id"], hist["id"])),
        "csv_sha256": replay_sha,
        "historical_sha256": sha256(HISTORICAL),
        "byte_identical": replay_sha == sha256(HISTORICAL),
        "max_abs_difference": {c: float(np.max(np.abs(full[c] - hist[c]))) for c in TARGET_COLS},
        "seconds": round(time.time() - t0, 1),
    }
    del test, full, hist

    # 2. 10,000-row assessment sample: validity and determinism.
    t0 = time.time()
    sample = read_input(SAMPLE)
    p1 = predict(sample, student, proxies, calib)
    seconds = time.time() - t0
    p2 = predict(sample, student, proxies, calib)
    vals = p1[TARGET_COLS]
    report["sample"] = {
        "rows": len(p1),
        "id_order_equal_input": bool(np.array_equal(p1["id"], sample["id"])),
        "all_finite": bool(np.isfinite(vals.to_numpy()).all()),
        "within_bounds": bool(((vals >= LOW) & (vals <= HIGH)).all().all()),
        "deterministic_repeat": bool(p1.equals(p2)),
        "inference_seconds": round(seconds, 2),
        "summary": vals.describe().round(4).to_dict(),
        "by_parliament_mean": p1.assign(source=sample["source"]).groupby("source")[TARGET_COLS]
                                .mean().round(4).to_dict(),
        "rows_in_student_training_sample": int(sample["id"].isin(
            np.load(BUNDLE / "training_sample_ids.npy", allow_pickle=True)).sum()),
    }

    # 3. Batch invariance: shuffled rows, uneven chunks, and single-row calls.
    rng = np.random.default_rng(0)
    shuffled = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    cuts = np.sort(rng.choice(np.arange(1, len(sample)), size=6, replace=False))
    parts = [predict(chunk, student, proxies, calib) for chunk in np.split(shuffled, cuts)]
    singles = [predict(sample.iloc[[i]], student, proxies, calib) for i in range(100)]
    chunked = pd.concat(parts).set_index("id").loc[p1["id"]]
    single = pd.concat(singles).set_index("id")
    report["batch_invariance"] = {
        "chunk_sizes": np.diff(np.r_[0, cuts, len(sample)]).tolist(),
        "max_abs_difference_shuffled_chunks": float(np.abs(chunked.to_numpy() - vals.to_numpy()).max()),
        "max_abs_difference_single_row_first_100": float(
            np.abs(single.to_numpy() - vals.iloc[:100].to_numpy()).max()),
    }
    VALIDATION.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="predict valence and arousal for a CSV/Parquet of speeches")
    p.add_argument("--input", type=Path, default=SAMPLE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    sub.add_parser("freeze", help="one-off: write frozen calibration constants")
    sub.add_parser("check", help="full-test reproduction and 10k-sample validation")
    args = ap.parse_args()

    if args.cmd == "freeze":
        return freeze()
    if args.cmd == "check":
        return check()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite to replace it")
    t0 = time.time()
    student, proxies, calib = load_bundle()
    if calib is None:
        raise FileNotFoundError(f"{CALIBRATION} missing; run `freeze` first")
    df = read_input(args.input)
    pred = predict(df, student, proxies, calib)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output, index=False)
    print(f"[semantic C] {len(pred)} rows -> {args.output} in {time.time() - t0:.1f}s")
    print(pred[TARGET_COLS].describe().round(4).to_string())


if __name__ == "__main__":
    main()

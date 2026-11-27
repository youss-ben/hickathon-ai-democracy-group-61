"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Convert large CSV datasets into compressed Parquet files for fast loading.
"""
from pathlib import Path
import time
import pandas as pd

from src.config import DATA_DIR

CSV_FILES = [
    "x_train_final.csv",
    "x_test_final.csv",
    "x_Italia.csv",
    "sample_x_test.csv",
    "y_test_zero.csv",
]


def convert_csv_to_parquet(csv_path: Path) -> Path:
    """Convert a single CSV file to Parquet with float32 downcasting where safe."""
    out_path = csv_path.with_suffix(".parquet")
    t0 = time.time()
    print(f"[convert] Reading {csv_path.name} ...")
    df = pd.read_csv(csv_path, low_memory=False)
    float_cols = df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].astype("float32")
    df.to_parquet(out_path, index=False, compression="snappy")
    dt = time.time() - t0
    print(
        f"[convert] Saved {out_path.name} | shape={df.shape} | "
        f"{out_path.stat().st_size / 1e6:.1f} MB in {dt:.1f}s"
    )
    return out_path


def main() -> None:
    for fname in CSV_FILES:
        path = DATA_DIR / fname
        if path.exists():
            convert_csv_to_parquet(path)
        else:
            print(f"[skip] {path} not found")


if __name__ == "__main__":
    main()

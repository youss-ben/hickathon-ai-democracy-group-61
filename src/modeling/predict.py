"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Clean inference entrypoint for Sunday's 4:00-5:00 PM live code assessment
(runs preprocessing + inference on 10,000 rows or the full test set).
"""
import argparse
import time
from pathlib import Path
import pandas as pd

from src.config import ID_COL, TARGET_COLS


def run_inference(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Load input speeches, apply feature engineering + trained models, save predictions."""
    t0 = time.time()
    print(f"[predict] Loading {input_path} ...")
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)

    # TODO (Modeling team): replace placeholder with trained model artifacts from models/
    preds = pd.DataFrame({
        ID_COL: df[ID_COL],
        TARGET_COLS[0]: 0.0,
        TARGET_COLS[1]: 0.0,
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(output_path, index=False)
    print(f"[predict] Wrote {len(preds):,} predictions to {output_path} in {time.time() - t0:.2f}s")
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference for Hi!ckathon #7.")
    parser.add_argument("--input", required=True, help="Input CSV or Parquet file.")
    parser.add_argument("--output", required=True, help="Output predictions CSV path.")
    args = parser.parse_args()
    run_inference(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()

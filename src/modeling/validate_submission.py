"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Strict submission validator executed prior to every HFactory leaderboard upload.
Verifies exact column schema, expected row count, ID alignment, and numerical validity.
"""
import argparse
import numpy as np
import pandas as pd

from src.config import ID_COL, TARGET_COLS, EXPECTED_TEST_ROWS


def validate_submission(pred_path: str, template_path: str) -> None:
    """Validate a submission CSV against the official HFactory template.

    Args:
        pred_path: Path to the candidate submission CSV.
        template_path: Path to the official `y_test_zero.csv` template.

    Raises:
        AssertionError: If columns, row count, ID alignment, or finite values fail checks.
    """
    pred = pd.read_csv(pred_path)
    tmpl = pd.read_csv(template_path)

    expected_cols = [ID_COL] + TARGET_COLS
    assert list(pred.columns) == expected_cols, (
        f"Column mismatch! Got {list(pred.columns)}, expected {expected_cols}"
    )
    assert len(pred) == len(tmpl) == EXPECTED_TEST_ROWS, (
        f"Row count mismatch! Got {len(pred)}, expected {EXPECTED_TEST_ROWS}"
    )
    assert (pred[ID_COL].values == tmpl[ID_COL].values).all(), (
        "ID alignment mismatch with y_test_zero.csv!"
    )
    for col in TARGET_COLS:
        assert not pred[col].isna().any(), f"Found NaNs in {col}!"
        assert np.isfinite(pred[col].values).all(), f"Found inf values in {col}!"

    print("Submission PASSED all checks!")
    print(pred[TARGET_COLS].describe())


def main() -> None:
    """Parse CLI arguments and validate the specified submission CSV."""
    parser = argparse.ArgumentParser(description="Validate Hi!ckathon #7 submission CSV.")
    parser.add_argument("--pred", required=True, help="Path to predicted CSV.")
    parser.add_argument("--template", required=True, help="Path to y_test_zero.csv.")
    args = parser.parse_args()
    validate_submission(args.pred, args.template)


if __name__ == "__main__":
    main()

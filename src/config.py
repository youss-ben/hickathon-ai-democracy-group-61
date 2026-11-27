"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Central configuration for Hi!ckathon #7 — Group 61.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

ID_COL = "id"
TEXT_COL = "clean_text"
DATE_COL = "date"
SOURCE_COL = "source"
META_COLS = [ID_COL, TEXT_COL, DATE_COL, SOURCE_COL]

TARGET_COLS = [
    "valence_chunks_weighted_mean",
    "arousal_chunks_weighted_mean",
]

EXPECTED_TEST_ROWS = 372_812
PARLIAMENTS = ["assemblee", "senat", "uk_commons", "us_congress"]
SOURCE_TO_LANG = {
    "assemblee": "fr",
    "senat": "fr",
    "uk_commons": "en",
    "us_congress": "en",
    "italia": "it",
}

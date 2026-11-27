"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Multilingual (FR / EN / IT) parliamentary theme tagger using
dictionnaire_thematiques_parlement.xlsx (10 themes x 50 terms).
"""
import re
from pathlib import Path
from typing import Dict, List, Tuple
import openpyxl
import pandas as pd

from src.config import SOURCE_COL, SOURCE_TO_LANG, TEXT_COL

LANG_COL_INDEX = {"fr": 1, "en": 2, "it": 3}


def load_theme_dictionary(xlsx_path: Path) -> Dict[str, Dict[str, List[Tuple[str, bool]]]]:
    """
    Parse dictionnaire_thematiques_parlement.xlsx.

    Returns:
        {theme_name: {lang: [(term_lower, is_polysemous), ...]}}
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    themes: Dict[str, Dict[str, List[Tuple[str, bool]]]] = {}
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        themes[sheet_name] = {"fr": [], "en": [], "it": []}
        for row in ws.iter_rows(min_row=3, values_only=True):
            if row[0] is None:
                continue
            is_poly = str(row[5]).strip().lower() == "oui" if len(row) > 5 and row[5] else False
            for lang, col_idx in LANG_COL_INDEX.items():
                term = row[col_idx]
                if term and str(term).strip():
                    themes[sheet_name][lang].append((str(term).strip().lower(), is_poly))
    return themes


def compile_theme_patterns(
    themes: Dict[str, Dict[str, List[Tuple[str, bool]]]],
    exclude_polysemous: bool = True,
) -> Dict[str, Dict[str, re.Pattern]]:
    """Compile one fast word-boundary regex per (theme, language)."""
    compiled: Dict[str, Dict[str, re.Pattern]] = {}
    for theme, lang_map in themes.items():
        compiled[theme] = {}
        for lang, entries in lang_map.items():
            terms = [
                re.escape(term)
                for term, is_poly in entries
                if not (exclude_polysemous and is_poly)
            ]
            pattern = r"\b(?:" + "|".join(terms) + r")\b" if terms else r"(?!x)x"
            compiled[theme][lang] = re.compile(pattern, flags=re.IGNORECASE)
    return compiled


def tag_speeches(
    df: pd.DataFrame,
    xlsx_path: Path,
    exclude_polysemous: bool = True,
) -> pd.DataFrame:
    """Add binary/count columns for each of the 10 parliamentary themes."""
    themes = load_theme_dictionary(xlsx_path)
    patterns = compile_theme_patterns(themes, exclude_polysemous=exclude_polysemous)

    langs = df[SOURCE_COL].map(SOURCE_TO_LANG).fillna("en")
    texts = df[TEXT_COL].fillna("").astype(str)
    out = pd.DataFrame(index=df.index)

    for theme, lang_patterns in patterns.items():
        col_name = "theme_" + theme[:2]
        hits = pd.Series(0, index=df.index, dtype="int16")
        for lang, pat in lang_patterns.items():
            mask = langs == lang
            if mask.any():
                hits.loc[mask] = texts.loc[mask].str.count(pat).astype("int16")
        out[col_name] = hits
    return out

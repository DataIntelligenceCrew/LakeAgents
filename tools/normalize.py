"""Heuristic value normalization shared by query tables and lake tables.

The rules are intentionally generic. They do not use gold alignments such as
``col_to_embed`` or ``yago3_col_to_embed``.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

_WHITESPACE_RE = re.compile(r"\s+")
_DATE_RE = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"
)


def normalize_value(value: Any) -> Any:
    """Normalize one cell with lake-agnostic heuristics.

    Steps:
    - keep missing values as missing
    - stringify, strip, lowercase
    - drop YAGO/YADL wrappers such as ``<...>``
    - turn underscores into spaces
    - collapse repeated whitespace
    - canonicalize integers / floats
    - canonicalize date-like strings to YYYY-MM-DD
    """
    if value is None or pd.isna(value):
        return pd.NA

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    text = str(value).strip()
    if not text:
        return pd.NA

    text = text.replace("<", "").replace(">", "")
    text = text.replace("_", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    if not text:
        return pd.NA

    if _DATE_RE.match(text):
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.notna(parsed):
            return parsed.strftime("%Y-%m-%d")

    try:
        number = float(text)
        if number == int(number):
            return str(int(number))
        return str(number)
    except (ValueError, TypeError, OverflowError):
        return text


def normalize_series(series: pd.Series) -> pd.Series:
    """Normalize every value in a column."""
    return series.map(normalize_value).astype("string")


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize every column and keep the original column names."""
    out = df.copy()
    for column in out.columns:
        out[column] = normalize_series(out[column])
    return out

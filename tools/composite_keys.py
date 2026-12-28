"""County joins use a state-qualified key when the query table has a state column."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from tools.normalize import normalize_value


def normalize_key(value) -> str:
    if value is None:
        return ""
    normalized = normalize_value(value)
    if normalized is None:
        return ""
    text = str(normalized).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text

COUNTY_STATE_COLUMNS = {
    "housing_prices-open_data": "StateName",
    "us_accidents-open_data": "State",
    "us_elections-open_data": "state",
    "us_elections_dem-open_data": "state",
}
COUNTY_JOIN_COLUMNS = {"County", "county_name"}


def state_column_for(query_table: str, join_column: str, columns) -> Optional[str]:
    if join_column not in COUNTY_JOIN_COLUMNS:
        return None
    state_column = COUNTY_STATE_COLUMNS.get(query_table)
    if state_column and state_column in columns:
        return state_column
    return None


def query_join_values(query_df: pd.DataFrame, query_table: str, join_column: str) -> List[str]:
    state_column = state_column_for(query_table, join_column, query_df.columns)
    if state_column is None:
        return ["" if pd.isna(value) else str(value) for value in query_df[join_column].tolist()]
    values = []
    for state, county in zip(query_df[state_column].tolist(), query_df[join_column].tolist()):
        state_key = normalize_key(state)
        county_key = normalize_key(county)
        if state_key and county_key:
            values.append(f"{state_key}|{county_key}")
        else:
            values.append("")
    return values

#!/usr/bin/env python3
"""Join LLM-selected lake tables onto query tables and evaluate prediction.

The current RAG + LLM summary is the selection source. If a generated
join-key adjuster exists for a selected pair, the join uses that adjuster.
Otherwise both sides use the same heuristic normalize rules.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.join_key_adjust import find_adjust_file, load_adjusters
from tools.normalize import normalize_value

QUERY_DIR = ROOT / "data" / "source_tables" / "open_data_us"
CANDIDATE_DIR = ROOT / "binary_update"
SELECTION_SUMMARY = ROOT / "result" / "rag_llm_results" / "summary.json"
ADJUST_DIR = ROOT / "result" / "join_key_adjust"
OUTPUT_DIR = ROOT / "result" / "regression_results"
RANDOM_STATE = 42

DROP_QUERY_COLS = {
    "target",
    "col_to_embed",
    "yago3_col_to_embed",
}

TASKS = {
    "company_employees-open_data": {"join": "name", "task": "regression"},
    "housing_prices-open_data": {"join": "County", "task": "regression"},
    "movies-open_data": {"join": "title", "task": "regression"},
    "movies_vote-open_data": {"join": "title", "task": "regression"},
    "schools-open_data": {"join": "School Name", "task": "classification"},
    "us_accidents-open_data": {"join": "County", "task": "regression"},
    "us_elections-open_data": {"join": "county_name", "task": "regression"},
    "us_elections_dem-open_data": {"join": "county_name", "task": "regression"},
}


def normalize_key(value) -> str:
    normalized = normalize_value(value)
    if normalized is None or (isinstance(normalized, float) and np.isnan(normalized)) or pd.isna(normalized):
        return ""
    return str(normalized)


def load_query(query_table: str) -> pd.DataFrame:
    path = QUERY_DIR / f"{query_table}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    csv_path = QUERY_DIR / f"{query_table}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(query_table)


def aggregate_candidate(
    table_name: str,
    join_column_name: str,
    candidate_adjust=None,
) -> pd.DataFrame:
    df = pd.read_parquet(CANDIDATE_DIR / f"{table_name}.parquet")
    if join_column_name not in df.columns:
        raise KeyError(f"{join_column_name} not in {table_name}")
    feature_cols = [c for c in df.columns if c != join_column_name]
    work = df.copy()
    if candidate_adjust is None:
        work["_keys"] = work[join_column_name].map(lambda value: [normalize_key(value)] if normalize_key(value) else [])
    else:
        work["_keys"] = work[join_column_name].map(candidate_adjust)
    work = work.explode("_keys").dropna(subset=["_keys"])
    work = work[work["_keys"] != ""]
    grouped = work.groupby("_keys", dropna=False)
    out = pd.DataFrame({"_join_key": grouped.size().index, f"{table_name}__match_count": grouped.size().values})
    for col in feature_cols:
        numeric = pd.to_numeric(work[col], errors="coerce")
        if numeric.notna().mean() >= 0.8:
            tmp = work[["_keys"]].copy()
            tmp["_num"] = numeric
            stats = tmp.groupby("_keys")["_num"].agg(["mean", "std"])
            out[f"{table_name}__{col}__mean"] = stats["mean"].values
            out[f"{table_name}__{col}__std"] = stats["std"].fillna(0).values
        else:
            nunique = grouped[col].nunique()
            out[f"{table_name}__{col}__nunique"] = nunique.values
    return out


def load_pair_adjusters(query_table: str, join_column: str, table_name: str, column_name: str):
    path = find_adjust_file(ADJUST_DIR, query_table, join_column, table_name, column_name)
    if path is None:
        return None, None
    return load_adjusters(path)


def join_tables(
    query_df: pd.DataFrame,
    join_column: str,
    tables: Iterable[Tuple[str, str]],
    query_table: Optional[str] = None,
) -> pd.DataFrame:
    merged = query_df.copy()
    merged["_row_id"] = range(len(merged))
    for table_name, cand_col in tables:
        query_adjust = None
        candidate_adjust = None
        if query_table:
            query_adjust, candidate_adjust = load_pair_adjusters(
                query_table, join_column, table_name, cand_col
            )
        left = merged[["_row_id"]].copy()
        if query_adjust is None:
            left["_join_key"] = merged[join_column].map(normalize_key)
        else:
            left["_join_key"] = merged[join_column].map(query_adjust)
            left = left.explode("_join_key")
        agg = aggregate_candidate(table_name, cand_col, candidate_adjust)
        joined = left.merge(agg, on="_join_key", how="left")
        feature_cols = [c for c in agg.columns if c != "_join_key"]
        reduced = joined.groupby("_row_id", dropna=False)[feature_cols].first()
        for col in feature_cols:
            merged[col] = merged["_row_id"].map(reduced[col])
    return merged.drop(columns=["_row_id"])


def prepare_xy(df: pd.DataFrame, task: str):
    y = df["target"]
    X = df.drop(columns=[c for c in DROP_QUERY_COLS if c in df.columns])
    return X, y


def evaluate(df: pd.DataFrame, task: str) -> Dict[str, float]:
    X, y = prepare_xy(df, task)
    stratify = y if task == "classification" and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    if task == "classification":
        model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        metric_name = "f1"
    else:
        model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        metric_name = "r2"
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    score = f1_score(y_test, pred, average="binary") if task == "classification" else r2_score(y_test, pred)
    return {
        "metric": metric_name,
        "score": round(float(score), 4),
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
    }


def llm_selections() -> Dict[str, List[Tuple[str, str]]]:
    payload = json.loads(SELECTION_SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for item in payload["results"]:
        selected = [(x["table_name"], x["column_name"]) for x in item.get("selected") or []]
        if selected:
            out[item["query_table"]] = selected
    return out


def run_one(query_table: str, join_column: str, task: str, tables: List[Tuple[str, str]], label: str) -> Dict:
    query_df = load_query(query_table)
    if tables:
        used = join_tables(query_df, join_column, tables, query_table=query_table)
        match_cols = [c for c in used.columns if c.endswith("__match_count")]
        matched_rows = int((used[match_cols].fillna(0).sum(axis=1) > 0).sum()) if match_cols else 0
    else:
        used = query_df
        matched_rows = 0
    metrics = evaluate(used, task)
    result = {
        "label": label,
        "query_table": query_table,
        "join_column": join_column,
        "task": task,
        "tables": [{"table_name": t, "column_name": c} for t, c in tables],
        "matched_rows": matched_rows,
        **metrics,
    }
    print(
        f"{label:16} {query_table:32} {metrics['metric']}={metrics['score']:.4f} "
        f"features={metrics['n_features']} matched_rows={matched_rows}"
    )
    return result


def main() -> None:
    results = []
    selected = llm_selections()

    print("=== baseline: query table only ===")
    for query_table, spec in TASKS.items():
        results.append(run_one(query_table, spec["join"], spec["task"], [], "baseline"))

    print("\n=== RAG + LLM selected tables ===")
    if not selected:
        print("LLM selected no tables.")
    for query_table, tables in selected.items():
        spec = TASKS[query_table]
        results.append(run_one(query_table, spec["join"], spec["task"], tables, "rag_llm"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "regression_summary.json"
    out_csv = OUTPUT_DIR / "regression_summary.csv"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()

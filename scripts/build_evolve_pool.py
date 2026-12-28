#!/usr/bin/env python3
"""Build the expanded augment pool and the join-key pairs that still need adjustment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.column_candidates import sketch_selected_pairs
from tools.composite_keys import query_join_values, state_column_for
from tools.join_key_adjust import key_overlap
from tools.join_selection import load_table, normalize_key, resolve_query_path

DEFAULT_TASKS = {
    "company_employees-open_data": "name",
    "housing_prices-open_data": "County",
    "movies-open_data": "title",
    "movies_vote-open_data": "title",
    "schools-open_data": "School Name",
    "schools": "School Name",
    "us_accidents-open_data": "County",
    "us_elections-open_data": "county_name",
    "us_elections_dem-open_data": "county_name",
}


def pair(table_name: str, column_name: str, source: str) -> dict:
    return {"table_name": table_name, "column_name": column_name, "source": source}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-dir", type=Path, required=True)
    parser.add_argument("--rag-llm-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--query-table-dir", type=Path, default=ROOT / "data" / "source_tables" / "open_data_us")
    parser.add_argument("--candidate-table-dir", type=Path, default=ROOT / "binary_update")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pool_results = []
    adjust_results = []
    for query_table, join_column in DEFAULT_TASKS.items():
        rag = json.loads((args.rag_dir / f"{query_table}__{join_column}.json").read_text(encoding="utf-8"))
        rag_llm = json.loads((args.rag_llm_dir / f"{query_table}__{join_column}.json").read_text(encoding="utf-8"))
        sketch_pairs = sketch_selected_pairs(
            query_table,
            join_column,
            ROOT / "data" / "sketches" / "query",
            ROOT / "data" / "sketches" / "candidates",
            30,
        )
        extras = []
        seen = {(item["table_name"], item["column_name"]) for item in sketch_pairs}
        for source, hits in (
            ("target_search", rag.get("target_hits") or []),
            ("rag", rag.get("rag_hits") or []),
            ("leftover_llm", rag_llm.get("selected") or []),
        ):
            for hit in hits:
                key = (hit.get("table_name"), hit.get("column_name"))
                if not key[0] or not key[1] or key in seen:
                    continue
                seen.add(key)
                extras.append(pair(str(key[0]), str(key[1]), source))
        pool_results.append(
            {
                "query_table": query_table,
                "join_column": join_column,
                "selected": rag_llm.get("selected") or [],
                "pool_pairs": extras,
            }
        )

        query_df = load_table(resolve_query_path(args.query_table_dir, query_table))
        query_values = query_join_values(query_df, query_table, join_column)
        query_keys = [[normalize_key(value)] if normalize_key(value) else [] for value in query_values]
        county_task = state_column_for(query_table, join_column, query_df.columns) is not None
        needed = []
        for item in sketch_pairs + extras:
            candidate_path = args.candidate_table_dir / f"{item['table_name']}.parquet"
            candidate_series = pd.read_parquet(candidate_path, columns=[item["column_name"]])[item["column_name"]]
            candidate_keys = [
                [normalize_key(value)] if normalize_key(value) else []
                for value in candidate_series.tolist()
            ]
            overlap = key_overlap(query_keys, candidate_keys)
            hit_rate = overlap["query_rows_hit"] / max(len(query_df), 1)
            if county_task or hit_rate < 0.5:
                needed.append(item)
        adjust_results.append(
            {
                "query_table": query_table,
                "join_column": join_column,
                "selected": needed,
            }
        )
        print(
            f"{query_table}: sketch={len(sketch_pairs)} extra={len(extras)} "
            f"adjust={len(needed)} county={county_task}"
        )

    (args.output_dir / "pool_summary.json").write_text(
        json.dumps({"results": pool_results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "adjust_summary.json").write_text(
        json.dumps({"results": adjust_results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

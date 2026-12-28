#!/usr/bin/env python3
"""Retrieve top-20 remaining candidate columns with metadata RAG.

Bottom-k is used first to take a sketch pool. Exact match is skipped.
The remaining tables are searched at column level with:
table name, table description, column name, column description.

This retrieval step does not need an LLM API key.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.metadata_rag import (
    DEFAULT_TOP_K,
    load_table_metadata,
    retrieve_top_columns,
)
from tools.sketch import load_sketch_file, rank_candidate_columns, sketch_hashes

DEFAULT_QUERY_METADATA_DIR = ROOT / "data" / "metadata" / "query"
DEFAULT_CANDIDATE_METADATA_DIR = ROOT / "data" / "metadata" / "yadl_binary"
DEFAULT_QUERY_SKETCH_DIR = ROOT / "data" / "sketches" / "query"
DEFAULT_CANDIDATE_SKETCH_DIR = ROOT / "data" / "sketches" / "candidates"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "rag_results"
DEFAULT_SKETCH_TOP_K = 30

DEFAULT_JOIN_COLUMNS = {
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


def sketch_selected_tables(
    query_table: str,
    join_column: str,
    query_sketch_dir: Path,
    candidate_sketch_dir: Path,
    sketch_top_k: int,
) -> list[str]:
    query_sketch_path = query_sketch_dir / f"{query_table}.json"
    payload = load_sketch_file(query_sketch_path)
    ranked = rank_candidate_columns(
        sketch_hashes(payload, join_column),
        candidate_sketch_dir,
        top_k=sketch_top_k,
    )
    tables = []
    seen = set()
    for item in ranked:
        table_name = Path(item["table"]).stem
        if table_name not in seen:
            seen.add(table_name)
            tables.append(table_name)
    return tables


def run_one(
    query_table: str,
    join_column: str,
    args: argparse.Namespace,
) -> dict:
    query_metadata = load_table_metadata(args.query_metadata_dir / f"{query_table}.json")
    sketch_tables = sketch_selected_tables(
        query_table,
        join_column,
        args.query_sketch_dir,
        args.candidate_sketch_dir,
        args.sketch_top_k,
    )
    hits = retrieve_top_columns(
        query_metadata=query_metadata,
        join_column=join_column,
        candidate_metadata_dir=args.candidate_metadata_dir,
        top_k=args.top_k,
        exclude_tables=sketch_tables,
    )
    target_hits = retrieve_top_columns(
        query_metadata=query_metadata,
        join_column=join_column,
        candidate_metadata_dir=args.candidate_metadata_dir,
        top_k=args.target_top_k,
        exclude_tables=sketch_tables,
        query_text=str(query_metadata.get("table_description") or ""),
    )
    result = {
        "query_table": query_table,
        "join_column": join_column,
        "sketch_top_k": args.sketch_top_k,
        "sketch_tables": sketch_tables,
        "rag_top_k": args.top_k,
        "rag_hits": hits,
        "target_top_k": args.target_top_k,
        "target_hits": target_hits,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{query_table}__{join_column}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{query_table} | join={join_column} | sketch_tables={len(sketch_tables)} | rag_hits={len(hits)}")
    for hit in hits[:8]:
        print(f"  {hit['rank']:2} {hit['score']:7.3f}  {hit['table_name']:32} {hit['column_name']}")
    print(f"Wrote {out_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metadata RAG retrieval for remaining candidate columns.")
    parser.add_argument("--query-table", default=None)
    parser.add_argument("--join-column", default=None)
    parser.add_argument("--query-metadata-dir", type=Path, default=DEFAULT_QUERY_METADATA_DIR)
    parser.add_argument("--candidate-metadata-dir", type=Path, default=DEFAULT_CANDIDATE_METADATA_DIR)
    parser.add_argument("--query-sketch-dir", type=Path, default=DEFAULT_QUERY_SKETCH_DIR)
    parser.add_argument("--candidate-sketch-dir", type=Path, default=DEFAULT_CANDIDATE_SKETCH_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--target-top-k", type=int, default=20)
    parser.add_argument("--sketch-top-k", type=int, default=DEFAULT_SKETCH_TOP_K)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.query_table:
        join_column = args.join_column or DEFAULT_JOIN_COLUMNS.get(args.query_table)
        if not join_column:
            raise SystemExit("Provide --join-column for this query table.")
        run_one(args.query_table, join_column, args)
        return

    summaries = []
    for query_table, join_column in DEFAULT_JOIN_COLUMNS.items():
        result = run_one(query_table, join_column, args)
        summaries.append(
            {
                "query_table": query_table,
                "join_column": join_column,
                "sketch_tables": result["sketch_tables"],
                "rag_top_columns": [
                    {
                        "rank": hit["rank"],
                        "table_name": hit["table_name"],
                        "column_name": hit["column_name"],
                        "score": hit["score"],
                    }
                    for hit in result["rag_hits"]
                ],
            }
        )
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()

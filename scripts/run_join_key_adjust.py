#!/usr/bin/env python3
"""Generate hardcoded join-key adjustments after table and join-column selection.

For each selected table and join column, the model sees sample values from both
sides and writes deterministic adjust_query_key / adjust_candidate_key functions.
The later join step uses these functions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_rag_llm_selection import DEFAULT_MODEL, call_llm
from tools.composite_keys import query_join_values
from tools.join_key_adjust import (
    adjust_file_name,
    apply_adjuster,
    key_overlap,
    load_adjusters,
    strip_code_fence,
)
from tools.metadata_rag import load_table_metadata

DEFAULT_SELECTION_SUMMARY = ROOT / "result" / "rag_llm_results" / "summary.json"
DEFAULT_QUERY_METADATA_DIR = ROOT / "data" / "metadata" / "query"
DEFAULT_CANDIDATE_METADATA_DIR = ROOT / "data" / "metadata" / "yadl_binary"
DEFAULT_QUERY_TABLE_DIR = ROOT / "data" / "source_tables" / "open_data_us"
DEFAULT_CANDIDATE_TABLE_DIR = ROOT / "binary_update"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "join_key_adjust"
DEFAULT_PROMPT_FILE = ROOT / "prompt" / "join_key_adjust_prompt.txt"
SAMPLE_N = 12


def resolve_query_table_path(query_table_dir: Path, query_table: str) -> Path:
    candidates = [
        query_table_dir / f"{query_table}.parquet",
        query_table_dir / f"{query_table}.csv",
        ROOT / "data" / "normalized" / "query" / f"{query_table}.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Query table not found: {query_table}")


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def sample_values(series: pd.Series, n: int = SAMPLE_N) -> List[str]:
    values = []
    seen = set()

    def add_from(items, limit: int) -> None:
        for value in items:
            if len(values) >= limit:
                return
            text = str(value).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            values.append(text)

    series = series.dropna().astype(str)
    county_like = series[series.str.contains(r"county|parish|borough", case=False, regex=True)]
    add_from(series, max(n // 2, 1))
    add_from(county_like, n)
    add_from(series, n)
    return values


def column_description(metadata: Dict[str, Any], column_name: str) -> str:
    for column in metadata.get("columns") or []:
        if str(column.get("column_name") or "") == column_name:
            return str(column.get("column_description") or "")
    return ""


def build_user_prompt(
    query_fields: Dict[str, str],
    query_samples: List[str],
    candidate_fields: Dict[str, str],
    candidate_samples: List[str],
) -> str:
    lines = [
        "Query table:",
        f"table_name: {query_fields['table_name']}",
        f"table_description: {query_fields['table_description']}",
        f"column_name: {query_fields['column_name']}",
        f"column_description: {query_fields['column_description']}",
        "sample values:",
    ]
    for idx, value in enumerate(query_samples, start=1):
        lines.append(f"{idx}. {value}")
    lines.extend(
        [
            "",
            "Selected candidate:",
            f"table_name: {candidate_fields['table_name']}",
            f"table_description: {candidate_fields['table_description']}",
            f"column_name: {candidate_fields['column_name']}",
            f"column_description: {candidate_fields['column_description']}",
            "sample values:",
        ]
    )
    for idx, value in enumerate(candidate_samples, start=1):
        lines.append(f"{idx}. {value}")
    return "\n".join(lines)


def run_one_selection(
    query_table: str,
    join_column: str,
    table_name: str,
    column_name: str,
    args: argparse.Namespace,
    system_prompt: str,
) -> Dict[str, Any]:
    query_metadata = load_table_metadata(args.query_metadata_dir / f"{query_table}.json")
    candidate_metadata = load_table_metadata(args.candidate_metadata_dir / f"{table_name}.json")
    query_df = load_table(resolve_query_table_path(args.query_table_dir, query_table))
    candidate_df = load_table(args.candidate_table_dir / f"{table_name}.parquet")
    if join_column not in query_df.columns:
        raise KeyError(f"{join_column} not in {query_table}")
    if column_name not in candidate_df.columns:
        raise KeyError(f"{column_name} not in {table_name}")

    query_fields = {
        "table_name": str(query_metadata.get("table_name") or query_table),
        "table_description": str(query_metadata.get("table_description") or ""),
        "column_name": join_column,
        "column_description": column_description(query_metadata, join_column),
    }
    candidate_fields = {
        "table_name": table_name,
        "table_description": str(candidate_metadata.get("table_description") or ""),
        "column_name": column_name,
        "column_description": column_description(candidate_metadata, column_name),
    }
    query_samples = sample_values(pd.Series(query_join_values(query_df, query_table, join_column)))
    candidate_samples = sample_values(candidate_df[column_name])
    user_prompt = build_user_prompt(query_fields, query_samples, candidate_fields, candidate_samples)
    llm_result = call_llm(
        system_prompt,
        user_prompt,
        args.model,
        args.timeout,
        parse_selection_json=False,
        max_tokens=2048,
    )
    code = strip_code_fence(llm_result["raw_text"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    code_path = args.output_dir / adjust_file_name(query_table, join_column, table_name, column_name)
    code_path.write_text(code + "\n", encoding="utf-8")

    query_fn, candidate_fn = load_adjusters(code_path)
    overlap = key_overlap(
        apply_adjuster(pd.Series(query_join_values(query_df, query_table, join_column)), query_fn),
        apply_adjuster(candidate_df[column_name], candidate_fn),
    )
    result = {
        "query_table": query_table,
        "join_column": join_column,
        "table_name": table_name,
        "column_name": column_name,
        "code_path": str(code_path),
        "query_samples": query_samples,
        "candidate_samples": candidate_samples,
        "elapsed_seconds": llm_result["elapsed_seconds"],
        "usage": llm_result["usage"],
        "overlap": overlap,
        "code": code,
    }
    meta_path = code_path.with_suffix(".json")
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{query_table} | {table_name}.{column_name} | "
        f"overlap_keys={overlap['overlap_keys']} query_rows_hit={overlap['query_rows_hit']} | "
        f"time={result['elapsed_seconds']:.3f}s | "
        f"in={result['usage']['input_tokens']} out={result['usage']['output_tokens']} "
        f"total={result['usage']['total_tokens']}"
    )
    print(f"Wrote {code_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate hardcoded join-key adjustments.")
    parser.add_argument("--selection-summary", type=Path, default=DEFAULT_SELECTION_SUMMARY)
    parser.add_argument("--query-metadata-dir", type=Path, default=DEFAULT_QUERY_METADATA_DIR)
    parser.add_argument("--candidate-metadata-dir", type=Path, default=DEFAULT_CANDIDATE_METADATA_DIR)
    parser.add_argument("--query-table-dir", type=Path, default=DEFAULT_QUERY_TABLE_DIR)
    parser.add_argument("--candidate-table-dir", type=Path, default=DEFAULT_CANDIDATE_TABLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--query-table", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    payload = json.loads(args.selection_summary.read_text(encoding="utf-8"))
    results = []
    total_elapsed = 0.0
    total_input = 0
    total_output = 0
    for item in payload.get("results") or []:
        query_table = item["query_table"]
        if args.query_table and query_table != args.query_table:
            continue
        join_column = item["join_column"]
        selected = item.get("selected") or []
        if not selected:
            print(f"{query_table} | no selected tables")
            continue
        for sel in selected:
            existing = args.output_dir / adjust_file_name(
                query_table, join_column, sel["table_name"], sel["column_name"]
            ).replace(".py", ".json")
            if args.resume and existing.exists():
                print(f"{query_table} | {sel['table_name']}.{sel['column_name']} | resume skip")
                results.append(json.loads(existing.read_text(encoding="utf-8")))
                continue
            result = run_one_selection(
                query_table,
                join_column,
                sel["table_name"],
                sel["column_name"],
                args,
                system_prompt,
            )
            results.append(result)
            usage = result["usage"]
            total_elapsed += float(result["elapsed_seconds"])
            total_input += int(usage["input_tokens"])
            total_output += int(usage["output_tokens"])

    summary = {
        "model": args.model,
        "n_adjustments": len(results),
        "total_elapsed_seconds": round(total_elapsed, 3),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "results": [
            {
                "query_table": item["query_table"],
                "join_column": item["join_column"],
                "table_name": item["table_name"],
                "column_name": item["column_name"],
                "code_path": item["code_path"],
                "overlap": item["overlap"],
                "elapsed_seconds": item["elapsed_seconds"],
                "usage": item["usage"],
            }
            for item in results
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nAdjustments={len(results)} time={summary['total_elapsed_seconds']:.3f}s | "
        f"in={total_input} out={total_output} total={total_input + total_output}"
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Normalize every column of query tables and candidate lake tables.

Query tables default to the non-depleted Open Data US source tables, so the
experiment starts from the original keys rather than paper-aligned keys.

Examples:
  python scripts/normalize_tables.py

  python scripts/normalize_tables.py \
      --query-dir data/source_tables/open_data_us \
      --candidate-dir binary_update \
      --output-dir data/normalized
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.normalize import normalize_dataframe

TABLE_SUFFIXES = {".parquet", ".csv"}
DEFAULT_QUERY_DIR = ROOT / "data" / "source_tables" / "open_data_us"
DEFAULT_CANDIDATE_DIR = ROOT / "binary_update"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "normalized"


def is_depleted_table(path: Path) -> bool:
    return "depleted" in path.name.lower()


def iter_table_files(directory: Path, skip_depleted: bool) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TABLE_SUFFIXES:
            continue
        if skip_depleted and is_depleted_table(path):
            continue
        files.append(path)
    return files


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def output_name(path: Path) -> str:
    return f"{path.stem}.parquet"


def normalize_files(
    files: Iterable[Path],
    output_dir: Path,
    role: str,
) -> List[dict]:
    records = []
    files = list(files)
    if not files:
        print(f"No {role} tables found.")
        return records

    print(f"Normalizing {len(files)} {role} tables -> {output_dir}")
    for index, path in enumerate(files, start=1):
        df = read_table(path)
        normalized = normalize_dataframe(df)
        out_path = output_dir / output_name(path)
        write_table(normalized, out_path)
        record = {
            "role": role,
            "source": str(path),
            "output": str(out_path),
            "rows": int(len(normalized)),
            "columns": list(normalized.columns),
        }
        records.append(record)
        print(
            f"  [{index}/{len(files)}] {path.name}: "
            f"{normalized.shape[0]} rows, {normalized.shape[1]} cols"
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize every column of query and candidate tables."
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=DEFAULT_QUERY_DIR,
        help="Directory of non-depleted query tables.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_DIR,
        help="Directory of candidate lake tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for normalized parquet outputs.",
    )
    parser.add_argument(
        "--skip-query",
        action="store_true",
        help="Skip query-table normalization.",
    )
    parser.add_argument(
        "--skip-candidates",
        action="store_true",
        help="Skip candidate-table normalization.",
    )
    parser.add_argument(
        "--keep-depleted-query",
        action="store_true",
        help="Also normalize depleted query tables. Default is to skip them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    query_out = output_dir / "query"
    candidate_out = output_dir / "candidates"
    records = []

    if not args.skip_query:
        query_files = iter_table_files(
            args.query_dir,
            skip_depleted=not args.keep_depleted_query,
        )
        records.extend(normalize_files(query_files, query_out, "query"))

    if not args.skip_candidates:
        candidate_files = iter_table_files(args.candidate_dir, skip_depleted=False)
        records.extend(normalize_files(candidate_files, candidate_out, "candidate"))

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    print(f"Normalized tables: {len(records)}")


if __name__ == "__main__":
    main()

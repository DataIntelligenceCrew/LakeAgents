#!/usr/bin/env python3
"""Build bottom-k sketches for every column of normalized query and candidate tables.

Examples:
  python scripts/sketch_tables.py

  python scripts/sketch_tables.py \
      --query-dir data/normalized/query \
      --candidate-dir data/normalized/candidates \
      --output-dir data/sketches
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sketch import (
    DEFAULT_SKETCH_K,
    SKETCH_K_MAX,
    SKETCH_RATIO,
    bottom_k_sketch_df_with_samples,
)

TABLE_SUFFIXES = {".parquet", ".csv"}
DEFAULT_QUERY_DIR = ROOT / "data" / "normalized" / "query"
DEFAULT_CANDIDATE_DIR = ROOT / "data" / "normalized" / "candidates"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "sketches"


def iter_table_files(directory: Path) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in TABLE_SUFFIXES:
            files.append(path)
    return files


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def sketch_to_jsonable(sketch_map: dict) -> dict:
    payload = {}
    for column, (hashes, values, name) in sketch_map.items():
        payload[column] = {
            "column": name or column,
            "k": int(len(hashes)),
            "hashes": [float(x) for x in np.asarray(hashes).tolist()],
            "values": [None if pd.isna(v) else str(v) for v in values],
        }
    return payload


def sketch_files(
    files: Iterable[Path],
    output_dir: Path,
    role: str,
    k: int,
    ratio: float | None,
    k_max: int,
) -> List[dict]:
    records = []
    files = list(files)
    if not files:
        print(f"No {role} tables found.")
        return records

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sketching {len(files)} {role} tables -> {output_dir}")
    for index, path in enumerate(files, start=1):
        df = read_table(path)
        sketches = bottom_k_sketch_df_with_samples(
            df,
            k=k,
            ratio=ratio,
            k_max=k_max,
        )
        out_path = output_dir / f"{path.stem}.json"
        payload = {
            "role": role,
            "source": str(path),
            "rows": int(len(df)),
            "columns": sketch_to_jsonable(sketches),
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        record = {
            "role": role,
            "source": str(path),
            "output": str(out_path),
            "rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "sketch_sizes": {
                column: int(len(hashes))
                for column, (hashes, _, _) in sketches.items()
            },
        }
        records.append(record)
        print(
            f"  [{index}/{len(files)}] {path.name}: "
            f"{df.shape[0]} rows, {df.shape[1]} cols"
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sketch every column of normalized query and candidate tables."
    )
    parser.add_argument("--query-dir", type=Path, default=DEFAULT_QUERY_DIR)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=DEFAULT_SKETCH_K)
    parser.add_argument("--ratio", type=float, default=SKETCH_RATIO)
    parser.add_argument("--k-max", type=int, default=SKETCH_K_MAX)
    parser.add_argument(
        "--fixed-k",
        action="store_true",
        help="Use a fixed k and ignore --ratio.",
    )
    parser.add_argument("--skip-query", action="store_true")
    parser.add_argument("--skip-candidates", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratio = None if args.fixed_k else args.ratio
    records = []

    if not args.skip_query:
        query_files = iter_table_files(args.query_dir)
        records.extend(
            sketch_files(
                query_files,
                args.output_dir / "query",
                "query",
                k=args.k,
                ratio=ratio,
                k_max=args.k_max,
            )
        )

    if not args.skip_candidates:
        candidate_files = iter_table_files(args.candidate_dir)
        records.extend(
            sketch_files(
                candidate_files,
                args.output_dir / "candidates",
                "candidate",
                k=args.k,
                ratio=ratio,
                k_max=args.k_max,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    print(f"Sketched tables: {len(records)}")


if __name__ == "__main__":
    main()

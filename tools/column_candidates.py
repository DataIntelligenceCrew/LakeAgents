"""Split selected tables into join-column + single candidate-column units.

The split is a training-time view of each selected table. The LLM sees only
table and column descriptions for these units, never cell values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

GOLD_COLUMNS = {
    "target",
    "col_to_embed",
    "yago3_col_to_embed",
}


def column_description(metadata: Dict[str, Any], column_name: str) -> str:
    for column in metadata.get("columns") or []:
        if str(column.get("column_name") or "") == column_name:
            return str(column.get("column_description") or "")
    return ""


def table_columns(table_path: Path) -> List[str]:
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        return list(pd.read_csv(table_path, nrows=0).columns)
    try:
        import pyarrow.parquet as pq

        return list(pq.read_schema(table_path).names)
    except Exception:
        return list(pd.read_parquet(table_path).columns)


def candidate_id(table_name: str, join_column: str, candidate_column: str) -> str:
    return f"{table_name}::{join_column}::{candidate_column}"


def split_selected_tables(
    selected: Sequence[Dict[str, Any]],
    candidate_dir: Path,
    candidate_metadata: Dict[str, Dict[str, Any]],
    retrieval_ranks: Optional[Dict[Tuple[str, str], int]] = None,
) -> List[Dict[str, Any]]:
    """Turn each selected (table, join column) into one unit per remaining column."""
    ranks = retrieval_ranks or {}
    units: List[Dict[str, Any]] = []
    seen = set()
    fallback_rank = 10**9

    for item in selected:
        table_name = str(item.get("table_name") or "").strip()
        join_column = str(item.get("column_name") or item.get("join_column") or "").strip()
        if not table_name or not join_column:
            continue
        table_path = candidate_dir / f"{table_name}.parquet"
        if not table_path.exists():
            csv_path = candidate_dir / f"{table_name}.csv"
            if csv_path.exists():
                table_path = csv_path
            else:
                raise FileNotFoundError(f"Candidate table not found: {table_name}")
        metadata = candidate_metadata.get(table_name) or {}
        feature_columns = [
            column
            for column in table_columns(table_path)
            if column != join_column and column not in GOLD_COLUMNS
        ]
        if item.get("retrieval_rank") is not None:
            rank = int(item["retrieval_rank"])
        else:
            rank = int(ranks.get((table_name, join_column), fallback_rank))
        for feature_column in feature_columns:
            unit_id = candidate_id(table_name, join_column, feature_column)
            if unit_id in seen:
                continue
            seen.add(unit_id)
            units.append(
                {
                    "candidate_id": unit_id,
                    "table_name": table_name,
                    "table_description": str(metadata.get("table_description") or ""),
                    "join_column": join_column,
                    "join_column_description": column_description(metadata, join_column),
                    "candidate_column": feature_column,
                    "candidate_column_description": column_description(metadata, feature_column),
                    "retrieval_rank": rank,
                    "source": str(item.get("source") or ""),
                }
            )
    units.sort(key=lambda unit: (unit["retrieval_rank"], unit["table_name"], unit["join_column"], unit["candidate_column"]))
    for index, unit in enumerate(units, start=1):
        unit["split_rank"] = index
    return units


def llm_candidate_view(units: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only names, descriptions, and retrieval rank for the LLM."""
    view = []
    for unit in units:
        view.append(
            {
                "candidate_id": unit["candidate_id"],
                "retrieval_rank": unit["retrieval_rank"],
                "table_name": unit["table_name"],
                "table_description": unit["table_description"],
                "join_column": unit["join_column"],
                "join_column_description": unit["join_column_description"],
                "candidate_column": unit["candidate_column"],
                "candidate_column_description": unit["candidate_column_description"],
            }
        )
    return view


def sketch_selected_pairs(
    query_table: str,
    join_column: str,
    query_sketch_dir: Path,
    candidate_sketch_dir: Path,
    sketch_top_k: int = 30,
) -> List[Dict[str, Any]]:
    """Return unique sketch-selected tables with the join column that ranked them."""
    from tools.sketch import load_sketch_file, rank_candidate_columns, sketch_hashes

    query_sketch_path = query_sketch_dir / f"{query_table}.json"
    payload = load_sketch_file(query_sketch_path)
    ranked = rank_candidate_columns(
        sketch_hashes(payload, join_column),
        candidate_sketch_dir,
        top_k=sketch_top_k,
    )
    pairs = []
    seen = set()
    for item in ranked:
        table_name = Path(item["table"]).stem
        if table_name in seen:
            continue
        seen.add(table_name)
        pairs.append(
            {
                "table_name": table_name,
                "column_name": item["column"],
                "source": "sketch",
                "sketch_containment": item.get("sketch_containment"),
            }
        )
    return pairs


def merge_selected_pairs(
    sketch_pairs: Sequence[Dict[str, Any]],
    leftover_pairs: Sequence[Dict[str, Any]],
    rag_ranks: Optional[Dict[Tuple[str, str], int]] = None,
) -> List[Dict[str, Any]]:
    """Keep sketch tables first, then leftover LLM selections that are new."""
    ranks = rag_ranks or {}
    merged: List[Dict[str, Any]] = []
    seen = set()
    for index, item in enumerate(sketch_pairs, start=1):
        table_name = str(item.get("table_name") or "").strip()
        join_column = str(item.get("column_name") or item.get("join_column") or "").strip()
        key = (table_name, join_column)
        if not table_name or not join_column or key in seen:
            continue
        seen.add(key)
        merged.append(
            {
                "table_name": table_name,
                "column_name": join_column,
                "source": "sketch",
                "retrieval_rank": index,
            }
        )
    offset = len(merged)
    for item in leftover_pairs:
        table_name = str(item.get("table_name") or "").strip()
        join_column = str(item.get("column_name") or item.get("join_column") or "").strip()
        key = (table_name, join_column)
        if not table_name or not join_column or key in seen:
            continue
        seen.add(key)
        rag_rank = int(ranks.get(key, 10**6))
        merged.append(
            {
                "table_name": table_name,
                "column_name": join_column,
                "source": str(item.get("source") or "leftover_llm"),
                "retrieval_rank": offset + rag_rank,
            }
        )
    return merged


def retrieval_rank_map(rag_hits: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], int]:
    ranks: Dict[Tuple[str, str], int] = {}
    for hit in rag_hits:
        table_name = str(hit.get("table_name") or "")
        column_name = str(hit.get("column_name") or "")
        if not table_name or not column_name:
            continue
        ranks[(table_name, column_name)] = int(hit.get("rank") or 10**9)
    return ranks

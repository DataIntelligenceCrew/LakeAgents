#!/usr/bin/env python3
"""Compare depleted query tables with the same tables after augmentation.

Depleted tables keep the join key and the target. The augment columns and the
aggregation, imputation, and prediction model come from the previous pipeline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_join_selection_agent import infer_task
from scripts.run_predict_pipeline_agent import load_join_selection_items
from tools.join_selection import load_table
from tools.predict_pipeline import PredictPipelineEngine

DEFAULT_QUERY_DIR = ROOT / "data" / "source_tables" / "open_data_us"
DEFAULT_CANDIDATE_DIR = ROOT / "binary_update"
DEFAULT_ADJUST_DIR = ROOT / "result" / "join_key_adjust"
DEFAULT_PIPELINE_SUMMARY = ROOT / "result" / "predict_pipeline" / "summary.json"
DEFAULT_JOIN_SELECTION_DIR = ROOT / "result" / "join_selection"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "predict_pipeline_depleted"

DEPLETED_FILES = {
    "company_employees-open_data": "company_employees-depleted_name-open_data.parquet",
    "housing_prices-open_data": "housing_prices-depleted_County-open_data.parquet",
    "movies-open_data": "movies-depleted_title-open_data.parquet",
    "movies_vote-open_data": "movies_vote-depleted_title-open_data.parquet",
    "us_accidents-open_data": "us_accidents-depleted_County-open_data.parquet",
    "us_elections-open_data": "us_elections-depleted_county_name-open_data.parquet",
    "us_elections_dem-open_data": "us_elections_dem-open_data-depleted.parquet",
}


def depleted_query(query_dir: Path, query_table: str, join_column: str):
    if query_table in {"schools", "schools-open_data"}:
        source = load_table(query_dir / "schools-open_data.parquet")
        frame = source[[join_column, "target"]].copy()
        return frame, "schools-open_data.parquet kept School Name and target"
    filename = DEPLETED_FILES[query_table]
    frame = load_table(query_dir / filename)
    return frame, filename


def main() -> None:
    pipeline = json.loads(DEFAULT_PIPELINE_SUMMARY.read_text(encoding="utf-8"))
    choices = {
        row["query_table"]: row["choice"]
        for row in pipeline.get("results") or []
        if row.get("choice")
    }
    items = load_join_selection_items(DEFAULT_JOIN_SELECTION_DIR, None)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs: List[Dict[str, Any]] = []

    for item in items:
        query_table = item["query_table"]
        join_column = item["join_column"]
        spec = infer_task(query_table, join_column)
        choice = choices[query_table]
        kept = item.get("kept_candidates") or []
        kept_ids = [str(row.get("candidate_id")) for row in kept if row.get("candidate_id")]
        query_df, source_name = depleted_query(DEFAULT_QUERY_DIR, query_table, join_column)
        engine = PredictPipelineEngine(
            query_df=query_df,
            query_join_column=join_column,
            task=spec["task"],
            candidates=kept,
            candidate_dir=DEFAULT_CANDIDATE_DIR,
            query_table=query_table,
            adjust_dir=DEFAULT_ADJUST_DIR,
        )
        before = engine.run_pipeline([], choice["aggregation"], choice["imputation"], choice["prediction_model"])
        after = engine.run_pipeline(kept_ids, choice["aggregation"], choice["imputation"], choice["prediction_model"])
        comparison = {
            "before_test": before["test"]["score"],
            "after_test": after["test"]["score"],
            "delta_test": round(float(after["test"]["score"]) - float(before["test"]["score"]), 4),
            "before_validation": before["validation"]["score"],
            "after_validation": after["validation"]["score"],
            "delta_validation": round(float(after["validation"]["score"]) - float(before["validation"]["score"]), 4),
        }
        result = {
            "query_table": query_table,
            "join_column": join_column,
            "task": spec["task"],
            "depleted_source": source_name,
            "depleted_columns": list(query_df.columns),
            "kept_candidate_ids": kept_ids,
            "choice": {
                "aggregation": choice["aggregation"],
                "imputation": choice["imputation"],
                "prediction_model": choice["prediction_model"],
            },
            "before_depleted": before,
            "after_augment": after,
            "comparison": comparison,
        }
        out_path = DEFAULT_OUTPUT_DIR / f"{query_table}__{join_column}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        outputs.append(
            {
                "query_table": query_table,
                "join_column": join_column,
                "depleted_source": source_name,
                "choice": result["choice"],
                "comparison": comparison,
                "before_depleted": before,
                "after_augment": after,
            }
        )
        print(
            f"{query_table}: before={comparison['before_test']} "
            f"after={comparison['after_test']} delta={comparison['delta_test']}"
        )

    summary = {"n_queries": len(outputs), "results": outputs}
    summary_path = DEFAULT_OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{'query_table':32} {'before':>8} {'after':>8} {'delta':>8}")
    for row in outputs:
        comparison = row["comparison"]
        print(
            f"{row['query_table']:32} {comparison['before_test']:8} "
            f"{comparison['after_test']:8} {comparison['delta_test']:8}"
        )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

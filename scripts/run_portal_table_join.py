#!/usr/bin/env python3
"""Run portal table selection and join-column selection as one prompt.

Examples:
  python scripts/run_portal_table_join.py \
      --join-table "Building Permits-Chicago" \
      --join-column ID \
      --target-column PERMIT_STATUS \
      --task-type classification \
      --search-q "building permit" \
      --domain data.cityofchicago.org \
      --session-id portal_join_001

  python scripts/run_portal_table_join.py \
      --join-table "Building Permits-Chicago" \
      --join-column ID \
      --target-column PERMIT_STATUS \
      --task-type classification \
      --search-q "building permit" \
      --domain data.cityofchicago.org \
      --session-id portal_join_002
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Pipeline.context import PipelineContext
from Pipeline.phase_table_join_selection import run_table_and_join_selection
from agent_config_loader import AgentPipelineConfig
from tools.query_table_utils import find_dataset_dir


def _load_preset_candidates(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Session checked file must be a list: {path}")
    return [item for item in data if isinstance(item, dict) and item.get("id")]


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Portal table + join column selection")
    parser.add_argument("--config", default=None)
    parser.add_argument("--join-table", required=True)
    parser.add_argument("--join-column", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--task-type", choices=["regression", "classification"], required=True)
    parser.add_argument("--user-intent", default=None)
    parser.add_argument("--session-id", default="portal_join")
    parser.add_argument("--search-q", default="")
    parser.add_argument("--domain", default=None)
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--from-session-checked", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = AgentPipelineConfig(args.config)
    config.config.setdefault("data", {})
    config.config["data"]["data_source"] = "datalake"
    config.config["data"]["base_dir"] = "query_table"
    config.config.setdefault("task", {})
    config.config["task"]["join_table_name"] = args.join_table
    config.config["task"]["join_column"] = args.join_column
    config.config["task"]["target_column"] = args.target_column
    config.config["task"]["task_type"] = args.task_type
    config.config.setdefault("task", {}).setdefault("session", {})
    config.config["task"]["session"]["session_id"] = args.session_id
    config.config.setdefault("output", {})
    config.config["output"]["session_checked_dir"] = "session_checked_portal_join"
    if args.max_tables is not None:
        config.config["data"].setdefault("datalake", {})
        config.config["data"]["datalake"]["max_tables"] = args.max_tables
    if args.domain:
        config.config["data"].setdefault("datalake", {})
        config.config["data"]["datalake"]["domains"] = [args.domain]

    real_join_table_name = find_dataset_dir(args.join_table, "query_table")
    base_path_obj = ROOT / "query_table"
    join_meta_path = base_path_obj / real_join_table_name / "metadata.json"
    query_table_display_name = args.join_table
    if join_meta_path.exists():
        meta = json.loads(join_meta_path.read_text(encoding="utf-8"))
        display = ((meta.get("resource") or {}).get("name") or "").strip()
        if display:
            query_table_display_name = display

    ctx = PipelineContext(
        config=config,
        session_id=args.session_id,
        join_table_name=args.join_table,
        target_column=args.target_column,
        task_type=args.task_type,
        user_intent=args.user_intent or f"predict the {args.target_column}",
        base_dir="query_table",
        real_join_table_name=real_join_table_name,
        query_table_display_name=query_table_display_name,
        base_path_obj=base_path_obj,
        join_meta_path=join_meta_path,
    )
    ctx.state["join_column"] = config.join_column
    ctx.state["decision_log"] = {"phases": {}}
    geographic = []
    if args.domain == "data.cityofchicago.org":
        geographic = ["Chicago"]
    elif args.domain == "data.cityofnewyork.us":
        geographic = ["NYC"]
    ctx.state["dimension_specifications"] = {
        "Geographic": geographic or ["all"],
        "Domain/Field": [args.search_q] if args.search_q.strip() else ["all"],
        "Temporal": ["all"],
        "Population Group": ["all"],
    }
    if args.from_session_checked:
        preset_path = Path(args.from_session_checked)
        if not preset_path.is_absolute():
            preset_path = ROOT / preset_path
        ctx.state["preset_candidate_entries"] = _load_preset_candidates(preset_path)

    await run_table_and_join_selection(ctx)

    output = {
        "join_table": args.join_table,
        "join_column": config.join_column,
        "target_column": args.target_column,
        "candidate_ids": ctx.state.get("table_selection_candidate_ids", []),
        "selected_tables": [
            {
                "table_id": item.get("table_id"),
                "table_name": item.get("table_name"),
                "selected_columns": item.get("selected_columns"),
                "use_fuzzy_join": item.get("use_fuzzy_join"),
                "reason": item.get("reason"),
            }
            for item in (ctx.state.get("final_selected_tables") or [])
        ],
        "decision_log": ctx.state.get("decision_log", {}),
        "pipeline_timings_seconds": ctx.pipeline_timings,
    }
    out_path = Path(args.output) if args.output else ROOT / "data" / f"{args.session_id}_table_join_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Table+Join] Result saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(_main())

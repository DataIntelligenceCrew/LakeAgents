"""Portal table selection merged with join-column selection.

The combined prompt file is loaded once. Each candidate table then gets one
LLM call that decides both whether to keep the table and which join columns to use.
Join health checks stay in code after that call.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from google.adk.runners import InMemoryRunner

from Agent.join_column_fallback import (
    evaluate_exact_join_health,
    evaluate_fuzzy_join_health,
    evaluate_similarity_gate,
)
from Agent.table_join_selection_agent import (
    load_table_join_instruction,
    build_table_join_selection_agent,
)
from tools.column_descriptions import get_column_descriptions_from_local_metadata
from tools.data_quality import apply_hard_quality_rules
from tools.join_column_tool import column_profile
from tools.sketch import _normalize_for_hash, bottom_k_sketch_column_with_samples, get_candidate_table

from Pipeline.context import PipelineContext
from Pipeline.portal_candidates import collect_portal_candidates
from Pipeline.utils import close_runner_safely, extract_json_by_key_from_full_text, first_non_empty_rows, timed_section


def _slim_profile(profile: Dict[str, Any], *, max_samples: int = 3, max_desc: int = 80, max_sample_chars: int = 48) -> Dict[str, Any]:
    """Shrink column profiles so the combined prompt stays small."""
    out: Dict[str, Any] = {
        "column_name": profile.get("column_name"),
        "dtype_guess": profile.get("dtype_guess"),
        "non_null_ratio": profile.get("non_null_ratio"),
        "uniqueness_ratio": profile.get("uniqueness_ratio"),
        "pattern_tags": profile.get("pattern_tags") or [],
    }
    samples = profile.get("sample_values") or profile.get("samples") or []
    slim_samples: List[str] = []
    for v in list(samples)[:max_samples]:
        s = "" if v is None else str(v)
        slim_samples.append(s if len(s) <= max_sample_chars else (s[:max_sample_chars] + "..."))
    out["sample_values"] = slim_samples
    desc = str(profile.get("description") or "")
    if desc:
        out["description"] = desc if len(desc) <= max_desc else (desc[:max_desc] + "...")
    return out


def _filter_candidate_df_by_sketch_keys(
    cand_df_local: pd.DataFrame,
    selected_cols_local: List[str],
    join_columns: List[str],
    join_sketch_original_values: Optional[List[Any]],
    fuzzy_key_mapping_local: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    if (
        cand_df_local is None
        or cand_df_local.empty
        or not join_sketch_original_values
        or len(join_columns) != 1
        or len(selected_cols_local) != 1
    ):
        return cand_df_local
    sc = selected_cols_local[0]
    if sc not in cand_df_local.columns:
        return cand_df_local
    work_df = cand_df_local.copy()
    if fuzzy_key_mapping_local:
        work_df[sc] = work_df[sc].apply(_normalize_for_hash).map(lambda x: fuzzy_key_mapping_local.get(x))
    sketch_key_set = {_normalize_for_hash(v) for v in join_sketch_original_values}
    return work_df[work_df[sc].apply(_normalize_for_hash).isin(sketch_key_set)].copy()


def _column_descriptions_from_entry(entry: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not isinstance(entry, dict):
        return {}
    names = entry.get("columns_name") or []
    descs = entry.get("columns_description") or []
    return {
        str(name): str(descs[i]) if i < len(descs) else ""
        for i, name in enumerate(names)
    }


def _normalize_selected_columns(raw: Any, join_columns: List[str], candidate_columns: List[str]) -> List[str]:
    values: List[str] = []
    if isinstance(raw, dict):
        values = [str(v).strip() for v in raw.values() if v]
    elif isinstance(raw, list):
        values = [str(v).strip() for v in raw if v]
    elif raw:
        values = [str(raw).strip()]
    allowed = set(candidate_columns)
    selected = [c for c in values if c in allowed]
    if len(join_columns) == 1 and selected:
        return [selected[0]]
    return selected[: max(1, len(join_columns))] if selected else []


async def _run_combined_once(config: Any, prompt: str) -> str:
    runner = InMemoryRunner(agent=build_table_join_selection_agent(config=config))
    events = []
    try:
        events = await runner.run_debug(
            prompt,
            quiet=True,
            session_id=f"tablejoin_{uuid.uuid4().hex[:12]}",
        )
    finally:
        await close_runner_safely(runner)
    full_text = ""
    for event in events:
        if getattr(event, "content", None) and getattr(event.content, "parts", None):
            for part in event.content.parts:
                text = getattr(part, "text", None)
                if text:
                    full_text += text
    return full_text


def _prepare_query_table(ctx: PipelineContext) -> Dict[str, Any]:
    config = ctx.config
    join_df = pd.read_csv(ctx.base_path_obj / ctx.real_join_table_name / config.data_filename, low_memory=False)
    join_df_full = join_df.copy()
    join_columns = config.join_column if isinstance(config.join_column, list) else [config.join_column]
    join_sketch_original_values = None
    if len(join_columns) == 1 and join_columns[0] in join_df.columns:
        sketch_col = join_columns[0]
        try:
            _, sketch_values, _ = bottom_k_sketch_column_with_samples(
                join_df[sketch_col], k=1024, ratio=None, k_max=1024
            )
            join_sketch_original_values = sketch_values[:1024]
            if join_sketch_original_values:
                sketch_key_set = {_normalize_for_hash(v) for v in join_sketch_original_values}
                join_df = join_df[join_df[sketch_col].apply(_normalize_for_hash).isin(sketch_key_set)].copy()
        except Exception as e:
            print(f"   Join-key sketch sampling skipped: {e}")

    join_col_descs = get_column_descriptions_from_local_metadata(ctx.base_dir, ctx.real_join_table_name)
    query_profiles = {
        jc: _slim_profile(column_profile(join_df[jc], n_samples=5))
        for jc in join_columns
        if jc in join_df.columns
    }
    query_rows_5 = first_non_empty_rows(join_df, join_columns, n=5)
    return {
        "join_df": join_df,
        "join_df_full": join_df_full,
        "join_columns": join_columns,
        "join_sketch_original_values": join_sketch_original_values,
        "join_col_descs": join_col_descs,
        "query_profiles": query_profiles,
        "query_rows_5": query_rows_5,
    }


async def run_table_and_join_selection(ctx: PipelineContext) -> None:
    config = ctx.config
    phase_cfg = ((config.config or {}).get("pipeline_thresholds", {}) or {}).get("join", {})
    fallback_coverage_threshold = float(phase_cfg.get("fallback_coverage_threshold", 0.35))
    fuzzy_score_threshold = float(phase_cfg.get("fuzzy_score_threshold", 80))
    hard_dq_missing_threshold = float(phase_cfg.get("hard_dq_missing_threshold", 0.30))
    hard_dq_top1_ratio_threshold = float(phase_cfg.get("hard_dq_top1_ratio_threshold", 0.90))
    decision_log = ctx.state.get("decision_log", {})
    phase_log: Dict[str, Any] = {
        "selected_tables": [],
        "excluded_tables": [],
        "stats": {},
        "thresholds": {
            "fallback_coverage_threshold": fallback_coverage_threshold,
            "fuzzy_score_threshold": fuzzy_score_threshold,
        },
    }

    reuse_table_selection = ctx.state.get("reuse_table_selection")
    if isinstance(reuse_table_selection, dict) and reuse_table_selection.get("final_selected_tables"):
        final_selected_tables = reuse_table_selection.get("final_selected_tables") or []
        ctx.state["relevant_list"] = final_selected_tables
        ctx.state["final_selected_tables"] = final_selected_tables
        ctx.state["domain_for_fetch"] = reuse_table_selection.get("domain_for_fetch")
        ctx.state["query_table_description"] = reuse_table_selection.get("query_table_description", "")
        ctx.state["table_selection_candidate_ids"] = reuse_table_selection.get("candidate_ids_for_run", []) or []
        prepared = _prepare_query_table(ctx)
        ctx.state.update(prepared)
        phase_log["stats"] = {"reused_from_round1": True, "selected_count": len(final_selected_tables)}
        if isinstance(decision_log, dict):
            decision_log.setdefault("phases", {})["table_and_join_selection"] = phase_log
        print(f"[Table+Join] Reused {len(final_selected_tables)} tables from round 1")
        return

    with timed_section(ctx.pipeline_timings, "03_portal_candidate_collection"):
        collected = await collect_portal_candidates(ctx)

    candidate_ids = collected.get("candidate_ids_for_run") or []
    domain_for_fetch = collected.get("domain_for_fetch")
    query_table_description = collected.get("query_table_description") or ""
    id_to_entry = collected.get("id_to_entry") or {}
    table_examples = collected.get("table_examples_by_id") or {}

    prepared = _prepare_query_table(ctx)
    join_df = prepared["join_df"]
    join_columns = prepared["join_columns"]
    join_sketch_original_values = prepared["join_sketch_original_values"]
    join_col_descs = prepared["join_col_descs"]

    prompt_file = (
        ((config.config or {}).get("agents") or {}).get("prompts") or {}
    ).get("table_and_join_selection", "prompt/table_and_join_selection_prompt.txt")
    instruction = load_table_join_instruction(prompt_file)
    print(f"[Table+Join] Combined prompt loaded once ({len(instruction)} chars)")

    run_start_time = datetime.now()
    run_record = {"table_id": [], "status": [], "reason": []}
    final_selected_tables: List[Dict[str, Any]] = []
    relevant_list: List[Dict[str, Any]] = []

    q_desc = str(query_table_description or "")
    if len(q_desc) > 600:
        q_desc = q_desc[:600] + "...[truncated]"

    with timed_section(ctx.pipeline_timings, "05_table_and_join_selection"):
        for cand_name in candidate_ids:
            entry = id_to_entry.get(str(cand_name).strip()) or {}
            table_name = entry.get("name") or cand_name
            domain = entry.get("domain") or domain_for_fetch
            df, status = get_candidate_table(table_id=cand_name, opendata_domain=domain)
            run_record["table_id"].append(cand_name)
            if not status.get("success"):
                run_record["status"].append("failed")
                run_record["reason"].append(status.get("reason"))
                phase_log["excluded_tables"].append(
                    {
                        "table_id": cand_name,
                        "table_name": table_name,
                        "decision": "excluded",
                        "reason_code": "TABLE_FETCH_FAILED",
                        "reason": status.get("reason") or "candidate table fetch failed",
                    }
                )
                continue

            run_record["status"].append("success")
            run_record["reason"].append(None)
            cand_col_descs = _column_descriptions_from_entry(entry)
            candidate_profiles = []
            for col in df.columns:
                profile = column_profile(df[col], n_samples=3)
                profile["description"] = cand_col_descs.get(col, "")
                candidate_profiles.append(_slim_profile(profile))

            payload = {
                "user_intent": ctx.user_intent,
                "task_type": ctx.task_type,
                "target_column": ctx.target_column,
                "query_table_name": ctx.query_table_display_name,
                "query_table_description": q_desc,
                "query_join_columns": join_columns,
                "query_join_column_descriptions": {jc: join_col_descs.get(jc, "") for jc in join_columns},
                "query_join_column_profiles": prepared["query_profiles"],
                "query_rows_non_empty_5": prepared["query_rows_5"],
                "candidate_table": {
                    "table_id": cand_name,
                    "table_name": table_name,
                    "description": str(entry.get("description") or "")[:600],
                    "columns_name": list(df.columns),
                    "column_profiles": candidate_profiles,
                    "example_rows": table_examples.get(str(cand_name), [])[:3],
                },
            }
            user_prompt = (
                "Decide whether to keep this candidate table and choose join columns. "
                "Return strict JSON with keys keep_table, selected_join_columns, and reason.\n"
                f"input: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
            )
            print(
                f"[Table+Join] {cand_name} prompt_chars={len(user_prompt)} "
                f"instruction_chars={len(instruction)}"
            )
            try:
                full_text = await _run_combined_once(config, user_prompt)
                parsed = extract_json_by_key_from_full_text(
                    full_text, "keep_table", prefer_non_empty_list=False
                )
            except Exception as e:
                parsed = {}
                print(f"[Table+Join] LLM call failed for {cand_name}: {e}")

            keep_table = parsed.get("keep_table")
            if isinstance(keep_table, str):
                keep_table = keep_table.strip().lower() in {"true", "yes", "1"}
            selected_cols = _normalize_selected_columns(
                parsed.get("selected_join_columns"),
                join_columns,
                list(df.columns),
            )
            reason = str(parsed.get("reason") or "").strip()

            if not keep_table or not selected_cols:
                phase_log["excluded_tables"].append(
                    {
                        "table_id": cand_name,
                        "table_name": table_name,
                        "decision": "excluded",
                        "reason_code": "TABLE_OR_JOIN_REJECTED",
                        "reason": reason or "combined selector did not keep the table with a join key",
                        "selected_join_columns": selected_cols,
                    }
                )
                continue

            health = evaluate_exact_join_health(
                join_df=join_df,
                cand_df=df,
                join_columns=join_columns,
                selected_columns=selected_cols,
                coverage_threshold=fallback_coverage_threshold,
            )
            join_mode = "exact"
            fuzzy_mapping: Dict[str, str] = {}
            if health.get("is_anomaly", True):
                similarity_gate = evaluate_similarity_gate(
                    join_df=join_df,
                    cand_df=df,
                    join_columns=join_columns,
                    selected_columns=selected_cols,
                    fuzzy_threshold=fuzzy_score_threshold,
                )
                if similarity_gate.get("gate_pass", False):
                    fuzzy_eval = evaluate_fuzzy_join_health(
                        join_df=join_df,
                        cand_df=df,
                        join_columns=join_columns,
                        selected_columns=selected_cols,
                        coverage_threshold=fallback_coverage_threshold,
                        fuzzy_threshold=fuzzy_score_threshold,
                    )
                    if not (fuzzy_eval.get("health", {}) or {}).get("is_anomaly", True):
                        join_mode = "fuzzy"
                        fuzzy_mapping = fuzzy_eval.get("fuzzy_key_mapping", {}) or {}
                        health = fuzzy_eval.get("health", health)
                    else:
                        phase_log["excluded_tables"].append(
                            {
                                "table_id": cand_name,
                                "table_name": table_name,
                                "decision": "excluded",
                                "reason_code": "JOIN_COVERAGE_LOW",
                                "reason": "selected join columns failed exact and fuzzy health checks",
                                "selected_join_columns": selected_cols,
                                "exact_join_health": health,
                                "fuzzy_join": fuzzy_eval,
                            }
                        )
                        continue
                else:
                    phase_log["excluded_tables"].append(
                        {
                            "table_id": cand_name,
                            "table_name": table_name,
                            "decision": "excluded",
                            "reason_code": "JOIN_SIMILARITY_FAIL",
                            "reason": "selected join columns failed exact join and similarity gate",
                            "selected_join_columns": selected_cols,
                            "exact_join_health": health,
                            "similarity_gate": similarity_gate,
                        }
                    )
                    continue

            df_for_hard_dq = _filter_candidate_df_by_sketch_keys(
                df,
                selected_cols,
                join_columns,
                join_sketch_original_values,
                fuzzy_mapping if join_mode == "fuzzy" else None,
            )
            _, dq_report = apply_hard_quality_rules(
                df=df_for_hard_dq,
                protected_columns=selected_cols,
                missing_threshold=hard_dq_missing_threshold,
                top1_ratio_threshold=hard_dq_top1_ratio_threshold,
            )
            selected_item = {
                "table_id": cand_name,
                "table_name": table_name,
                "candidate_table": cand_name,
                "risk": "low",
                "reason": reason or "kept by combined table and join selection",
                "selected_columns": selected_cols,
                "join_col_descs": join_col_descs,
                "cand_col_descs": cand_col_descs,
                "use_fuzzy_join": join_mode == "fuzzy",
                "fuzzy_key_mapping": fuzzy_mapping if join_mode == "fuzzy" else {},
                "dq_dropped_columns": dq_report.get("dropped_columns", []),
                "dq_report": dq_report,
            }
            final_selected_tables.append(selected_item)
            relevant_list.append(
                {
                    "table_id": cand_name,
                    "table_name": table_name,
                    "risk": "low",
                    "reason": selected_item["reason"],
                }
            )
            phase_log["selected_tables"].append(
                {
                    "table_id": cand_name,
                    "table_name": table_name,
                    "decision": "selected",
                    "reason_code": "TABLE_AND_JOIN_SELECTED",
                    "reason": selected_item["reason"],
                    "selected_columns": selected_cols,
                    "join_mode": join_mode,
                    "hard_dq_dropped_columns": dq_report.get("dropped_columns", []),
                }
            )

    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    safe_sid = re.sub(r"[^\w\-]", "_", str(ctx.session_id or "default").strip()) or "default"
    filename = run_start_time.strftime("%Y-%m-%d_%H-%M-%S") + f"_{safe_sid}_table_join.json"
    ctx.run_record_path = data_dir / filename
    with open(ctx.run_record_path, "w", encoding="utf-8") as f:
        json.dump(run_record, f, indent=2, ensure_ascii=False)

    phase_log["stats"] = {
        "data_source": collected.get("data_source"),
        "candidate_count": len(candidate_ids),
        "selected_count": len(final_selected_tables),
        "excluded_count": len(phase_log["excluded_tables"]),
        "prompt_loaded_once": True,
        "prompt_file": prompt_file,
    }
    if isinstance(decision_log, dict):
        decision_log.setdefault("phases", {})["table_and_join_selection"] = phase_log
        decision_log.setdefault("phases", {})["table_selection"] = {
            "selected_tables": phase_log["selected_tables"],
            "excluded_tables": phase_log["excluded_tables"],
            "stats": phase_log["stats"],
        }
        decision_log.setdefault("phases", {})["join_column_selection"] = {
            "selected": phase_log["selected_tables"],
            "excluded": phase_log["excluded_tables"],
            "thresholds": phase_log["thresholds"],
        }

    print(f"[Table+Join] {len(final_selected_tables)} tables kept with join columns")
    for i, tbl in enumerate(final_selected_tables[:10], 1):
        print(
            f"   {i}. {tbl.get('table_name') or tbl.get('table_id')} "
            f"(id={tbl.get('table_id')}, join={tbl.get('selected_columns')})"
        )

    ctx.state["domain_for_fetch"] = domain_for_fetch
    ctx.state["query_table_description"] = query_table_description
    ctx.state["relevant_list"] = final_selected_tables
    ctx.state["final_selected_tables"] = final_selected_tables
    ctx.state["table_selection_candidate_ids"] = candidate_ids
    ctx.state["run_record"] = run_record
    ctx.state.update(prepared)

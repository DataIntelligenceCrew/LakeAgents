#!/usr/bin/env python3
"""Let the LLM choose one join-selection tool from table and column descriptions.

Selected tables are split into join-column + single candidate-column units.
The LLM sees only descriptions. Split columns are used when a tool trains
the model. Join, training, and scoring stay in code.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_rag_llm_selection import (
    DEFAULT_MODEL,
    USER_AGENT,
    api_key,
    chat_url,
    extract_text,
    normalize_usage,
)
from tools.column_candidates import (
    llm_candidate_view,
    merge_selected_pairs,
    retrieval_rank_map,
    sketch_selected_pairs,
    split_selected_tables,
)
from tools.join_selection import DEFAULT_TOP_K, TOOL_SCHEMAS, JoinSelectionEngine, load_table, resolve_query_path
from tools.metadata_rag import load_table_metadata

DEFAULT_SELECTION_SUMMARY = ROOT / "result" / "rag_llm_results" / "summary.json"
DEFAULT_RAG_DIR = ROOT / "result" / "rag_results"
DEFAULT_QUERY_METADATA_DIR = ROOT / "data" / "metadata" / "query"
DEFAULT_CANDIDATE_METADATA_DIR = ROOT / "data" / "metadata" / "yadl_binary"
DEFAULT_QUERY_TABLE_DIR = ROOT / "data" / "source_tables" / "open_data_us"
DEFAULT_CANDIDATE_TABLE_DIR = ROOT / "binary_update"
DEFAULT_QUERY_SKETCH_DIR = ROOT / "data" / "sketches" / "query"
DEFAULT_CANDIDATE_SKETCH_DIR = ROOT / "data" / "sketches" / "candidates"
DEFAULT_ADJUST_DIR = ROOT / "result" / "join_key_adjust"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "join_selection"
DEFAULT_PROMPT_FILE = ROOT / "prompt" / "join_selection_agent_prompt.txt"
DEFAULT_SKETCH_TOP_K = 30

TASKS = {
    "company_employees-open_data": {"join": "name", "task": "regression"},
    "housing_prices-open_data": {"join": "County", "task": "regression"},
    "movies-open_data": {"join": "title", "task": "regression"},
    "movies_vote-open_data": {"join": "title", "task": "regression"},
    "schools-open_data": {"join": "School Name", "task": "classification"},
    "schools": {"join": "School Name", "task": "classification"},
    "us_accidents-open_data": {"join": "County", "task": "regression"},
    "us_elections-open_data": {"join": "county_name", "task": "regression"},
    "us_elections_dem-open_data": {"join": "county_name", "task": "regression"},
}

GOLD_QUERY_COLUMNS = {"col_to_embed", "yago3_col_to_embed"}


def load_candidate_metadata(metadata_dir: Path, table_names: List[str]) -> Dict[str, Dict[str, Any]]:
    loaded = {}
    for table_name in table_names:
        path = metadata_dir / f"{table_name}.json"
        if path.exists():
            loaded[table_name] = load_table_metadata(path)
        else:
            loaded[table_name] = {"table_name": table_name, "table_description": "", "columns": []}
    return loaded


def query_description_view(query_metadata: Dict[str, Any], join_column: str, task: str) -> Dict[str, Any]:
    columns = []
    target_description = ""
    join_description = ""
    for column in query_metadata.get("columns") or []:
        name = str(column.get("column_name") or "")
        description = str(column.get("column_description") or "")
        if name in GOLD_QUERY_COLUMNS:
            continue
        if name == "target":
            target_description = description
            continue
        columns.append({"column_name": name, "column_description": description})
        if name == join_column:
            join_description = description
    return {
        "table_name": str(query_metadata.get("table_name") or ""),
        "table_description": str(query_metadata.get("table_description") or ""),
        "join_column": join_column,
        "join_column_description": join_description,
        "target_description": target_description,
        "task": task,
        "columns": columns,
    }


def build_user_prompt(
    query_view: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    default_k: int,
) -> str:
    lines = [
        "Query table:",
        f"table_name: {query_view['table_name']}",
        f"table_description: {query_view['table_description']}",
        f"join_column: {query_view['join_column']}",
        f"join_column_description: {query_view['join_column_description']}",
        f"target_description: {query_view['target_description']}",
        f"task: {query_view['task']}",
        f"default_k: {default_k}",
        "",
        "Query columns:",
    ]
    for column in query_view["columns"]:
        lines.append(f"- {column['column_name']}: {column['column_description']}")
    lines.extend(["", "Split candidate columns:"])
    for item in candidates:
        lines.extend(
            [
                f"{item['retrieval_rank']}. candidate_id: {item['candidate_id']}",
                f"   table_name: {item['table_name']}",
                f"   table_description: {item['table_description']}",
                f"   join_column: {item['join_column']}",
                f"   join_column_description: {item['join_column_description']}",
                f"   candidate_column: {item['candidate_column']}",
                f"   candidate_column_description: {item['candidate_column_description']}",
            ]
        )
    return "\n".join(lines)


def parse_tool_arguments(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return {}
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return payload


def parse_json_tool_choice(text: str) -> Dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"Model did not return a tool call or JSON: {text[:300]}")
    payload = json.loads(raw[start : end + 1])
    tool = str(payload.get("tool") or "").strip()
    if tool not in {"top_k_full_join", "best_single_join", "stepwise_greedy_join"}:
        raise ValueError(f"Unknown tool in JSON: {tool}")
    arguments = {}
    if tool == "top_k_full_join" and payload.get("k") is not None:
        arguments["k"] = int(payload["k"])
    return {
        "tool": tool,
        "arguments": arguments,
        "reason": str(payload.get("reason") or "").strip(),
    }


def call_llm_with_tools(
    system_prompt: str,
    user_prompt: str,
    model: str,
    timeout: int,
) -> Dict[str, Any]:
    url = chat_url()
    payload = {
        "model": model,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
    }
    key = api_key()
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "x-api-key": key,
            "content-type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = response.status
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        err = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"LLM call failed after {elapsed:.2f}s: HTTP {exc.code} {err[:400]}") from exc
    elapsed = time.perf_counter() - started
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"LLM call failed after {elapsed:.2f}s: {body}")

    choices = body.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    tool_calls = message.get("tool_calls") or []
    text = extract_text(body)
    usage = repair_usage(
        normalize_usage(
            body,
            system_prompt,
            user_prompt + "\n" + json.dumps(TOOL_SCHEMAS, ensure_ascii=False),
            url,
        )
    )
    result = {
        "base_url": url,
        "model": body.get("model") or model,
        "raw_text": text,
        "elapsed_seconds": round(elapsed, 3),
        "usage": usage,
        "tool_calls": tool_calls,
        "message": message,
    }
    if tool_calls:
        first = tool_calls[0]
        function = first.get("function") or {}
        tool_name = str(function.get("name") or "").strip()
        result["choice"] = {
            "tool": tool_name,
            "arguments": parse_tool_arguments(function.get("arguments")),
            "reason": "",
            "tool_call_id": first.get("id"),
        }
        return result
    if text.strip():
        result["choice"] = parse_json_tool_choice(text)
        return result
    raise RuntimeError(f"LLM returned neither a tool call nor JSON after {elapsed:.2f}s")


def continue_after_tool(
    system_prompt: str,
    user_prompt: str,
    first_message: Dict[str, Any],
    tool_call_id: str,
    tool_result: Dict[str, Any],
    model: str,
    timeout: int,
) -> Dict[str, Any]:
    url = chat_url()
    public_result = {
        "tool": tool_result.get("tool"),
        "kept_candidate_ids": tool_result.get("kept_candidate_ids"),
        "validation": tool_result.get("validation"),
        "test": tool_result.get("test"),
        "k": tool_result.get("k"),
    }
    payload = {
        "model": model,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": first_message.get("content") or "",
                "tool_calls": first_message.get("tool_calls") or [],
            },
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(public_result, ensure_ascii=False),
            },
        ],
        "tools": TOOL_SCHEMAS,
    }
    key = api_key()
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "x-api-key": key,
            "content-type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = response.status
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        err = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"LLM follow-up failed after {elapsed:.2f}s: HTTP {exc.code} {err[:400]}") from exc
    elapsed = time.perf_counter() - started
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"LLM follow-up failed after {elapsed:.2f}s: {body}")
    text = extract_text(body)
    tool_result_text = json.dumps(public_result, ensure_ascii=False)
    usage = repair_usage(
        normalize_usage(body, system_prompt, user_prompt + "\n" + tool_result_text, url)
    )
    parsed = None
    if text.strip():
        try:
            parsed = parse_json_tool_choice(text)
        except Exception:
            parsed = {"reason": text.strip()}
    return {
        "raw_text": text,
        "elapsed_seconds": round(elapsed, 3),
        "usage": usage,
        "parsed": parsed,
    }


def repair_usage(usage: Dict[str, int]) -> Dict[str, int]:
    """If the gateway reports implausibly small input usage, fall back to local counts."""
    repaired = dict(usage)
    gateway_input = int(repaired.get("gateway_input_tokens") or 0)
    local_input = int(repaired.get("local_input_tokens") or 0)
    if local_input > 0 and gateway_input < max(32, int(local_input * 0.5)):
        repaired["input_tokens"] = local_input
        repaired["total_tokens"] = local_input + int(repaired.get("output_tokens") or 0)
        repaired["usage_fallback"] = "local_input_tokens"
    return repaired


def add_usage(total: Dict[str, int], usage: Dict[str, int]) -> None:
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        total[key] = int(total.get(key) or 0) + int(usage.get(key) or 0)


def apply_sparse_gate(
    engine: JoinSelectionEngine,
    tool_result: Dict[str, Any],
    baseline: Dict[str, Any],
) -> Dict[str, Any]:
    """Drop sparse kept columns unless that column clearly beats the query-only baseline."""
    kept_ids = list(tool_result.get("kept_candidate_ids") or [])
    if not kept_ids:
        tool_result["sparse_gate"] = {"dropped": [], "kept": []}
        return tool_result
    baseline_score = float((baseline.get("validation") or {}).get("score") or 0.0)
    dropped = []
    kept = []
    for candidate_id in kept_ids:
        coverage = engine.candidate_coverage(candidate_id)
        sparse = coverage["matched_row_fraction"] < 0.10 or coverage["missing_rate"] > 0.90
        single = engine.score_candidates([candidate_id], engine.train_idx, engine.val_idx)
        gain = float(single["score"]) - baseline_score
        record = {
            "candidate_id": candidate_id,
            **coverage,
            "single_validation": single["score"],
            "validation_gain": round(gain, 4),
        }
        if sparse and gain < 0.02:
            dropped.append(record)
        else:
            kept.append(candidate_id)
            record["kept"] = True
    if dropped:
        refreshed = engine._finalize(str(tool_result.get("tool") or "sparse_gate"), kept, {})
        refreshed["sparse_gate"] = {"dropped": dropped, "kept": kept}
        refreshed["before_gate_candidate_ids"] = kept_ids
        return refreshed
    tool_result["sparse_gate"] = {"dropped": [], "kept": kept_ids}
    return tool_result


def score_delta(after: Optional[Dict[str, Any]], before: Optional[Dict[str, Any]]) -> Optional[float]:
    if not after or not before:
        return None
    if after.get("score") is None or before.get("score") is None:
        return None
    return round(float(after["score"]) - float(before["score"]), 4)


def infer_task(query_table: str, join_column: str) -> Dict[str, str]:
    if query_table in TASKS:
        spec = dict(TASKS[query_table])
        if join_column:
            spec["join"] = join_column
        return spec
    return {"join": join_column, "task": "regression"}


def run_one(item: Dict[str, Any], args: argparse.Namespace, system_prompt: str) -> Dict[str, Any]:
    query_table = item["query_table"]
    join_column = item["join_column"]
    leftover_selected = item.get("selected") or []
    pool_pairs = item.get("pool_pairs") or []
    spec = infer_task(query_table, join_column)
    query_metadata = load_table_metadata(args.query_metadata_dir / f"{query_table}.json")
    query_view = query_description_view(query_metadata, join_column, spec["task"])

    rag_path = args.rag_dir / f"{query_table}__{join_column}.json"
    rag_hits = []
    if rag_path.exists():
        rag_hits = json.loads(rag_path.read_text(encoding="utf-8")).get("rag_hits") or []
    ranks = retrieval_rank_map(rag_hits)
    sketch_pairs = sketch_selected_pairs(
        query_table,
        join_column,
        args.query_sketch_dir,
        args.candidate_sketch_dir,
        args.sketch_top_k,
    )
    selected = merge_selected_pairs(sketch_pairs, leftover_selected, ranks)
    if pool_pairs:
        selected = merge_selected_pairs(selected, pool_pairs, ranks)
    table_names = [str(row.get("table_name") or "") for row in selected]
    candidate_metadata = load_candidate_metadata(args.candidate_metadata_dir, table_names)
    units = split_selected_tables(
        selected,
        args.candidate_table_dir,
        candidate_metadata,
        ranks,
    )
    llm_candidates = llm_candidate_view(units)
    user_prompt = build_user_prompt(query_view, llm_candidates, args.default_k)

    result: Dict[str, Any] = {
        "query_table": query_table,
        "join_column": join_column,
        "task": spec["task"],
        "n_sketch_tables": len(sketch_pairs),
        "n_leftover_tables": len(leftover_selected),
        "n_selected_tables": len(selected),
        "n_split_candidates": len(units),
        "selected_pairs": selected,
        "split_candidates": llm_candidates,
        "default_k": args.default_k,
        "llm_input": {
            "query": query_view,
            "candidates": llm_candidates,
        },
    }

    query_path = resolve_query_path(args.query_table_dir, query_table)
    query_df = load_table(query_path)
    if "target" not in query_df.columns:
        result.update(
            {
                "skipped_llm": True,
                "reason": f"query table has no target column: {query_path.name}",
            }
        )
        print(f"{query_table}: skipped, no target column in {query_path.name}")
        return result

    if not units:
        engine = JoinSelectionEngine(
            query_df=query_df,
            query_join_column=join_column,
            task=spec["task"],
            candidates=[],
            candidate_dir=args.candidate_table_dir,
            query_table=query_table,
            adjust_dir=args.adjust_dir,
            default_k=args.default_k,
        )
        baseline = engine._finalize("baseline", [], {})
        result.update(
            {
                "skipped_llm": True,
                "reason": "no selected tables",
                "before_augment": baseline,
                "after_augment": baseline,
                "comparison": {
                    "before_test": baseline["test"]["score"],
                    "after_test": baseline["test"]["score"],
                    "delta_test": 0.0,
                    "before_validation": baseline["validation"]["score"],
                    "after_validation": baseline["validation"]["score"],
                    "delta_validation": 0.0,
                },
                "tool_result": baseline,
            }
        )
        print(f"{query_table}: no selected tables, kept baseline test={baseline['test']['score']}")
        return result

    if args.skip_llm:
        choice = {"tool": args.tool, "arguments": {}, "reason": "skip_llm"}
        if args.tool == "top_k_full_join":
            choice["arguments"] = {"k": args.default_k}
        llm_info = None
    else:
        llm_info = call_llm_with_tools(system_prompt, user_prompt, args.model, args.timeout)
        choice = llm_info["choice"]
        if choice["tool"] not in {"top_k_full_join", "best_single_join", "stepwise_greedy_join"}:
            raise RuntimeError(f"LLM chose an unknown tool: {choice['tool']}")

    engine = JoinSelectionEngine(
        query_df=query_df,
        query_join_column=join_column,
        task=spec["task"],
        candidates=units,
        candidate_dir=args.candidate_table_dir,
        query_table=query_table,
        adjust_dir=args.adjust_dir,
        default_k=args.default_k,
    )
    all_candidate_ids = [unit["candidate_id"] for unit in units]
    before_started = time.perf_counter()
    before_augment = engine._finalize("query_table_only", [], {"definition": "query_table_only"})
    before_elapsed = round(time.perf_counter() - before_started, 3)
    tool_started = time.perf_counter()
    tool_result = engine.run_tool(choice["tool"], choice.get("arguments") or {})
    tool_result = apply_sparse_gate(engine, tool_result, before_augment)
    tool_elapsed = round(time.perf_counter() - tool_started, 3)
    comparison = {
        "before_test": before_augment["test"]["score"],
        "after_test": tool_result["test"]["score"],
        "delta_test": score_delta(tool_result["test"], before_augment["test"]),
        "before_validation": before_augment["validation"]["score"],
        "after_validation": tool_result["validation"]["score"],
        "delta_validation": score_delta(tool_result["validation"], before_augment["validation"]),
        "before_n_columns": len(all_candidate_ids),
        "after_n_columns": len(tool_result["kept_candidate_ids"]),
        "before_n_features": before_augment["test"]["n_features"],
        "after_n_features": tool_result["test"]["n_features"],
    }

    follow_up = None
    if llm_info and choice.get("tool_call_id"):
        try:
            follow_up = continue_after_tool(
                system_prompt,
                user_prompt,
                llm_info.get("message") or {},
                choice["tool_call_id"],
                tool_result,
                args.model,
                args.timeout,
            )
            if follow_up.get("parsed") and follow_up["parsed"].get("reason"):
                choice["reason"] = follow_up["parsed"]["reason"]
        except Exception as exc:
            follow_up = {"error": str(exc)}

    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    elapsed = 0.0
    if llm_info:
        add_usage(usage, llm_info["usage"])
        elapsed += float(llm_info["elapsed_seconds"])
    if follow_up and follow_up.get("usage"):
        add_usage(usage, follow_up["usage"])
        elapsed += float(follow_up.get("elapsed_seconds") or 0)

    result.update(
        {
            "skipped_llm": bool(args.skip_llm),
            "model": None if args.skip_llm else args.model,
            "choice": choice,
            "before_elapsed_seconds": before_elapsed,
            "tool_elapsed_seconds": tool_elapsed,
            "llm_elapsed_seconds": round(elapsed, 3),
            "usage": usage,
            "before_augment": before_augment,
            "after_augment": tool_result,
            "comparison": comparison,
            "tool_result": tool_result,
            "llm_raw_text": None if not llm_info else llm_info.get("raw_text"),
            "follow_up": follow_up,
        }
    )
    print(
        f"{query_table}: sketch={len(sketch_pairs)} leftover={len(leftover_selected)} "
        f"candidates={len(units)} tool={choice['tool']} "
        f"kept={len(tool_result['kept_candidate_ids'])} "
        f"before_test={comparison['before_test']} after_test={comparison['after_test']} "
        f"delta={comparison['delta_test']} tool_time={tool_elapsed:.3f}s"
    )
    for kept in tool_result["kept_candidates"]:
        print(f"  {kept['candidate_id']}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-selected join tools over split candidate columns.")
    parser.add_argument("--selection-summary", type=Path, default=DEFAULT_SELECTION_SUMMARY)
    parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    parser.add_argument("--query-metadata-dir", type=Path, default=DEFAULT_QUERY_METADATA_DIR)
    parser.add_argument("--candidate-metadata-dir", type=Path, default=DEFAULT_CANDIDATE_METADATA_DIR)
    parser.add_argument("--query-table-dir", type=Path, default=DEFAULT_QUERY_TABLE_DIR)
    parser.add_argument("--candidate-table-dir", type=Path, default=DEFAULT_CANDIDATE_TABLE_DIR)
    parser.add_argument("--query-sketch-dir", type=Path, default=DEFAULT_QUERY_SKETCH_DIR)
    parser.add_argument("--candidate-sketch-dir", type=Path, default=DEFAULT_CANDIDATE_SKETCH_DIR)
    parser.add_argument("--sketch-top-k", type=int, default=DEFAULT_SKETCH_TOP_K)
    parser.add_argument("--adjust-dir", type=Path, default=DEFAULT_ADJUST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--query-table", default=None)
    parser.add_argument("--default-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument(
        "--tool",
        default="top_k_full_join",
        choices=["top_k_full_join", "best_single_join", "stepwise_greedy_join"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    summary = json.loads(args.selection_summary.read_text(encoding="utf-8"))
    items = summary.get("results") or []
    if args.query_table:
        items = [item for item in items if item.get("query_table") == args.query_table]
    if not items:
        raise SystemExit("No selection results found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for item in items:
        result = run_one(item, args, system_prompt)
        out_name = f"{result['query_table']}__{result['join_column']}.json"
        out_path = args.output_dir / out_name
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}")
        if result.get("usage"):
            add_usage(total_usage, result["usage"])
        outputs.append(
            {
                "query_table": result["query_table"],
                "join_column": result["join_column"],
                "n_sketch_tables": result.get("n_sketch_tables"),
                "n_leftover_tables": result.get("n_leftover_tables"),
                "n_split_candidates": result["n_split_candidates"],
                "choice": result.get("choice"),
                "kept_candidate_ids": (result.get("tool_result") or {}).get("kept_candidate_ids"),
                "before_augment": result.get("before_augment"),
                "after_augment": result.get("after_augment"),
                "comparison": result.get("comparison"),
                "validation": (result.get("tool_result") or {}).get("validation"),
                "test": (result.get("tool_result") or {}).get("test"),
                "usage": result.get("usage"),
            }
        )

    summary_out = {
        "model": None if args.skip_llm else args.model,
        "default_k": args.default_k,
        "n_queries": len(outputs),
        "total_input_tokens": total_usage["input_tokens"],
        "total_output_tokens": total_usage["output_tokens"],
        "total_tokens": total_usage["total_tokens"],
        "results": outputs,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nBefore vs after augment column selection:")
    print(f"{'query_table':32} {'tool':22} {'before':>8} {'after':>8} {'delta':>8} {'kept':>8}")
    for row in outputs:
        comparison = row.get("comparison") or {}
        choice = row.get("choice") or {}
        kept = row.get("kept_candidate_ids") or []
        before_n = comparison.get("before_n_columns")
        kept_text = f"{len(kept)}/{before_n}" if before_n is not None else str(len(kept))
        print(
            f"{row['query_table']:32} {str(choice.get('tool') or '-'):22} "
            f"{comparison.get('before_test', float('nan')):8} "
            f"{comparison.get('after_test', float('nan')):8} "
            f"{comparison.get('delta_test', float('nan')):8} "
            f"{kept_text:>8}"
        )
    print(
        f"\nTotal tokens in={total_usage['input_tokens']} "
        f"out={total_usage['output_tokens']} total={total_usage['total_tokens']}"
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

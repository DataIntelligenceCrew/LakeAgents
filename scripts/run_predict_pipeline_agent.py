#!/usr/bin/env python3
"""Let the LLM choose aggregation, imputation, and prediction model together.

The kept augment columns come from join selection. The LLM sees descriptions
and table statistics, then calls one execution tool. Token usage is counted
after removing gateway-injected instruction tokens.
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

from scripts.run_join_selection_agent import (
    GOLD_QUERY_COLUMNS,
    TASKS,
    add_usage,
    infer_task,
    load_candidate_metadata,
    query_description_view,
    repair_usage,
)
from scripts.run_rag_llm_selection import (
    DEFAULT_MODEL,
    USER_AGENT,
    api_key,
    chat_url,
    extract_text,
    normalize_usage,
)
from tools.column_candidates import column_description
from tools.join_selection import load_table, resolve_query_path
from tools.metadata_rag import load_table_metadata
from tools.predict_pipeline import (
    AGGREGATION_METHODS,
    IMPUTATION_METHODS,
    PREDICTION_MODELS,
    TOOL_SCHEMAS,
    PredictPipelineEngine,
)

DEFAULT_JOIN_SELECTION_DIR = ROOT / "result" / "join_selection"
DEFAULT_QUERY_METADATA_DIR = ROOT / "data" / "metadata" / "query"
DEFAULT_CANDIDATE_METADATA_DIR = ROOT / "data" / "metadata" / "yadl_binary"
DEFAULT_QUERY_TABLE_DIR = ROOT / "data" / "source_tables" / "open_data_us"
DEFAULT_CANDIDATE_TABLE_DIR = ROOT / "binary_update"
DEFAULT_ADJUST_DIR = ROOT / "result" / "join_key_adjust"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "predict_pipeline"
DEFAULT_PROMPT_FILE = ROOT / "prompt" / "predict_pipeline_agent_prompt.txt"


def kept_column_view(
    kept_candidates: List[Dict[str, Any]],
    query_metadata: Dict[str, Any],
    candidate_metadata: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    view = []
    for item in kept_candidates:
        table_name = str(item.get("table_name") or "")
        join_column = str(item.get("join_column") or "")
        candidate_column = str(item.get("candidate_column") or "")
        metadata = candidate_metadata.get(table_name) or {}
        view.append(
            {
                "candidate_id": item.get("candidate_id"),
                "table_name": table_name,
                "table_description": str(metadata.get("table_description") or ""),
                "join_column": join_column,
                "join_column_description": column_description(metadata, join_column),
                "candidate_column": candidate_column,
                "candidate_column_description": column_description(metadata, candidate_column),
            }
        )
    return view


def build_user_prompt(
    query_view: Dict[str, Any],
    kept_columns: List[Dict[str, Any]],
    profile: Dict[str, Any],
) -> str:
    match_stats = profile.get("match_stats") or {}
    lines = [
        "Query table:",
        f"table_name: {query_view['table_name']}",
        f"table_description: {query_view['table_description']}",
        f"join_column: {query_view['join_column']}",
        f"join_column_description: {query_view['join_column_description']}",
        f"target_description: {query_view['target_description']}",
        f"task: {query_view['task']}",
        "",
        "Query columns:",
    ]
    for column in query_view["columns"]:
        if column["column_name"] in GOLD_QUERY_COLUMNS:
            continue
        lines.append(f"- {column['column_name']}: {column['column_description']}")
    lines.extend(["", "Kept augment columns:"])
    if not kept_columns:
        lines.append("- none")
    for item in kept_columns:
        lines.extend(
            [
                f"- candidate_id: {item['candidate_id']}",
                f"  table_name: {item['table_name']}",
                f"  table_description: {item['table_description']}",
                f"  join_column: {item['join_column']}",
                f"  join_column_description: {item['join_column_description']}",
                f"  candidate_column: {item['candidate_column']}",
                f"  candidate_column_description: {item['candidate_column_description']}",
            ]
        )
    lines.extend(
        [
            "",
            "Table statistics after the default Mean join:",
            f"n_rows: {profile.get('n_rows')}",
            f"n_features: {profile.get('n_features')}",
            f"n_numeric_columns: {profile.get('n_numeric_columns')}",
            f"n_categorical_columns: {profile.get('n_categorical_columns')}",
            f"categorical_nunique_max: {profile.get('categorical_nunique_max')}",
            f"categorical_nunique_median: {profile.get('categorical_nunique_median')}",
            f"overall_missing_rate: {profile.get('overall_missing_rate')}",
            f"new_column_missing_rate: {profile.get('new_column_missing_rate')}",
            f"avg_matches_per_matched_row: {match_stats.get('avg_matches_per_matched_row')}",
            f"multi_match_row_fraction: {match_stats.get('multi_match_row_fraction')}",
            f"max_matches: {match_stats.get('max_matches')}",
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


def normalize_choice(payload: Dict[str, Any]) -> Dict[str, str]:
    aggregation = str(payload.get("aggregation") or "").strip()
    imputation = str(payload.get("imputation") or "").strip()
    prediction_model = str(payload.get("prediction_model") or payload.get("model") or "").strip()
    if aggregation not in AGGREGATION_METHODS:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    if imputation not in IMPUTATION_METHODS:
        raise ValueError(f"Unknown imputation: {imputation}")
    if prediction_model not in PREDICTION_MODELS:
        raise ValueError(f"Unknown prediction model: {prediction_model}")
    return {
        "aggregation": aggregation,
        "imputation": imputation,
        "prediction_model": prediction_model,
        "reason": str(payload.get("reason") or "").strip(),
    }


def parse_json_choice(text: str) -> Dict[str, str]:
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
    return normalize_choice(payload)


def post_chat(url: str, payload: Dict[str, Any], timeout: int, label: str) -> Dict[str, Any]:
    key = api_key()
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "x-api-key": key,
        "content-type": "application/json",
        "User-Agent": USER_AGENT,
    }
    started = time.perf_counter()
    last_error: Optional[Exception] = None
    for attempt in range(3):
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
                status = response.status
            elapsed = time.perf_counter() - started
            if status != 200 or not isinstance(body, dict):
                raise RuntimeError(f"{label} failed after {elapsed:.2f}s: {body}")
            body["_elapsed_seconds"] = round(elapsed, 3)
            return body
        except urllib.error.HTTPError as exc:
            elapsed = time.perf_counter() - started
            err = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"{label} failed after {elapsed:.2f}s: HTTP {exc.code} {err[:400]}") from exc
        except Exception as exc:
            last_error = exc
            if attempt == 2:
                elapsed = time.perf_counter() - started
                raise RuntimeError(f"{label} failed after {elapsed:.2f}s: {exc}") from exc
            time.sleep(2)
    elapsed = time.perf_counter() - started
    raise RuntimeError(f"{label} failed after {elapsed:.2f}s: {last_error}")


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
    body = post_chat(url, payload, timeout, "LLM call")
    elapsed = float(body.pop("_elapsed_seconds"))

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
        arguments = parse_tool_arguments(function.get("arguments"))
        choice = normalize_choice(arguments)
        choice["tool_call_id"] = first.get("id")
        result["choice"] = choice
        return result
    if text.strip():
        result["choice"] = parse_json_choice(text)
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
        "aggregation": tool_result.get("aggregation"),
        "imputation": tool_result.get("imputation"),
        "prediction_model": tool_result.get("prediction_model"),
        "validation": tool_result.get("validation"),
        "test": tool_result.get("test"),
        "elapsed_seconds": tool_result.get("elapsed_seconds"),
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
    body = post_chat(url, payload, timeout, "LLM follow-up")
    elapsed = float(body.pop("_elapsed_seconds"))
    text = extract_text(body)
    tool_result_text = json.dumps(public_result, ensure_ascii=False)
    usage = repair_usage(
        normalize_usage(body, system_prompt, user_prompt + "\n" + tool_result_text, url)
    )
    parsed = None
    if text.strip():
        try:
            parsed = parse_json_choice(text)
        except Exception:
            parsed = {"reason": text.strip()}
    return {
        "raw_text": text,
        "elapsed_seconds": round(elapsed, 3),
        "usage": usage,
        "parsed": parsed,
    }


def load_join_selection_items(join_selection_dir: Path, query_table: Optional[str]) -> List[Dict[str, Any]]:
    summary_path = join_selection_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    items = []
    for row in summary.get("results") or []:
        table = str(row.get("query_table") or "")
        join_column = str(row.get("join_column") or "")
        if query_table and table != query_table:
            continue
        detail_path = join_selection_dir / f"{table}__{join_column}.json"
        detail = json.loads(detail_path.read_text(encoding="utf-8")) if detail_path.exists() else row
        kept = ((detail.get("after_augment") or {}).get("kept_candidates")) or []
        comparison = detail.get("comparison") or row.get("comparison") or {}
        fallback = (not kept) or float(comparison.get("delta_validation") or 0.0) < 0.0
        if not kept:
            kept_ids = row.get("kept_candidate_ids") or []
            kept = [{"candidate_id": candidate_id} for candidate_id in kept_ids]
            for item in kept:
                parts = str(item["candidate_id"]).split("::")
                if len(parts) == 3:
                    item["table_name"], item["join_column"], item["candidate_column"] = parts
        items.append(
            {
                "query_table": table,
                "join_column": join_column,
                "kept_candidates": kept,
                "kept_candidate_ids": [item.get("candidate_id") for item in kept],
                "query_only_fallback": fallback,
                "selection_comparison": comparison,
            }
        )
    return items


def run_one(item: Dict[str, Any], args: argparse.Namespace, system_prompt: str) -> Dict[str, Any]:
    query_table = item["query_table"]
    join_column = item["join_column"]
    spec = infer_task(query_table, join_column)
    query_metadata = load_table_metadata(args.query_metadata_dir / f"{query_table}.json")
    query_view = query_description_view(query_metadata, join_column, spec["task"])
    kept_candidates = item.get("kept_candidates") or []
    table_names = [str(row.get("table_name") or "") for row in kept_candidates]
    candidate_metadata = load_candidate_metadata(args.candidate_metadata_dir, table_names)
    kept_view = kept_column_view(kept_candidates, query_metadata, candidate_metadata)
    kept_ids = [str(item.get("candidate_id")) for item in kept_candidates if item.get("candidate_id")]
    if item.get("query_only_fallback"):
        kept_ids = []

    query_path = resolve_query_path(args.query_table_dir, query_table)
    query_df = load_table(query_path)
    result: Dict[str, Any] = {
        "query_table": query_table,
        "join_column": join_column,
        "task": spec["task"],
        "kept_candidate_ids": kept_ids,
        "kept_columns": kept_view,
        "query_only_fallback": bool(item.get("query_only_fallback")),
        "selection_comparison": item.get("selection_comparison"),
    }
    if "target" not in query_df.columns:
        result.update({"skipped": True, "reason": f"query table has no target column: {query_path.name}"})
        print(f"{query_table}: skipped, no target column in {query_path.name}")
        return result

    engine = PredictPipelineEngine(
        query_df=query_df,
        query_join_column=join_column,
        task=spec["task"],
        candidates=kept_candidates,
        candidate_dir=args.candidate_table_dir,
        query_table=query_table,
        adjust_dir=args.adjust_dir,
    )
    profile = engine.profile_for_llm(kept_ids)
    user_prompt = build_user_prompt(query_view, kept_view, profile)
    result["llm_input"] = {
        "query": query_view,
        "kept_columns": kept_view,
        "profile": profile,
    }

    if args.skip_llm:
        choice = {
            "aggregation": args.aggregation,
            "imputation": args.imputation,
            "prediction_model": args.prediction_model,
            "reason": "skip_llm",
        }
        llm_info = None
    else:
        llm_info = call_llm_with_tools(system_prompt, user_prompt, args.model, args.timeout)
        choice = llm_info["choice"]

    before_started = time.perf_counter()
    before = engine.run_pipeline([], choice["aggregation"], choice["imputation"], choice["prediction_model"])
    before_elapsed = round(time.perf_counter() - before_started, 3)
    after = engine.run_pipeline(
        kept_ids,
        choice["aggregation"],
        choice["imputation"],
        choice["prediction_model"],
    )

    follow_up = None
    if llm_info and choice.get("tool_call_id"):
        try:
            follow_up = continue_after_tool(
                system_prompt,
                user_prompt,
                llm_info.get("message") or {},
                choice["tool_call_id"],
                after,
                args.model,
                args.timeout,
            )
            if follow_up.get("parsed") and follow_up["parsed"].get("reason"):
                choice["reason"] = follow_up["parsed"]["reason"]
        except Exception as exc:
            follow_up = {"error": str(exc)}

    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    elapsed = 0.0
    usage_detail = []
    if llm_info:
        add_usage(usage, llm_info["usage"])
        elapsed += float(llm_info["elapsed_seconds"])
        usage_detail.append(llm_info["usage"])
    if follow_up and follow_up.get("usage"):
        add_usage(usage, follow_up["usage"])
        elapsed += float(follow_up.get("elapsed_seconds") or 0)
        usage_detail.append(follow_up["usage"])

    comparison = {
        "before_test": before["test"]["score"],
        "after_test": after["test"]["score"],
        "delta_test": round(float(after["test"]["score"]) - float(before["test"]["score"]), 4),
        "before_validation": before["validation"]["score"],
        "after_validation": after["validation"]["score"],
        "delta_validation": round(float(after["validation"]["score"]) - float(before["validation"]["score"]), 4),
    }
    result.update(
        {
            "skipped": False,
            "skipped_llm": bool(args.skip_llm),
            "model": None if args.skip_llm else args.model,
            "choice": choice,
            "before_query_only": before,
            "after_pipeline": after,
            "comparison": comparison,
            "before_elapsed_seconds": before_elapsed,
            "pipeline_elapsed_seconds": after["elapsed_seconds"],
            "llm_elapsed_seconds": round(elapsed, 3),
            "usage": usage,
            "usage_detail": usage_detail,
            "llm_raw_text": None if not llm_info else llm_info.get("raw_text"),
            "follow_up": follow_up,
        }
    )
    print(
        f"{query_table}: agg={choice['aggregation']} impute={choice['imputation']} "
        f"model={choice['prediction_model']} before={comparison['before_test']} "
        f"after={comparison['after_test']} delta={comparison['delta_test']} "
        f"tokens={usage['total_tokens']} time={after['elapsed_seconds']:.3f}s"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-selected aggregation, imputation, and prediction model.")
    parser.add_argument("--join-selection-dir", type=Path, default=DEFAULT_JOIN_SELECTION_DIR)
    parser.add_argument("--query-metadata-dir", type=Path, default=DEFAULT_QUERY_METADATA_DIR)
    parser.add_argument("--candidate-metadata-dir", type=Path, default=DEFAULT_CANDIDATE_METADATA_DIR)
    parser.add_argument("--query-table-dir", type=Path, default=DEFAULT_QUERY_TABLE_DIR)
    parser.add_argument("--candidate-table-dir", type=Path, default=DEFAULT_CANDIDATE_TABLE_DIR)
    parser.add_argument("--adjust-dir", type=Path, default=DEFAULT_ADJUST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--query-table", default=None)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--aggregation", default="mean", choices=list(AGGREGATION_METHODS))
    parser.add_argument("--imputation", default="median", choices=list(IMPUTATION_METHODS))
    parser.add_argument("--prediction-model", default="catboost", choices=list(PREDICTION_MODELS))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    items = load_join_selection_items(args.join_selection_dir, args.query_table)
    if not items:
        raise SystemExit("No join-selection results found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for item in items:
        out_name = f"{item['query_table']}__{item['join_column']}.json"
        out_path = args.output_dir / out_name
        if args.resume and out_path.exists():
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if existing.get("choice") and not existing.get("skipped_llm") and existing.get("usage"):
                print(f"{item['query_table']}: resume skip")
                result = existing
            else:
                result = run_one(item, args, system_prompt)
                out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"Wrote {out_path}")
        else:
            result = run_one(item, args, system_prompt)
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote {out_path}")
        if result.get("usage"):
            add_usage(total_usage, result["usage"])
        outputs.append(
            {
                "query_table": result["query_table"],
                "join_column": result["join_column"],
                "kept_candidate_ids": result.get("kept_candidate_ids"),
                "choice": result.get("choice"),
                "before_query_only": result.get("before_query_only"),
                "after_pipeline": result.get("after_pipeline"),
                "comparison": result.get("comparison"),
                "usage": result.get("usage"),
            }
        )

    summary_out = {
        "model": None if args.skip_llm else args.model,
        "n_queries": len(outputs),
        "total_input_tokens": total_usage["input_tokens"],
        "total_output_tokens": total_usage["output_tokens"],
        "total_tokens": total_usage["total_tokens"],
        "token_accounting": "gateway input tokens minus injected instruction tokens",
        "results": outputs,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nQuery-only vs selected pipeline:")
    print(
        f"{'query_table':32} {'agg':6} {'impute':14} {'model':10} "
        f"{'before':>8} {'after':>8} {'delta':>8} {'tokens':>8}"
    )
    for row in outputs:
        comparison = row.get("comparison") or {}
        choice = row.get("choice") or {}
        usage = row.get("usage") or {}
        print(
            f"{row['query_table']:32} {str(choice.get('aggregation') or '-'):6} "
            f"{str(choice.get('imputation') or '-'):14} {str(choice.get('prediction_model') or '-'):10} "
            f"{comparison.get('before_test', float('nan')):8} "
            f"{comparison.get('after_test', float('nan')):8} "
            f"{comparison.get('delta_test', float('nan')):8} "
            f"{int(usage.get('total_tokens') or 0):8}"
        )
    print(
        f"\nTotal real tokens in={total_usage['input_tokens']} "
        f"out={total_usage['output_tokens']} total={total_usage['total_tokens']}"
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read the previous pipeline logs and let the model propose system changes.

The model sees a log summary, can open a full task log, inspect original
tables, and search candidate metadata. Its tool calls and final reflection
are written under result/self_evolve/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_join_selection_agent import add_usage, repair_usage
from scripts.run_predict_pipeline_agent import post_chat
from scripts.run_rag_llm_selection import (
    DEFAULT_MODEL,
    chat_url,
    extract_text,
    normalize_usage,
)
from tools.self_evolve import TOOL_SCHEMAS, SelfEvolveStore

DEFAULT_OUTPUT_DIR = ROOT / "result" / "self_evolve"
DEFAULT_PROMPT_FILE = ROOT / "prompt" / "self_evolve_prompt.txt"
PROMPT_FILES = {
    "rag_table_join_selection": ROOT / "prompt" / "rag_table_join_selection_prompt.txt",
    "join_key_adjust": ROOT / "prompt" / "join_key_adjust_prompt.txt",
    "join_selection_agent": ROOT / "prompt" / "join_selection_agent_prompt.txt",
    "predict_pipeline_agent": ROOT / "prompt" / "predict_pipeline_agent_prompt.txt",
}


def parse_arguments(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    payload = json.loads(str(raw))
    if not isinstance(payload, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return payload


def parse_reflection(text: str) -> Dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model did not return reflection JSON.")
    payload = json.loads(raw[start : end + 1])
    if not isinstance(payload, dict) or not str(payload.get("reflection") or "").strip():
        raise ValueError("Reflection JSON is missing reflection.")
    changes = payload.get("changes")
    if not isinstance(changes, list):
        raise ValueError("Reflection JSON is missing changes.")
    return payload


def message_text(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        if message.get("tool_calls"):
            parts.append(json.dumps(message.get("tool_calls"), ensure_ascii=False))
    return "\n".join(parts)


def reasoning_text(message: Dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def run_tool(store: SelfEvolveStore, logs: Dict[str, Dict[str, Any]], name: str, arguments: Dict[str, Any]) -> Any:
    if name == "read_task_log":
        query_table = str(arguments.get("query_table") or "")
        if query_table not in logs:
            raise KeyError(f"Unknown query table: {query_table}")
        return logs[query_table]
    if name == "inspect_table":
        return store.inspect_table(
            str(arguments.get("table_name") or ""),
            arguments.get("columns"),
            int(arguments.get("n") or 8),
        )
    if name == "inspect_join_keys":
        return store.join_key_record(
            str(arguments.get("query_table") or ""),
            str(arguments.get("table_name") or ""),
            str(arguments.get("column_name") or ""),
            int(arguments.get("n") or 12),
        )
    if name == "search_candidate_metadata":
        return store.search_candidate_metadata(
            str(arguments.get("query_table") or ""),
            str(arguments.get("query") or ""),
            int(arguments.get("top_k") or 15),
        )
    raise ValueError(f"Unknown tool: {name}")


def chat(
    messages: List[Dict[str, Any]],
    model: str,
    timeout: int,
    system_prompt: str,
) -> Dict[str, Any]:
    url = chat_url()
    payload = {
        "model": model,
        "max_tokens": 8192,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
    }
    body = post_chat(url, payload, timeout, "Self-evolve call")
    choices = body.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    usage = repair_usage(
        normalize_usage(
            body,
            system_prompt,
            message_text(messages[1:]),
            url,
        )
    )
    return {
        "message": message,
        "text": extract_text(body),
        "reasoning": reasoning_text(message),
        "tool_calls": message.get("tool_calls") or [],
        "usage": usage,
        "elapsed_seconds": body.get("_elapsed_seconds"),
        "raw_message": message,
    }


def write_thinking_markdown(path: Path, turns: List[Dict[str, Any]], reflection: Optional[Dict[str, Any]]) -> None:
    lines = ["# Self-evolve thinking log", ""]
    for index, turn in enumerate(turns, start=1):
        lines.append(f"## Turn {index}")
        lines.append("")
        if turn.get("reasoning"):
            lines.append("### Reasoning")
            lines.append("")
            lines.append(str(turn["reasoning"]))
            lines.append("")
        if turn.get("text"):
            lines.append("### Assistant")
            lines.append("")
            lines.append(str(turn["text"]))
            lines.append("")
        for call in turn.get("tool_results") or []:
            lines.append(f"### Tool `{call.get('name')}`")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(call.get("arguments") or {}, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(call.get("result"), ensure_ascii=False, indent=2)[:20000])
            lines.append("```")
            lines.append("")
    if reflection:
        lines.append("## Final reflection")
        lines.append("")
        lines.append(str(reflection.get("reflection") or ""))
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(reflection.get("changes") or [], ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-evolve from the previous pipeline logs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--logs-only", action="store_true")
    args = parser.parse_args()

    store = SelfEvolveStore(
        root=ROOT,
        query_table_dir=ROOT / "data" / "source_tables" / "open_data_us",
        candidate_table_dir=ROOT / "binary_update",
        query_metadata_dir=ROOT / "data" / "metadata" / "query",
        candidate_metadata_dir=ROOT / "data" / "metadata" / "yadl_binary",
        adjust_dir=ROOT / "result" / "join_key_adjust",
        rag_dir=ROOT / "result" / "rag_results",
        rag_llm_dir=ROOT / "result" / "rag_llm_results",
        join_selection_dir=ROOT / "result" / "join_selection",
        predict_dir=ROOT / "result" / "predict_pipeline",
        prompt_files=PROMPT_FILES,
    )
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    task_logs = {}
    for query_table in store.task_names():
        task_log = store.build_task_log(query_table)
        task_logs[query_table] = task_log
        join_column = task_log["join_column"]
        out_path = log_dir / f"{query_table}__{join_column}.json"
        out_path.write_text(json.dumps(task_log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}")
    overview = store.build_overview(task_logs)
    overview_path = log_dir / "overview.json"
    overview_path.write_text(json.dumps(overview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {overview_path}")
    if args.logs_only:
        return

    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    user_prompt = (
        "Previous-run log summary for every task:\n"
        + json.dumps(overview, ensure_ascii=False)
        + "\n\nUse the tools when the summary is not enough. "
        "Return the reflection JSON after you finish inspecting."
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    turns: List[Dict[str, Any]] = []
    usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    reflection = None
    started = time.perf_counter()

    for turn_index in range(args.max_turns):
        response = chat(messages, args.model, args.timeout, system_prompt)
        add_usage(usage_total, response["usage"])
        turn: Dict[str, Any] = {
            "turn": turn_index + 1,
            "text": response["text"],
            "reasoning": response["reasoning"],
            "usage": response["usage"],
            "elapsed_seconds": response["elapsed_seconds"],
            "tool_results": [],
        }
        tool_calls = response["tool_calls"]
        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": response["message"].get("content") or "",
                    "tool_calls": tool_calls,
                }
            )
            for call in tool_calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                try:
                    arguments = parse_arguments(function.get("arguments"))
                    result = run_tool(store, task_logs, name, arguments)
                    error = None
                except Exception as exc:
                    arguments = {}
                    result = {"error": str(exc)}
                    error = str(exc)
                turn["tool_results"].append(
                    {"name": name, "arguments": arguments, "result": result, "error": error}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                print(f"turn {turn_index + 1}: {name}")
            turns.append(turn)
            continue

        messages.append({"role": "assistant", "content": response["text"]})
        turns.append(turn)
        try:
            reflection = parse_reflection(response["text"])
        except Exception as exc:
            print(f"turn {turn_index + 1}: reflection parse failed: {exc}")
            messages.append(
                {
                    "role": "user",
                    "content": "Return ONLY the reflection JSON with reflection and changes.",
                }
            )
            continue
        print(f"turn {turn_index + 1}: reflection received")
        break
    else:
        raise RuntimeError("Self-evolve did not return reflection JSON within the turn limit.")

    if reflection is None:
        raise RuntimeError("Self-evolve finished without reflection JSON.")

    proposed_dir = args.output_dir / "proposed"
    proposed_dir.mkdir(parents=True, exist_ok=True)
    for index, change in enumerate(reflection.get("changes") or [], start=1):
        prompt_text = change.get("proposed_prompt") if isinstance(change, dict) else None
        if isinstance(prompt_text, str) and prompt_text.strip():
            prompt_path = proposed_dir / f"change_{index}.txt"
            prompt_path.write_text(prompt_text.strip() + "\n", encoding="utf-8")

    thinking = {
        "model": args.model,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "usage": usage_total,
        "turns": turns,
        "reflection": reflection,
    }
    thinking_path = args.output_dir / "thinking.json"
    thinking_path.write_text(json.dumps(thinking, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_thinking_markdown(args.output_dir / "thinking.md", turns, reflection)
    reflection_path = args.output_dir / "reflection.json"
    reflection_path.write_text(json.dumps(reflection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"tokens in={usage_total['input_tokens']} out={usage_total['output_tokens']} "
        f"total={usage_total['total_tokens']}"
    )
    print(f"Wrote {thinking_path}")
    print(f"Wrote {reflection_path}")


if __name__ == "__main__":
    main()

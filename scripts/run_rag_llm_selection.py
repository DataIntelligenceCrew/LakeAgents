#!/usr/bin/env python3
"""Ask GPT-6.1 Terra to select tables and join columns from RAG top-20.

This step reads the remaining-table RAG results. Sketch-selected tables stay out.
The model sees only metadata:
table name, table description, column name, column description.

Each call records wall-clock time and token usage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.metadata_rag import load_table_metadata

DEFAULT_RAG_DIR = ROOT / "result" / "rag_results"
DEFAULT_QUERY_METADATA_DIR = ROOT / "data" / "metadata" / "query"
DEFAULT_OUTPUT_DIR = ROOT / "result" / "rag_llm_results"
DEFAULT_PROMPT_FILE = ROOT / "prompt" / "rag_table_join_selection_prompt.txt"
DEFAULT_MODEL = "gpt-6.1-terra"
DEFAULT_BASE_URL = "https://api.psydo.top"
USER_AGENT = "pipixia-client/1.0"
# Chat Completions on this gateway injects a hidden instructions block.
GATEWAY_INJECTED_INSTRUCTION_TOKENS = 3456
GATEWAY_INJECTION_DETECT_GAP = 3000


def query_join_fields(query_metadata: Dict[str, Any], join_column: str) -> Dict[str, str]:
    column_description = ""
    for column in query_metadata.get("columns") or []:
        if str(column.get("column_name") or "") == join_column:
            column_description = str(column.get("column_description") or "")
            break
    if not column_description:
        raise KeyError(f"Join column not found in query metadata: {join_column}")
    return {
        "table_name": str(query_metadata.get("table_name") or ""),
        "table_description": str(query_metadata.get("table_description") or ""),
        "column_name": join_column,
        "column_description": column_description,
    }


def build_user_prompt(query_fields: Dict[str, str], rag_hits: List[Dict[str, Any]]) -> str:
    lines = [
        "Query table:",
        f"table_name: {query_fields['table_name']}",
        f"table_description: {query_fields['table_description']}",
        f"column_name: {query_fields['column_name']}",
        f"column_description: {query_fields['column_description']}",
        "",
        f"RAG top-{len(rag_hits)} candidate columns:",
    ]
    for hit in rag_hits:
        lines.extend(
            [
                f"{hit['rank']}. table_name: {hit['table_name']}",
                f"   table_description: {hit['table_description']}",
                f"   column_name: {hit['column_name']}",
                f"   column_description: {hit['column_description']}",
            ]
        )
    return "\n".join(lines)


def api_key() -> str:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "XAI_API_KEY", "OPENAI_API_KEY"):
        value = os.environ.get(name)
        if value:
            return value
    raise RuntimeError("Set ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, XAI_API_KEY, or OPENAI_API_KEY.")


def chat_url() -> str:
    # Keep the working gateway. OPENAI_BASE_URL currently points at another provider.
    base = (
        os.environ.get("ANTHROPIC_BASE_URL")
        or os.environ.get("XAI_API_BASE")
        or DEFAULT_BASE_URL
    ).rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def extract_text(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    texts.append(str(item["text"]))
                elif isinstance(item, str):
                    texts.append(item)
            return "\n".join(texts)
    texts = []
    for item in payload.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
            texts.append(str(item["text"]))
    return "\n".join(texts)


def count_text_tokens(text: str) -> int:
    try:
        import tiktoken

        encoder = tiktoken.get_encoding("o200k_base")
        return len(encoder.encode(text or ""))
    except Exception:
        return max(1, round(len(text or "") / 4)) if text else 0


def local_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    return count_text_tokens(system_prompt) + count_text_tokens(user_prompt)


def injected_instruction_tokens(
    payload: Dict[str, Any],
    gateway_input_tokens: int,
    local_input_tokens: int,
    base_url: str,
) -> int:
    usage = payload.get("usage") or {}
    attribution = usage.get("attribution") or {}
    request_fields = attribution.get("request_fields") or {}
    instructions = request_fields.get("instructions") or {}
    attributed = int(instructions.get("input_tokens") or 0)
    if attributed >= GATEWAY_INJECTION_DETECT_GAP:
        return attributed

    url = (base_url or "").lower()
    if "psydo.top" not in url or "chat/completions" not in url:
        return 0
    gap = gateway_input_tokens - local_input_tokens
    if gap >= GATEWAY_INJECTION_DETECT_GAP and gateway_input_tokens >= GATEWAY_INJECTED_INSTRUCTION_TOKENS:
        return GATEWAY_INJECTED_INSTRUCTION_TOKENS
    return 0


def normalize_usage(
    payload: Dict[str, Any],
    system_prompt: str = "",
    user_prompt: str = "",
    base_url: str = "",
) -> Dict[str, int]:
    usage = payload.get("usage") or {}
    gateway_input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    local_input_tokens = local_prompt_tokens(system_prompt, user_prompt)
    injected_tokens = injected_instruction_tokens(
        payload,
        gateway_input_tokens,
        local_input_tokens,
        base_url,
    )
    input_tokens = max(0, gateway_input_tokens - injected_tokens)
    cache_read = int(
        usage.get("cache_read_input_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or (usage.get("input_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    cache_write = int(
        usage.get("cache_creation_input_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cache_write_tokens")
        or (usage.get("input_tokens_details") or {}).get("cache_write_tokens")
        or 0
    )
    thinking = 0
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    if isinstance(details, dict):
        thinking = int(details.get("thinking_tokens") or details.get("reasoning_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "local_input_tokens": local_input_tokens,
        "gateway_input_tokens": gateway_input_tokens,
        "injected_instruction_tokens": injected_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "thinking_tokens": thinking,
    }


def parse_selection(text: str) -> Dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"Model did not return JSON: {text[:300]}")
    payload = json.loads(raw[start : end + 1])
    selected = payload.get("selected")
    if not isinstance(selected, list):
        raise ValueError("JSON is missing a selected list.")
    cleaned = []
    for item in selected:
        if not isinstance(item, dict):
            continue
        table_name = str(item.get("table_name") or "").strip()
        column_name = str(item.get("column_name") or "").strip()
        if not table_name or not column_name:
            continue
        cleaned.append(
            {
                "table_name": table_name,
                "column_name": column_name,
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    return {"selected": cleaned}


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    timeout: int,
    parse_selection_json: bool = True,
    max_tokens: int = 2048,
) -> Dict[str, Any]:
    url = chat_url()
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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
    text = extract_text(body)
    if not text.strip():
        raise RuntimeError(f"LLM returned empty text after {elapsed:.2f}s")
    result = {
        "base_url": url,
        "model": body.get("model") or model,
        "raw_text": text,
        "elapsed_seconds": round(elapsed, 3),
        "usage": normalize_usage(body, system_prompt, user_prompt, url),
    }
    if parse_selection_json:
        result["parsed"] = parse_selection(text)
    return result


def allowed_pairs(rag_hits: List[Dict[str, Any]]) -> set:
    return {(hit["table_name"], hit["column_name"]) for hit in rag_hits}


def run_one(rag_path: Path, args: argparse.Namespace, system_prompt: str) -> Dict[str, Any]:
    rag_result = json.loads(rag_path.read_text(encoding="utf-8"))
    query_table = rag_result["query_table"]
    join_column = rag_result["join_column"]
    query_metadata = load_table_metadata(args.query_metadata_dir / f"{query_table}.json")
    query_fields = query_join_fields(query_metadata, join_column)
    rag_hits = rag_result.get("rag_hits") or []
    user_prompt = build_user_prompt(query_fields, rag_hits)
    llm_result = call_llm(system_prompt, user_prompt, args.model, args.timeout)

    allowed = allowed_pairs(rag_hits)
    selected = []
    rejected = []
    for item in llm_result["parsed"]["selected"]:
        pair = (item["table_name"], item["column_name"])
        if pair in allowed:
            selected.append(item)
        else:
            rejected.append(item)

    result = {
        "query_table": query_table,
        "join_column": join_column,
        "model": llm_result["model"],
        "base_url": llm_result["base_url"],
        "rag_top_k": len(rag_hits),
        "elapsed_seconds": llm_result["elapsed_seconds"],
        "usage": llm_result["usage"],
        "selected": selected,
        "rejected_outside_rag": rejected,
        "raw_text": llm_result["raw_text"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / rag_path.name
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    usage = result["usage"]
    print(
        f"\n{query_table} | join={join_column} | selected={len(selected)} | "
        f"time={result['elapsed_seconds']:.3f}s | "
        f"in={usage['input_tokens']} out={usage['output_tokens']} total={usage['total_tokens']}"
    )
    for item in selected:
        print(f"  {item['table_name']:32} {item['column_name']}  {item['reason']}")
    if not selected:
        print("  (none)")
    print(f"Wrote {out_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPT-6.1 Terra selection over metadata RAG top-20.")
    parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    parser.add_argument("--query-metadata-dir", type=Path, default=DEFAULT_QUERY_METADATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--query-table", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    rag_files = sorted(
        path for path in args.rag_dir.glob("*__*.json") if path.name != "summary.json"
    )
    if args.query_table:
        rag_files = [path for path in rag_files if path.name.startswith(args.query_table + "__")]
    if not rag_files:
        raise SystemExit("No RAG result files found.")

    summaries = []
    total_elapsed = 0.0
    total_input = 0
    total_output = 0
    for rag_path in rag_files:
        result = run_one(rag_path, args, system_prompt)
        usage = result["usage"]
        total_elapsed += float(result["elapsed_seconds"])
        total_input += int(usage["input_tokens"])
        total_output += int(usage["output_tokens"])
        summaries.append(
            {
                "query_table": result["query_table"],
                "join_column": result["join_column"],
                "elapsed_seconds": result["elapsed_seconds"],
                "usage": usage,
                "selected": result["selected"],
            }
        )
    summary = {
        "model": args.model,
        "n_queries": len(summaries),
        "total_elapsed_seconds": round(total_elapsed, 3),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "results": summaries,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nTotal time={summary['total_elapsed_seconds']:.3f}s | "
        f"in={total_input} out={total_output} total={total_input + total_output}"
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

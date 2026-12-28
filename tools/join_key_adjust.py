"""Load and apply generated hardcoded join-key adjustment functions."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

AdjustFn = Callable[[Any], List[str]]

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "set": set,
    "sorted": sorted,
    "str": str,
    "tuple": tuple,
    "zip": zip,
}


def strip_code_fence(text: str) -> str:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("python"):
            raw = raw[6:]
        raw = raw.strip()
    lines = [line for line in raw.splitlines() if line.strip() != "import re"]
    return "\n".join(lines).strip()


def _clean_keys(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, Iterable):
        values = [values]
    keys = []
    seen = set()
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        keys.append(text)
    return keys


def load_adjusters(path: Path) -> Tuple[AdjustFn, AdjustFn]:
    source = path.read_text(encoding="utf-8")
    namespace: Dict[str, Any] = {"re": re, "__builtins__": SAFE_BUILTINS}
    exec(compile(source, str(path), "exec"), namespace, namespace)
    query_fn = namespace.get("adjust_query_key")
    candidate_fn = namespace.get("adjust_candidate_key")
    if not callable(query_fn) or not callable(candidate_fn):
        raise ValueError(f"Adjust file must define adjust_query_key and adjust_candidate_key: {path}")

    def wrap(fn: AdjustFn) -> AdjustFn:
        def inner(value: Any) -> List[str]:
            return _clean_keys(fn(value))

        return inner

    return wrap(query_fn), wrap(candidate_fn)


def apply_adjuster(series, fn: AdjustFn) -> List[List[str]]:
    return [fn(value) for value in series.tolist()]


def adjust_file_name(query_table: str, join_column: str, table_name: str, column_name: str) -> str:
    safe_join = join_column.replace("/", "_")
    safe_col = column_name.replace("/", "_")
    return f"{query_table}__{safe_join}__{table_name}__{safe_col}.py"


def find_adjust_file(
    adjust_dir: Path,
    query_table: str,
    join_column: str,
    table_name: str,
    column_name: str,
) -> Optional[Path]:
    path = adjust_dir / adjust_file_name(query_table, join_column, table_name, column_name)
    return path if path.exists() else None


def key_overlap(query_keys: Sequence[Sequence[str]], candidate_keys: Sequence[Sequence[str]]) -> Dict[str, int]:
    query_set = {key for keys in query_keys for key in keys}
    candidate_set = {key for keys in candidate_keys for key in keys}
    overlap = query_set & candidate_set
    query_hits = sum(1 for keys in query_keys if set(keys) & candidate_set)
    return {
        "query_keys": len(query_set),
        "candidate_keys": len(candidate_set),
        "overlap_keys": len(overlap),
        "query_rows_hit": query_hits,
    }

"""Assemble previous-run logs and table inspections for self-evolve."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from tools.column_candidates import GOLD_COLUMNS
from tools.join_key_adjust import apply_adjuster, find_adjust_file, key_overlap, load_adjusters
from tools.join_selection import load_table, normalize_key, resolve_query_path
from tools.metadata_rag import load_table_metadata, retrieve_top_columns

HIDDEN_COLUMNS = set(GOLD_COLUMNS) | {"col_to_embed", "yago3_col_to_embed"}


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def annotate_stepwise(steps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    current: Optional[float] = None
    annotated = []
    for step in steps:
        item = dict(step)
        score = step.get("validation_score")
        score_value = None if score is None else float(score)
        if step.get("action") == "baseline":
            current = score_value
            item["delta"] = 0.0
        elif current is None or score_value is None:
            item["delta"] = None
        else:
            item["delta"] = round(score_value - current, 4)
            if step.get("action") == "keep":
                current = score_value
        annotated.append(item)
    return annotated


def annotate_trials(trials: Sequence[Dict[str, Any]], baseline: Optional[float]) -> List[Dict[str, Any]]:
    annotated = []
    for trial in trials:
        item = dict(trial)
        score = trial.get("validation_score")
        if baseline is None or score is None:
            item["delta_vs_query_only"] = None
        else:
            item["delta_vs_query_only"] = round(float(score) - float(baseline), 4)
        annotated.append(item)
    return annotated


class SelfEvolveStore:
    def __init__(
        self,
        root: Path,
        query_table_dir: Path,
        candidate_table_dir: Path,
        query_metadata_dir: Path,
        candidate_metadata_dir: Path,
        adjust_dir: Path,
        rag_dir: Path,
        rag_llm_dir: Path,
        join_selection_dir: Path,
        predict_dir: Path,
        prompt_files: Dict[str, Path],
    ) -> None:
        self.root = root
        self.query_table_dir = query_table_dir
        self.candidate_table_dir = candidate_table_dir
        self.query_metadata_dir = query_metadata_dir
        self.candidate_metadata_dir = candidate_metadata_dir
        self.adjust_dir = adjust_dir
        self.rag_dir = rag_dir
        self.rag_llm_dir = rag_llm_dir
        self.join_selection_dir = join_selection_dir
        self.predict_dir = predict_dir
        self.prompt_files = prompt_files
        self._tables: Dict[str, pd.DataFrame] = {}

    def task_names(self) -> List[str]:
        names = []
        for path in sorted(self.join_selection_dir.glob("*.json")):
            if path.name == "summary.json":
                continue
            payload = read_json(path)
            if payload.get("query_table"):
                names.append(str(payload["query_table"]))
        return names

    def _query_df(self, query_table: str) -> pd.DataFrame:
        key = f"query::{query_table}"
        if key not in self._tables:
            self._tables[key] = load_table(resolve_query_path(self.query_table_dir, query_table))
        return self._tables[key]

    def _candidate_df(self, table_name: str) -> pd.DataFrame:
        key = f"candidate::{table_name}"
        if key not in self._tables:
            path = self.candidate_table_dir / f"{table_name}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Candidate table not found: {table_name}")
            self._tables[key] = load_table(path)
        return self._tables[key]

    def _join_column(self, query_table: str) -> str:
        join_selection = self._find_task_file(self.join_selection_dir, query_table)
        return str(read_json(join_selection).get("join_column") or "")

    def _find_task_file(self, directory: Path, query_table: str) -> Path:
        matches = sorted(directory.glob(f"{query_table}__*.json"))
        if not matches:
            raise FileNotFoundError(f"No log for {query_table} in {directory}")
        return matches[0]

    def _key_lists(self, query_table: str, table_name: str, column_name: str):
        join_column = self._join_column(query_table)
        query_df = self._query_df(query_table)
        candidate_df = self._candidate_df(table_name)
        adjust_path = find_adjust_file(self.adjust_dir, query_table, join_column, table_name, column_name)
        if adjust_path is None:
            query_keys = [[normalize_key(value)] if normalize_key(value) else [] for value in query_df[join_column].tolist()]
            candidate_keys = [
                [normalize_key(value)] if normalize_key(value) else [] for value in candidate_df[column_name].tolist()
            ]
            return query_keys, candidate_keys, None, "normalize"
        query_fn, candidate_fn = load_adjusters(adjust_path)
        return (
            apply_adjuster(query_df[join_column], query_fn),
            apply_adjuster(candidate_df[column_name], candidate_fn),
            adjust_path,
            "adjust",
        )

    def join_key_record(self, query_table: str, table_name: str, column_name: str, sample_n: int = 12) -> Dict[str, Any]:
        join_column = self._join_column(query_table)
        query_df = self._query_df(query_table)
        candidate_df = self._candidate_df(table_name)
        query_keys, candidate_keys, adjust_path, method = self._key_lists(query_table, table_name, column_name)
        overlap = key_overlap(query_keys, candidate_keys)
        record: Dict[str, Any] = {
            "query_table": query_table,
            "join_column": join_column,
            "table_name": table_name,
            "column_name": column_name,
            "method": method,
            "overlap": overlap,
            "query_samples": _sample_values(query_df[join_column], sample_n),
            "candidate_samples": _sample_values(candidate_df[column_name], sample_n),
            "adjusted_query_samples": _sample_key_lists(query_keys, sample_n),
            "adjusted_candidate_samples": _sample_key_lists(candidate_keys, sample_n),
        }
        if adjust_path is not None:
            meta = read_json(adjust_path.with_suffix(".json"))
            record["code"] = meta.get("code") or adjust_path.read_text(encoding="utf-8")
            record["logged_overlap"] = meta.get("overlap")
            record["logged_query_samples"] = meta.get("query_samples")
            record["logged_candidate_samples"] = meta.get("candidate_samples")
        return record

    def build_task_log(self, query_table: str) -> Dict[str, Any]:
        rag = read_json(self._find_task_file(self.rag_dir, query_table))
        rag_llm = read_json(self._find_task_file(self.rag_llm_dir, query_table))
        join_selection = read_json(self._find_task_file(self.join_selection_dir, query_table))
        predict = read_json(self._find_task_file(self.predict_dir, query_table))
        join_column = str(join_selection.get("join_column") or rag.get("join_column") or "")
        tool_result = join_selection.get("tool_result") or {}
        baseline = ((join_selection.get("before_augment") or {}).get("validation") or {}).get("score")
        join_keys = []
        for pair in join_selection.get("selected_pairs") or []:
            table_name = str(pair.get("table_name") or "")
            column_name = str(pair.get("column_name") or "")
            if not table_name or not column_name:
                continue
            try:
                join_keys.append(self.join_key_record(query_table, table_name, column_name))
            except Exception as exc:
                join_keys.append(
                    {
                        "table_name": table_name,
                        "column_name": column_name,
                        "error": str(exc),
                    }
                )
        return {
            "query_table": query_table,
            "join_column": join_column,
            "task": join_selection.get("task") or predict.get("task"),
            "retrieval": {
                "sketch_tables": rag.get("sketch_tables") or [],
                "rag_top_k": rag.get("rag_top_k"),
                "rag_hits": rag.get("rag_hits") or [],
                "leftover_selected": rag_llm.get("selected") or [],
                "leftover_rejected_outside_rag": rag_llm.get("rejected_outside_rag") or [],
                "leftover_reason_text": rag_llm.get("raw_text"),
            },
            "join_keys": join_keys,
            "augment_column": {
                "choice": join_selection.get("choice"),
                "selected_pairs": join_selection.get("selected_pairs") or [],
                "split_candidates": join_selection.get("split_candidates") or [],
                "default_k": join_selection.get("default_k"),
                "before_augment": join_selection.get("before_augment"),
                "after_augment": {
                    "kept_candidate_ids": (join_selection.get("after_augment") or {}).get("kept_candidate_ids"),
                    "kept_candidates": (join_selection.get("after_augment") or {}).get("kept_candidates"),
                    "validation": (join_selection.get("after_augment") or {}).get("validation"),
                    "test": (join_selection.get("after_augment") or {}).get("test"),
                },
                "comparison": join_selection.get("comparison"),
                "best_single_trials": annotate_trials(tool_result.get("trials") or [], baseline),
                "stepwise_steps": annotate_stepwise(tool_result.get("steps") or []),
                "top_k": tool_result.get("k"),
                "llm_reason": (join_selection.get("choice") or {}).get("reason"),
            },
            "prediction": {
                "kept_columns": predict.get("kept_columns"),
                "profile": (predict.get("llm_input") or {}).get("profile"),
                "choice": predict.get("choice"),
                "before_query_only": predict.get("before_query_only"),
                "after_pipeline": predict.get("after_pipeline"),
                "comparison": predict.get("comparison"),
            },
        }

    def build_overview(self, task_logs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        tasks = []
        for query_table, log in task_logs.items():
            augment = log.get("augment_column") or {}
            prediction = log.get("prediction") or {}
            retrieval = log.get("retrieval") or {}
            tasks.append(
                {
                    "query_table": query_table,
                    "join_column": log.get("join_column"),
                    "task": log.get("task"),
                    "n_sketch_tables": len(retrieval.get("sketch_tables") or []),
                    "rag_top20": [
                        {
                            "rank": hit.get("rank"),
                            "score": hit.get("score"),
                            "table_name": hit.get("table_name"),
                            "column_name": hit.get("column_name"),
                        }
                        for hit in retrieval.get("rag_hits") or []
                    ],
                    "leftover_selected": retrieval.get("leftover_selected") or [],
                    "join_key_overlap": [
                        {
                            "table_name": item.get("table_name"),
                            "column_name": item.get("column_name"),
                            "method": item.get("method"),
                            "overlap_keys": (item.get("overlap") or {}).get("overlap_keys"),
                            "query_rows_hit": (item.get("overlap") or {}).get("query_rows_hit"),
                            "query_keys": (item.get("overlap") or {}).get("query_keys"),
                        }
                        for item in log.get("join_keys") or []
                    ],
                    "augment_tool": (augment.get("choice") or {}).get("tool"),
                    "augment_reason": augment.get("llm_reason"),
                    "kept_candidate_ids": (augment.get("after_augment") or {}).get("kept_candidate_ids"),
                    "augment_comparison": augment.get("comparison"),
                    "stepwise_steps": augment.get("stepwise_steps") or [],
                    "best_single_trials": augment.get("best_single_trials") or [],
                    "prediction_choice": prediction.get("choice"),
                    "prediction_profile": prediction.get("profile"),
                    "prediction_comparison": prediction.get("comparison"),
                }
            )
        prompts = {
            name: path.read_text(encoding="utf-8")
            for name, path in self.prompt_files.items()
            if path.exists()
        }
        return {"tasks": tasks, "prompts": prompts}

    def inspect_table(self, table_name: str, columns: Optional[Sequence[str]] = None, n: int = 8) -> Dict[str, Any]:
        n = max(1, min(int(n), 20))
        query_names = set(self.task_names())
        if table_name in query_names or (self.query_table_dir / f"{table_name}.parquet").exists():
            try:
                frame = self._query_df(table_name)
                source = "query"
            except Exception:
                frame = self._candidate_df(table_name)
                source = "candidate"
        else:
            frame = self._candidate_df(table_name)
            source = "candidate"
        visible = [column for column in frame.columns if column not in HIDDEN_COLUMNS]
        if columns:
            requested = [column for column in columns if column in visible]
            missing = [column for column in columns if column not in frame.columns]
            hidden = [column for column in columns if column in HIDDEN_COLUMNS]
        else:
            requested = visible
            missing = []
            hidden = []
        view = frame[requested] if requested else frame.iloc[:, 0:0]
        profile = []
        for column in requested:
            series = view[column]
            profile.append(
                {
                    "column": column,
                    "dtype": str(series.dtype),
                    "missing_rate": round(float(series.isna().mean()), 4),
                    "nunique": int(series.nunique(dropna=True)),
                }
            )
        sample = view.head(n).where(pd.notna(view.head(n)), None)
        return {
            "table_name": table_name,
            "source": source,
            "n_rows": int(len(frame)),
            "columns": visible,
            "profile": profile,
            "sample_rows": sample.to_dict(orient="records"),
            "missing_columns": missing,
            "hidden_columns": hidden,
        }

    def search_candidate_metadata(self, query_table: str, query: str, top_k: int = 15) -> Dict[str, Any]:
        rag = read_json(self._find_task_file(self.rag_dir, query_table))
        sketch = set(rag.get("sketch_tables") or [])
        rag_rank = {
            (hit.get("table_name"), hit.get("column_name")): hit.get("rank")
            for hit in rag.get("rag_hits") or []
        }
        metadata = load_table_metadata(self.query_metadata_dir / f"{query_table}.json")
        join_column = self._join_column(query_table)
        hits = retrieve_top_columns(
            query_metadata={
                **metadata,
                "table_description": f"{metadata.get('table_description') or ''} {query}".strip(),
            },
            join_column=join_column,
            candidate_metadata_dir=self.candidate_metadata_dir,
            top_k=max(1, min(int(top_k), 30)),
            exclude_tables=[],
        )
        results = []
        for hit in hits:
            pair = (hit.get("table_name"), hit.get("column_name"))
            results.append(
                {
                    "table_name": hit.get("table_name"),
                    "column_name": hit.get("column_name"),
                    "table_description": hit.get("table_description"),
                    "column_description": hit.get("column_description"),
                    "score": hit.get("score"),
                    "in_sketch": hit.get("table_name") in sketch,
                    "rag_rank": rag_rank.get(pair),
                }
            )
        return {"query_table": query_table, "query": query, "results": results}


def _sample_values(series: pd.Series, n: int) -> List[str]:
    values = []
    seen = set()
    for value in series.dropna().tolist():
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        values.append(text)
        if len(values) >= n:
            break
    return values


def _sample_key_lists(key_lists: Sequence[Sequence[str]], n: int) -> List[List[str]]:
    samples = []
    seen = set()
    for keys in key_lists:
        text = tuple(keys)
        if not keys or text in seen:
            continue
        seen.add(text)
        samples.append(list(keys))
        if len(samples) >= n:
            break
    return samples


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_task_log",
            "description": "Read the full previous-run log for one query task.",
            "parameters": {
                "type": "object",
                "properties": {"query_table": {"type": "string"}},
                "required": ["query_table"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_table",
            "description": "Look at original table columns, missing rates, unique counts, and sample rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_name": {"type": "string"},
                    "columns": {"type": "array", "items": {"type": "string"}},
                    "n": {"type": "integer"},
                },
                "required": ["table_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_join_keys",
            "description": "Read raw and adjusted join-key samples and recompute overlap on the original tables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_table": {"type": "string"},
                    "table_name": {"type": "string"},
                    "column_name": {"type": "string"},
                    "n": {"type": "integer"},
                },
                "required": ["query_table", "table_name", "column_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_candidate_metadata",
            "description": "Search candidate table and column metadata, including columns outside the RAG top-20.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_table": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query_table", "query"],
                "additionalProperties": False,
            },
        },
    },
]

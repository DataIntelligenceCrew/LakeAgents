"""Join-selection tools over split candidate columns.

Each candidate is one join column plus one feature column. The three tools
join those units, train a model, and return the kept candidates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from tools.column_candidates import GOLD_COLUMNS
from tools.composite_keys import query_join_values
from tools.join_key_adjust import find_adjust_file, load_adjusters
from tools.normalize import normalize_value

RANDOM_STATE = 42
DEFAULT_TOP_K = 3
DROP_QUERY_COLS = set(GOLD_COLUMNS)


def normalize_key(value) -> str:
    normalized = normalize_value(value)
    if normalized is None or (isinstance(normalized, float) and np.isnan(normalized)) or pd.isna(normalized):
        return ""
    return str(normalized)


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def resolve_query_path(query_dir: Path, query_table: str) -> Path:
    candidates = [
        query_dir / f"{query_table}.parquet",
        query_dir / f"{query_table}.csv",
        query_dir / f"{query_table}-open_data.parquet",
        query_dir / f"{query_table}-open_data.csv",
    ]
    existing = [path for path in candidates if path.exists()]
    if not existing:
        raise FileNotFoundError(query_table)
    for path in existing:
        df = load_table(path)
        if "target" in df.columns:
            return path
    return existing[0]


def resolve_candidate_path(candidate_dir: Path, table_name: str) -> Path:
    for path in (
        candidate_dir / f"{table_name}.parquet",
        candidate_dir / f"{table_name}.csv",
    ):
        if path.exists():
            return path
    raise FileNotFoundError(table_name)


class JoinSelectionEngine:
    def __init__(
        self,
        query_df: pd.DataFrame,
        query_join_column: str,
        task: str,
        candidates: Sequence[Dict[str, Any]],
        candidate_dir: Path,
        query_table: str,
        adjust_dir: Path,
        default_k: int = DEFAULT_TOP_K,
    ) -> None:
        if query_join_column not in query_df.columns:
            raise KeyError(f"{query_join_column} not in query table")
        if "target" not in query_df.columns:
            raise KeyError("query table is missing target")
        self.query_df = query_df.reset_index(drop=True)
        self.query_join_column = query_join_column
        self.task = task
        self.candidates = list(candidates)
        self.candidate_by_id = {item["candidate_id"]: item for item in self.candidates}
        self.candidate_dir = candidate_dir
        self.query_table = query_table
        self.adjust_dir = adjust_dir
        self.default_k = default_k
        self.train_idx, self.val_idx, self.test_idx = self._make_splits()
        self._adjust_cache: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
        self._agg_cache: Dict[str, pd.DataFrame] = {}
        self._containment_cache: Dict[Tuple[str, str], float] = {}
        self._joined_cache: Dict[Tuple[str, ...], pd.DataFrame] = {}

    def _make_splits(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.arange(len(self.query_df))
        target = self.query_df["target"]
        stratify = target if self.task == "classification" and target.nunique() > 1 else None
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
        train_val_target = target.iloc[train_val_idx]
        stratify_val = (
            train_val_target
            if self.task == "classification" and train_val_target.nunique() > 1
            else None
        )
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=stratify_val,
        )
        return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)

    def _load_adjusters(self, table_name: str, join_column: str):
        key = (table_name, join_column)
        if key not in self._adjust_cache:
            path = find_adjust_file(
                self.adjust_dir,
                self.query_table,
                self.query_join_column,
                table_name,
                join_column,
            )
            if path is None:
                self._adjust_cache[key] = (None, None)
            else:
                self._adjust_cache[key] = load_adjusters(path)
        return self._adjust_cache[key]

    def _query_values(self) -> List[str]:
        return query_join_values(self.query_df, self.query_table, self.query_join_column)

    def _query_keys(self, table_name: str, join_column: str) -> List[List[str]]:
        query_adjust, _ = self._load_adjusters(table_name, join_column)
        values = self._query_values()
        if query_adjust is None:
            return [[normalize_key(value)] if normalize_key(value) else [] for value in values]
        return [query_adjust(value) for value in values]

    def containment(self, table_name: str, join_column: str) -> float:
        key = (table_name, join_column)
        if key in self._containment_cache:
            return self._containment_cache[key]
        _, candidate_adjust = self._load_adjusters(table_name, join_column)
        path = resolve_candidate_path(self.candidate_dir, table_name)
        candidate_df = load_table(path)
        if join_column not in candidate_df.columns:
            raise KeyError(f"{join_column} not in {table_name}")
        if candidate_adjust is None:
            candidate_keys = {
                normalize_key(value)
                for value in candidate_df[join_column].tolist()
                if normalize_key(value)
            }
        else:
            candidate_keys = {
                item
                for value in candidate_df[join_column].tolist()
                for item in candidate_adjust(value)
            }
        query_keys = {item for keys in self._query_keys(table_name, join_column) for item in keys}
        score = (len(query_keys & candidate_keys) / len(query_keys)) if query_keys else 0.0
        self._containment_cache[key] = float(score)
        return float(score)

    def _aggregate_candidate(self, candidate: Dict[str, Any]) -> pd.DataFrame:
        candidate_id = candidate["candidate_id"]
        if candidate_id in self._agg_cache:
            return self._agg_cache[candidate_id]
        table_name = candidate["table_name"]
        join_column = candidate["join_column"]
        feature_column = candidate["candidate_column"]
        path = resolve_candidate_path(self.candidate_dir, table_name)
        df = load_table(path)
        if join_column not in df.columns:
            raise KeyError(f"{join_column} not in {table_name}")
        if feature_column not in df.columns:
            raise KeyError(f"{feature_column} not in {table_name}")
        _, candidate_adjust = self._load_adjusters(table_name, join_column)
        work = df[[join_column, feature_column]].copy()
        if candidate_adjust is None:
            work["_keys"] = work[join_column].map(
                lambda value: [normalize_key(value)] if normalize_key(value) else []
            )
        else:
            work["_keys"] = work[join_column].map(candidate_adjust)
        work = work.explode("_keys").dropna(subset=["_keys"])
        work = work[work["_keys"] != ""]
        grouped = work.groupby("_keys", dropna=False)
        prefix = f"{table_name}__{join_column}__{feature_column}"
        out = pd.DataFrame(
            {
                "_join_key": grouped.size().index,
                f"{prefix}__match_count": grouped.size().values,
            }
        )
        numeric = pd.to_numeric(work[feature_column], errors="coerce")
        if numeric.notna().mean() >= 0.8:
            tmp = work[["_keys"]].copy()
            tmp["_num"] = numeric
            stats = tmp.groupby("_keys")["_num"].agg(["mean", "std"])
            out[f"{prefix}__mean"] = stats["mean"].values
            out[f"{prefix}__std"] = stats["std"].fillna(0).values
        else:
            out[f"{prefix}__nunique"] = grouped[feature_column].nunique().values
        self._agg_cache[candidate_id] = out
        return out

    def candidate_coverage(self, candidate_id: str) -> Dict[str, float]:
        joined = self.join_candidates([candidate_id])
        match_cols = [column for column in joined.columns if column.endswith("__match_count")]
        feature_cols = [
            column
            for column in joined.columns
            if column not in self.query_df.columns and not column.endswith("__match_count")
        ]
        matched = 0.0
        if match_cols:
            matched = float((joined[match_cols[0]].fillna(0) > 0).mean())
        missing = 1.0
        if feature_cols:
            missing = float(joined[feature_cols].isna().all(axis=1).mean())
        return {
            "matched_row_fraction": round(matched, 4),
            "missing_rate": round(missing, 4),
        }

    def join_candidates(self, candidate_ids: Sequence[str]) -> pd.DataFrame:
        cache_key = tuple(candidate_ids)
        if cache_key in self._joined_cache:
            return self._joined_cache[cache_key]
        merged = self.query_df.copy()
        merged["_row_id"] = range(len(merged))
        for candidate_id in candidate_ids:
            candidate = self.candidate_by_id[candidate_id]
            query_adjust, _ = self._load_adjusters(candidate["table_name"], candidate["join_column"])
            left = merged[["_row_id"]].copy()
            query_values = self._query_values()
            if query_adjust is None:
                left["_join_key"] = [normalize_key(value) for value in query_values]
            else:
                left["_join_key"] = [query_adjust(value) for value in query_values]
                left = left.explode("_join_key")
            agg = self._aggregate_candidate(candidate)
            joined = left.merge(agg, on="_join_key", how="left")
            feature_cols = [column for column in agg.columns if column != "_join_key"]
            reduced = joined.groupby("_row_id", dropna=False)[feature_cols].first()
            for column in feature_cols:
                merged[column] = merged["_row_id"].map(reduced[column])
        joined_df = merged.drop(columns=["_row_id"])
        self._joined_cache[cache_key] = joined_df
        return joined_df

    def _prepare_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        y = df["target"]
        drop_cols = [column for column in DROP_QUERY_COLS if column in df.columns]
        x = df.drop(columns=drop_cols)
        return x, y

    def _fit_score(
        self,
        df: pd.DataFrame,
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
    ) -> Dict[str, Any]:
        x, y = self._prepare_xy(df)
        usable_cols = [column for column in x.columns if x.iloc[train_idx][column].notna().any()]
        x = x[usable_cols]
        x_train, y_train = x.iloc[train_idx], y.iloc[train_idx]
        x_eval, y_eval = x.iloc[eval_idx], y.iloc[eval_idx]
        numeric_cols = [column for column in x.columns if pd.api.types.is_numeric_dtype(x[column])]
        categorical_cols = [column for column in x.columns if column not in numeric_cols]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), numeric_cols),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                        ]
                    ),
                    categorical_cols,
                ),
            ]
        )
        if self.task == "classification":
            model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
            metric_name = "f1"
        else:
            model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
            metric_name = "r2"
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_eval)
        if self.task == "classification":
            score = f1_score(y_eval, pred, average="binary")
        else:
            score = r2_score(y_eval, pred)
        return {
            "metric": metric_name,
            "score": round(float(score), 4),
            "n_features": int(x.shape[1]),
        }

    def score_candidates(
        self,
        candidate_ids: Sequence[str],
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
    ) -> Dict[str, Any]:
        joined = self.join_candidates(candidate_ids) if candidate_ids else self.query_df
        metrics = self._fit_score(joined, train_idx, eval_idx)
        matched_rows = 0
        if candidate_ids:
            match_cols = [column for column in joined.columns if column.endswith("__match_count")]
            if match_cols:
                matched_rows = int((joined[match_cols].fillna(0).sum(axis=1) > 0).sum())
        metrics["matched_rows"] = matched_rows
        metrics["n_rows"] = int(len(joined))
        return metrics

    def _finalize(self, tool: str, kept_ids: Sequence[str], extra: Dict[str, Any]) -> Dict[str, Any]:
        train_val_idx = np.concatenate([self.train_idx, self.val_idx])
        val_metrics = self.score_candidates(kept_ids, self.train_idx, self.val_idx)
        test_metrics = self.score_candidates(kept_ids, train_val_idx, self.test_idx)
        kept = [self.candidate_by_id[candidate_id] for candidate_id in kept_ids]
        result = {
            "tool": tool,
            "kept_candidate_ids": list(kept_ids),
            "kept_candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "table_name": item["table_name"],
                    "join_column": item["join_column"],
                    "candidate_column": item["candidate_column"],
                    "retrieval_rank": item["retrieval_rank"],
                }
                for item in kept
            ],
            "validation": val_metrics,
            "test": test_metrics,
        }
        result.update(extra)
        return result

    def top_k_full_join(self, k: Optional[int] = None) -> Dict[str, Any]:
        if not self.candidates:
            return self._finalize("top_k_full_join", [], {"k": 0})
        use_k = self.default_k if k is None else int(k)
        use_k = max(1, min(use_k, len(self.candidates)))
        ranked = sorted(
            self.candidates,
            key=lambda item: (item["retrieval_rank"], item.get("split_rank", 0), item["candidate_id"]),
        )
        kept_ids = [item["candidate_id"] for item in ranked[:use_k]]
        return self._finalize("top_k_full_join", kept_ids, {"k": use_k})

    def best_single_join(self) -> Dict[str, Any]:
        trials = []
        best_id = None
        best_score = None
        for candidate in self.candidates:
            metrics = self.score_candidates([candidate["candidate_id"]], self.train_idx, self.val_idx)
            trials.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "validation_score": metrics["score"],
                    "metric": metrics["metric"],
                }
            )
            if best_score is None or metrics["score"] > best_score:
                best_score = metrics["score"]
                best_id = candidate["candidate_id"]
        kept_ids = [best_id] if best_id else []
        return self._finalize("best_single_join", kept_ids, {"trials": trials})

    def stepwise_greedy_join(self) -> Dict[str, Any]:
        baseline = self.score_candidates([], self.train_idx, self.val_idx)
        current_score = baseline["score"]
        kept_ids: List[str] = []
        ranked = sorted(
            self.candidates,
            key=lambda item: (
                -self.containment(item["table_name"], item["join_column"]),
                item["retrieval_rank"],
                item["candidate_id"],
            ),
        )
        steps = [
            {
                "candidate_id": None,
                "action": "baseline",
                "validation_score": current_score,
            }
        ]
        for candidate in ranked:
            trial_ids = kept_ids + [candidate["candidate_id"]]
            metrics = self.score_candidates(trial_ids, self.train_idx, self.val_idx)
            improved = metrics["score"] > current_score
            if improved:
                kept_ids = trial_ids
                current_score = metrics["score"]
            steps.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "action": "keep" if improved else "drop",
                    "validation_score": metrics["score"],
                    "containment": round(self.containment(candidate["table_name"], candidate["join_column"]), 4),
                }
            )
        return self._finalize(
            "stepwise_greedy_join",
            kept_ids,
            {"baseline_validation": baseline, "steps": steps},
        )

    def run_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        arguments = arguments or {}
        if tool_name == "top_k_full_join":
            k = arguments.get("k")
            return self.top_k_full_join(None if k is None else int(k))
        if tool_name == "best_single_join":
            return self.best_single_join()
        if tool_name == "stepwise_greedy_join":
            return self.stepwise_greedy_join()
        raise ValueError(f"Unknown tool: {tool_name}")


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "top_k_full_join",
            "description": (
                "Join the first k split candidate columns in retrieval ranking, "
                "then train once. Optional integer argument k."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "k": {
                        "type": "integer",
                        "description": "Number of top retrieval-ranked candidates to join.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "best_single_join",
            "description": (
                "Evaluate each split candidate column alone on the validation set "
                "and keep the single best candidate."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepwise_greedy_join",
            "description": (
                "Start from the query table and add split candidate columns one by one. "
                "Keep a candidate only if the validation score improves."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

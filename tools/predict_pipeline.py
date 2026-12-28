"""Aggregation, imputation, and prediction for the kept augment columns.

The LLM chooses one table-level combination. This module joins the kept
columns, applies the chosen methods, trains, and scores.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from tools.column_candidates import GOLD_COLUMNS
from tools.composite_keys import query_join_values
from tools.join_key_adjust import find_adjust_file, load_adjusters
from tools.join_selection import load_table, normalize_key, resolve_candidate_path

RANDOM_STATE = 42
DROP_QUERY_COLS = set(GOLD_COLUMNS)
DEFAULT_AGGREGATION = "mean"
HIGH_CARDINALITY = 30
PCA_COMPONENTS = 30

AGGREGATION_METHODS = ("any", "mean", "dfs")
IMPUTATION_METHODS = ("none", "mean", "median", "most_frequent", "knn", "rf")
PREDICTION_MODELS = ("catboost", "ridgecv", "resnet", "realmlp")


def _mode_value(series: pd.Series):
    values = series.dropna()
    if values.empty:
        return np.nan
    modes = values.mode()
    if modes.empty:
        return values.iloc[0]
    return modes.iloc[0]


def _is_numeric_series(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    observed = series.notna().mean() if len(series) else 0.0
    if observed == 0:
        return False
    return float(numeric.notna().mean()) >= 0.8


class PredictPipelineEngine:
    def __init__(
        self,
        query_df: pd.DataFrame,
        query_join_column: str,
        task: str,
        candidates: Sequence[Dict[str, Any]],
        candidate_dir: Path,
        query_table: str,
        adjust_dir: Path,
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
        self.train_idx, self.val_idx, self.test_idx = self._make_splits()
        self._adjust_cache: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
        self._agg_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._joined_cache: Dict[Tuple[str, Tuple[str, ...]], pd.DataFrame] = {}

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

    def _candidate_work(self, candidate: Dict[str, Any]) -> pd.DataFrame:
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
        return work

    def _aggregate_candidate(self, candidate: Dict[str, Any], method: str) -> pd.DataFrame:
        cache_key = (candidate["candidate_id"], method)
        if cache_key in self._agg_cache:
            return self._agg_cache[cache_key]
        work = self._candidate_work(candidate)
        feature_column = candidate["candidate_column"]
        prefix = f"{candidate['table_name']}__{candidate['join_column']}__{feature_column}"
        grouped = work.groupby("_keys", dropna=False)
        if method == "any":
            shuffled = work.sample(frac=1.0, random_state=RANDOM_STATE)
            picked = shuffled.groupby("_keys", dropna=False)[feature_column].first()
            out = pd.DataFrame({"_join_key": picked.index, prefix: picked.values})
        elif method == "mean":
            if _is_numeric_series(work[feature_column]):
                values = pd.to_numeric(work[feature_column], errors="coerce")
                tmp = work[["_keys"]].copy()
                tmp["_num"] = values
                agg = tmp.groupby("_keys")["_num"].mean()
            else:
                agg = grouped[feature_column].agg(_mode_value)
            out = pd.DataFrame({"_join_key": agg.index, prefix: agg.values})
        elif method == "dfs":
            match_count = grouped.size()
            out = pd.DataFrame(
                {
                    "_join_key": match_count.index,
                    f"{prefix}__count": match_count.values,
                }
            )
            if _is_numeric_series(work[feature_column]):
                tmp = work[["_keys"]].copy()
                tmp["_num"] = pd.to_numeric(work[feature_column], errors="coerce")
                stats = tmp.groupby("_keys")["_num"].agg(["mean", "median", "std", "min", "max", "sum"])
                out[f"{prefix}__mean"] = stats["mean"].values
                out[f"{prefix}__median"] = stats["median"].values
                out[f"{prefix}__std"] = stats["std"].fillna(0).values
                out[f"{prefix}__min"] = stats["min"].values
                out[f"{prefix}__max"] = stats["max"].values
                out[f"{prefix}__sum"] = stats["sum"].values
            else:
                out[f"{prefix}__nunique"] = grouped[feature_column].nunique().values
                out[f"{prefix}__mode"] = grouped[feature_column].agg(_mode_value).values
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        self._agg_cache[cache_key] = out
        return out

    def join_candidates(self, candidate_ids: Sequence[str], aggregation: str) -> pd.DataFrame:
        cache_key = (aggregation, tuple(candidate_ids))
        if cache_key in self._joined_cache:
            return self._joined_cache[cache_key]
        merged = self.query_df.copy()
        merged["_row_id"] = range(len(merged))
        for candidate_id in candidate_ids:
            candidate = self.candidate_by_id[candidate_id]
            query_adjust, _ = self._load_adjusters(candidate["table_name"], candidate["join_column"])
            left = merged[["_row_id"]].copy()
            query_values = query_join_values(merged, self.query_table, self.query_join_column)
            if query_adjust is None:
                left["_join_key"] = [normalize_key(value) for value in query_values]
            else:
                left["_join_key"] = [query_adjust(value) for value in query_values]
                left = left.explode("_join_key")
            agg = self._aggregate_candidate(candidate, aggregation)
            joined = left.merge(agg, on="_join_key", how="left")
            feature_cols = [column for column in agg.columns if column != "_join_key"]
            reduced = joined.groupby("_row_id", dropna=False)[feature_cols].first()
            for column in feature_cols:
                merged[column] = merged["_row_id"].map(reduced[column])
        joined_df = merged.drop(columns=["_row_id"])
        self._joined_cache[cache_key] = joined_df
        return joined_df

    def match_stats(self, candidate_ids: Sequence[str]) -> Dict[str, Any]:
        per_column = []
        avg_matches = []
        multi_fracs = []
        max_matches = []
        query_key_lists = None
        for candidate_id in candidate_ids:
            candidate = self.candidate_by_id[candidate_id]
            work = self._candidate_work(candidate)
            counts = work.groupby("_keys").size()
            query_adjust, _ = self._load_adjusters(candidate["table_name"], candidate["join_column"])
            query_values = query_join_values(self.query_df, self.query_table, self.query_join_column)
            if query_adjust is None:
                query_keys = [
                    [normalize_key(value)] if normalize_key(value) else []
                    for value in query_values
                ]
            else:
                query_keys = [query_adjust(value) for value in query_values]
            row_matches = []
            for keys in query_keys:
                matched = [int(counts.get(key, 0)) for key in keys]
                row_matches.append(max(matched) if matched else 0)
            row_matches_arr = np.asarray(row_matches, dtype=float)
            matched_rows = row_matches_arr[row_matches_arr > 0]
            avg = float(matched_rows.mean()) if len(matched_rows) else 0.0
            multi = float((row_matches_arr > 1).mean()) if len(row_matches_arr) else 0.0
            max_match = int(row_matches_arr.max()) if len(row_matches_arr) else 0
            per_column.append(
                {
                    "candidate_id": candidate_id,
                    "avg_matches_per_matched_row": round(avg, 4),
                    "multi_match_row_fraction": round(multi, 4),
                    "max_matches": max_match,
                    "matched_row_fraction": round(float((row_matches_arr > 0).mean()), 4),
                }
            )
            avg_matches.append(avg)
            multi_fracs.append(multi)
            max_matches.append(max_match)
            query_key_lists = query_keys
        return {
            "n_kept_columns": len(candidate_ids),
            "avg_matches_per_matched_row": round(float(np.mean(avg_matches)), 4) if avg_matches else 0.0,
            "multi_match_row_fraction": round(float(np.mean(multi_fracs)), 4) if multi_fracs else 0.0,
            "max_matches": int(max(max_matches) if max_matches else 0),
            "per_column": per_column,
            "n_query_keys": 0 if query_key_lists is None else len({key for keys in query_key_lists for key in keys}),
        }

    def table_profile(self, df: pd.DataFrame, new_columns: Sequence[str]) -> Dict[str, Any]:
        drop_cols = [column for column in DROP_QUERY_COLS if column in df.columns]
        features = df.drop(columns=drop_cols)
        numeric_cols = [column for column in features.columns if pd.api.types.is_numeric_dtype(features[column])]
        categorical_cols = [column for column in features.columns if column not in numeric_cols]
        cat_nunique = [int(features[column].nunique(dropna=True)) for column in categorical_cols]
        new_present = [column for column in new_columns if column in features.columns]
        overall_missing = float(features.isna().mean().mean()) if features.shape[1] else 0.0
        new_missing = (
            float(features[new_present].isna().mean().mean()) if new_present else 0.0
        )
        return {
            "n_rows": int(len(df)),
            "n_features": int(features.shape[1]),
            "n_numeric_columns": len(numeric_cols),
            "n_categorical_columns": len(categorical_cols),
            "categorical_nunique_max": int(max(cat_nunique) if cat_nunique else 0),
            "categorical_nunique_median": float(np.median(cat_nunique)) if cat_nunique else 0.0,
            "overall_missing_rate": round(overall_missing, 4),
            "new_column_missing_rate": round(new_missing, 4),
            "n_new_columns": len(new_present),
        }

    def profile_for_llm(self, candidate_ids: Sequence[str]) -> Dict[str, Any]:
        joined = self.join_candidates(candidate_ids, DEFAULT_AGGREGATION) if candidate_ids else self.query_df
        query_cols = set(self.query_df.columns)
        new_columns = [column for column in joined.columns if column not in query_cols]
        profile = self.table_profile(joined, new_columns)
        profile["match_stats"] = self.match_stats(candidate_ids)
        profile["stats_aggregation"] = DEFAULT_AGGREGATION
        profile["task"] = self.task
        return profile

    def _prepare_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        y = df["target"]
        drop_cols = [column for column in DROP_QUERY_COLS if column in df.columns]
        x = df.drop(columns=drop_cols)
        return x, y

    def _split_columns(self, x: pd.DataFrame) -> Tuple[List[str], List[str]]:
        numeric_cols = [column for column in x.columns if pd.api.types.is_numeric_dtype(x[column])]
        categorical_cols = [column for column in x.columns if column not in numeric_cols]
        return numeric_cols, categorical_cols

    def _impute_frame(
        self,
        x_train: pd.DataFrame,
        x_eval: pd.DataFrame,
        method: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
        applied = method
        train = x_train.copy()
        eval_df = x_eval.copy()
        numeric_cols, categorical_cols = self._split_columns(train)
        if method == "none":
            return train, eval_df, applied
        if method in {"mean", "median", "most_frequent"}:
            if numeric_cols:
                strategy = "most_frequent" if method == "most_frequent" else method
                imputer = SimpleImputer(strategy=strategy)
                train[numeric_cols] = imputer.fit_transform(train[numeric_cols])
                eval_df[numeric_cols] = imputer.transform(eval_df[numeric_cols])
            if categorical_cols:
                imputer = SimpleImputer(strategy="most_frequent")
                train[categorical_cols] = imputer.fit_transform(train[categorical_cols].astype(object))
                eval_df[categorical_cols] = imputer.transform(eval_df[categorical_cols].astype(object))
            return train, eval_df, applied
        encoded_train = train.copy()
        encoded_eval = eval_df.copy()
        encoders: Dict[str, OrdinalEncoder] = {}
        for column in categorical_cols:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            train_col = train[[column]].astype(object).where(train[[column]].notna(), np.nan)
            eval_col = eval_df[[column]].astype(object).where(eval_df[[column]].notna(), np.nan)
            filled_train = train_col.fillna("__missing__")
            encoder.fit(filled_train)
            encoders[column] = encoder
            encoded_train[column] = encoder.transform(train_col.fillna("__missing__"))
            encoded_eval[column] = encoder.transform(eval_col.fillna("__missing__"))
            encoded_train.loc[train[column].isna(), column] = np.nan
            encoded_eval.loc[eval_df[column].isna(), column] = np.nan
        matrix_cols = list(encoded_train.columns)
        if method == "knn":
            imputer = KNNImputer(n_neighbors=5)
        elif method == "rf":
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.impute import IterativeImputer

            estimator = RandomForestRegressor(
                n_estimators=20,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            imputer = IterativeImputer(
                estimator=estimator,
                max_iter=3,
                random_state=RANDOM_STATE,
            )
        else:
            raise ValueError(f"Unknown imputation method: {method}")
        imputed_train = imputer.fit_transform(encoded_train[matrix_cols])
        imputed_eval = imputer.transform(encoded_eval[matrix_cols])
        train_out = pd.DataFrame(imputed_train, columns=matrix_cols, index=train.index)
        eval_out = pd.DataFrame(imputed_eval, columns=matrix_cols, index=eval_df.index)
        for column in categorical_cols:
            encoder = encoders[column]
            for frame in (train_out, eval_out):
                codes = np.rint(frame[column].to_numpy()).astype(int)
                codes = np.clip(codes, 0, len(encoder.categories_[0]) - 1)
                frame[column] = encoder.inverse_transform(codes.reshape(-1, 1)).ravel()
        return train_out, eval_out, applied

    def _needs_complete_features(self, model_name: str) -> bool:
        return model_name != "catboost"

    def _encode_for_model(
        self,
        x_train: pd.DataFrame,
        x_eval: pd.DataFrame,
        model_name: str,
    ) -> Tuple[Any, Any, Optional[List[int]]]:
        numeric_cols, categorical_cols = self._split_columns(x_train)
        if model_name == "catboost":
            train = x_train.copy()
            eval_df = x_eval.copy()
            for column in categorical_cols:
                train[column] = train[column].astype(object).where(train[column].notna(), "missing").astype(str)
                eval_df[column] = eval_df[column].astype(object).where(eval_df[column].notna(), "missing").astype(str)
            cat_idx = [train.columns.get_loc(column) for column in categorical_cols]
            return train, eval_df, cat_idx

        low_card = [
            column
            for column in categorical_cols
            if int(x_train[column].nunique(dropna=True)) <= HIGH_CARDINALITY
        ]
        high_card = [column for column in categorical_cols if column not in low_card]
        transformers = []
        if numeric_cols:
            transformers.append(("num", StandardScaler(), numeric_cols))
        if low_card:
            transformers.append(
                (
                    "low_card",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    low_card,
                )
            )
        if high_card:
            n_components = min(PCA_COMPONENTS, max(1, len(high_card) * HIGH_CARDINALITY), max(1, len(x_train) - 1))
            transformers.append(
                (
                    "high_card",
                    Pipeline(
                        steps=[
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
                        ]
                    ),
                    high_card,
                )
            )
        if not transformers:
            return x_train.to_numpy(), x_eval.to_numpy(), None
        encoder = ColumnTransformer(transformers=transformers, remainder="drop")
        train_enc = encoder.fit_transform(x_train)
        eval_enc = encoder.transform(x_eval)
        return train_enc, eval_enc, None

    def _build_model(self, model_name: str, cat_idx: Optional[List[int]]):
        if model_name == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor

            params = {
                "iterations": 300,
                "l2_leaf_reg": 0.01,
                "random_seed": RANDOM_STATE,
                "verbose": False,
                "allow_writing_files": False,
            }
            if cat_idx:
                params["cat_features"] = cat_idx
            if self.task == "classification":
                return CatBoostClassifier(**params)
            return CatBoostRegressor(**params)
        if model_name == "ridgecv":
            if self.task == "classification":
                from sklearn.linear_model import RidgeClassifierCV

                return RidgeClassifierCV()
            return RidgeCV()
        if model_name == "resnet":
            from pytabkit.models.sklearn.sklearn_interfaces import (
                Resnet_RTDL_D_Classifier,
                Resnet_RTDL_D_Regressor,
            )

            if self.task == "classification":
                return Resnet_RTDL_D_Classifier(n_threads=4, random_state=RANDOM_STATE, verbose=0)
            return Resnet_RTDL_D_Regressor(n_threads=4, random_state=RANDOM_STATE, verbose=0)
        if model_name == "realmlp":
            from pytabkit.models.sklearn.sklearn_interfaces import (
                RealMLP_TD_Classifier,
                RealMLP_TD_Regressor,
            )

            if self.task == "classification":
                return RealMLP_TD_Classifier(n_threads=4, random_state=RANDOM_STATE, verbosity=0)
            return RealMLP_TD_Regressor(n_threads=4, random_state=RANDOM_STATE, verbosity=0)
        raise ValueError(f"Unknown prediction model: {model_name}")

    def _score_predictions(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Any]:
        if self.task == "classification":
            pred = np.asarray(y_pred).reshape(-1)
            if pred.dtype.kind == "f":
                pred = (pred >= 0.5).astype(int)
            score = f1_score(y_true, pred, average="binary")
            metric_name = "f1"
        else:
            score = r2_score(y_true, y_pred)
            metric_name = "r2"
        return {"metric": metric_name, "score": round(float(score), 4)}

    def fit_score(
        self,
        df: pd.DataFrame,
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
        imputation: str,
        model_name: str,
    ) -> Dict[str, Any]:
        x, y = self._prepare_xy(df)
        usable_cols = [column for column in x.columns if x.iloc[train_idx][column].notna().any()]
        x = x[usable_cols]
        x_train, y_train = x.iloc[train_idx], y.iloc[train_idx]
        x_eval, y_eval = x.iloc[eval_idx], y.iloc[eval_idx]
        applied_imputation = imputation
        if self._needs_complete_features(model_name) and imputation == "none":
            applied_imputation = "median"
        x_train, x_eval, applied_imputation = self._impute_frame(x_train, x_eval, applied_imputation)
        train_enc, eval_enc, cat_idx = self._encode_for_model(x_train, x_eval, model_name)
        if model_name != "catboost":
            train_enc = np.array(train_enc, copy=True)
            eval_enc = np.array(eval_enc, copy=True)
            y_train = np.array(y_train, copy=True)
        model = self._build_model(model_name, cat_idx)
        started = time.perf_counter()
        model.fit(train_enc, y_train)
        pred = model.predict(eval_enc)
        elapsed = round(time.perf_counter() - started, 3)
        metrics = self._score_predictions(y_eval, pred)
        metrics.update(
            {
                "n_features": int(x.shape[1]),
                "n_rows": int(len(df)),
                "train_seconds": elapsed,
                "imputation_applied": applied_imputation,
            }
        )
        return metrics

    def run_pipeline(
        self,
        candidate_ids: Sequence[str],
        aggregation: str,
        imputation: str,
        prediction_model: str,
    ) -> Dict[str, Any]:
        if aggregation not in AGGREGATION_METHODS:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        if imputation not in IMPUTATION_METHODS:
            raise ValueError(f"Unknown imputation: {imputation}")
        if prediction_model not in PREDICTION_MODELS:
            raise ValueError(f"Unknown prediction model: {prediction_model}")
        started = time.perf_counter()
        joined = self.join_candidates(candidate_ids, aggregation) if candidate_ids else self.query_df.copy()
        train_val_idx = np.concatenate([self.train_idx, self.val_idx])
        validation = self.fit_score(joined, self.train_idx, self.val_idx, imputation, prediction_model)
        test = self.fit_score(joined, train_val_idx, self.test_idx, imputation, prediction_model)
        query_cols = set(self.query_df.columns)
        new_columns = [column for column in joined.columns if column not in query_cols]
        profile = self.table_profile(joined, new_columns)
        return {
            "aggregation": aggregation,
            "imputation": imputation,
            "prediction_model": prediction_model,
            "kept_candidate_ids": list(candidate_ids),
            "validation": validation,
            "test": test,
            "profile": profile,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "run_predict_pipeline",
            "description": (
                "Run one table-level combination of aggregation, imputation, "
                "and prediction model on the query table plus the kept augment columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "aggregation": {
                        "type": "string",
                        "enum": list(AGGREGATION_METHODS),
                        "description": "How to reduce one-to-many matches: any, mean, or dfs.",
                    },
                    "imputation": {
                        "type": "string",
                        "enum": list(IMPUTATION_METHODS),
                        "description": "How to fill missing values after the join.",
                    },
                    "prediction_model": {
                        "type": "string",
                        "enum": list(PREDICTION_MODELS),
                        "description": "Supervised model trained on the final table.",
                    },
                },
                "required": ["aggregation", "imputation", "prediction_model"],
                "additionalProperties": False,
            },
        },
    }
]

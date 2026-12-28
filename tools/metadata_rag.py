"""Column-level metadata RAG for table and join-column selection.

Each document is one candidate column:
table name, table description, column name, column description.

Retrieval uses BM25 over those four fields. No API key is required.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

DEFAULT_TOP_K = 20
TOKEN_RE = re.compile(r"[a-z0-9]+")
CAMEL_RE = re.compile(r"([a-z])([A-Z])")


def split_identifier(text: str) -> str:
    text = str(text or "")
    text = text.replace("_", " ").replace("-", " ").replace(":", " ")
    return CAMEL_RE.sub(r"\1 \2", text)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(split_identifier(text).lower())


def column_document_text(
    table_name: str,
    table_description: str,
    column_name: str,
    column_description: str,
) -> str:
    return " ".join(
        [
            split_identifier(table_name),
            str(table_description or ""),
            split_identifier(column_name),
            str(column_description or ""),
        ]
    ).strip()


def load_table_metadata(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "table_name" not in payload or "columns" not in payload:
        raise ValueError(f"Invalid metadata file: {path}")
    return payload


def iter_column_documents(metadata_dir: Path) -> List[Dict[str, Any]]:
    documents = []
    for path in sorted(metadata_dir.glob("*.json")):
        if path.name == "index.json":
            continue
        payload = load_table_metadata(path)
        table_name = str(payload["table_name"])
        table_description = str(payload.get("table_description") or "")
        for column in payload.get("columns") or []:
            column_name = str(column.get("column_name") or "")
            column_description = str(column.get("column_description") or "")
            documents.append(
                {
                    "table_name": table_name,
                    "table_description": table_description,
                    "column_name": column_name,
                    "column_description": column_description,
                    "text": column_document_text(
                        table_name,
                        table_description,
                        column_name,
                        column_description,
                    ),
                    "metadata_path": str(path),
                }
            )
    return documents


class BM25Index:
    def __init__(self, documents: Sequence[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize(doc["text"]) for doc in self.documents]
        self.doc_len = [len(tokens) for tokens in self.tokenized]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.df: Counter[str] = Counter()
        for tokens in self.tokenized:
            self.df.update(set(tokens))
        self.n_docs = len(self.documents)

    def score(self, query: str) -> List[float]:
        query_tokens = tokenize(query)
        scores = []
        for tokens, dl in zip(self.tokenized, self.doc_len):
            tf = Counter(tokens)
            score = 0.0
            for term in query_tokens:
                if term not in tf or self.n_docs == 0:
                    continue
                n_q = self.df[term]
                idf = math.log(1.0 + (self.n_docs - n_q + 0.5) / (n_q + 0.5))
                freq = tf[term]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl) if self.avgdl else freq + self.k1
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores


def build_query_text(query_metadata: Dict[str, Any], join_column: str) -> str:
    table_name = str(query_metadata.get("table_name") or "")
    table_description = str(query_metadata.get("table_description") or "")
    column_description = ""
    for column in query_metadata.get("columns") or []:
        if str(column.get("column_name") or "") == join_column:
            column_description = str(column.get("column_description") or "")
            break
    if not column_description:
        raise KeyError(f"Join column not found in query metadata: {join_column}")
    target_description = str(query_metadata.get("target_description") or "")
    if not target_description:
        for column in query_metadata.get("columns") or []:
            if str(column.get("column_name") or "") == "target":
                target_description = str(column.get("column_description") or "")
                break
    return column_document_text(
        table_name,
        " ".join(part for part in (table_description, target_description) if part),
        join_column,
        column_description,
    )


def retrieve_top_columns(
    query_metadata: Dict[str, Any],
    join_column: str,
    candidate_metadata_dir: Path,
    top_k: int = DEFAULT_TOP_K,
    exclude_tables: Optional[Iterable[str]] = None,
    query_text: Optional[str] = None,
) -> List[Dict[str, Any]]:
    excluded: Set[str] = {Path(name).stem for name in (exclude_tables or [])}
    documents = [
        doc
        for doc in iter_column_documents(candidate_metadata_dir)
        if doc["table_name"] not in excluded
    ]
    if not documents:
        return []

    index = BM25Index(documents)
    query_text = query_text or build_query_text(query_metadata, join_column)
    scores = index.score(query_text)
    ranked = sorted(
        zip(scores, documents),
        key=lambda item: item[0],
        reverse=True,
    )
    results = []
    for rank, (score, doc) in enumerate(ranked[:top_k], start=1):
        results.append(
            {
                "rank": rank,
                "score": round(float(score), 4),
                "table_name": doc["table_name"],
                "table_description": doc["table_description"],
                "column_name": doc["column_name"],
                "column_description": doc["column_description"],
            }
        )
    return results

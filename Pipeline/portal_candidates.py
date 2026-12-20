"""Collect candidate tables from the open-data portal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from datalake_client import SocrataDatalakeClient
from tools.query_table_utils import build_opendata_search_params

from Pipeline.context import PipelineContext
from Pipeline.utils import timed_section


def _clean_example_rows(rows: Any, *, max_rows: int = 5, max_cell_chars: int = 120) -> List[Dict[str, Any]]:
    clean_rows: List[Dict[str, Any]] = []
    for row in (rows if isinstance(rows, list) else [])[:max_rows]:
        if not isinstance(row, dict):
            continue
        out_row = {}
        for k, v in row.items():
            if v is None:
                out_row[k] = None
            else:
                s = str(v)
                out_row[k] = s[:max_cell_chars] + "...[truncated]" if len(s) > max_cell_chars else s
        clean_rows.append(out_row)
    return clean_rows


def _entry_from_full_meta(full_meta: Dict[str, Any], domain_for_fetch: Optional[str]) -> Dict[str, Any]:
    res = full_meta.get("resource") or {}
    columns_name = list(res.get("columns_name") or [])
    columns_desc = [
        str((c.get("description") or "")).strip()
        for c in full_meta.get("columns") or []
        if isinstance(c, dict)
    ]
    col_list = full_meta.get("columns") or []
    name_to_dtype = {
        str(c.get("name", "")).strip(): str(c.get("dataTypeName") or "").strip() or "unknown"
        for c in col_list
        if isinstance(c, dict) and c.get("name")
    }
    return {
        "id": full_meta.get("id") or res.get("id"),
        "name": res.get("name") or "",
        "description": full_meta.get("description") or res.get("description") or "",
        "attribution": full_meta.get("attribution") or res.get("attribution"),
        "columns_name": columns_name,
        "columns_description": columns_desc,
        "columns_datatype": [name_to_dtype.get(str(n).strip(), "unknown") for n in columns_name],
        "classification": full_meta.get("classification") or {},
        "domain": (full_meta.get("metadata") or {}).get("domain") or domain_for_fetch,
    }


async def collect_portal_candidates(ctx: PipelineContext) -> Dict[str, Any]:
    """Search the open-data portal and collect candidate metadata plus 5 example rows."""
    config = ctx.config
    data_source = config.config.get("data", {}).get("data_source", "local")
    join_column = ctx.state["join_column"]
    dimension_specifications = ctx.state.get("dimension_specifications") or {}

    empty = {
        "data_source": data_source,
        "candidate_ids_for_run": [],
        "existing_index": [],
        "new_entries": [],
        "domain_for_fetch": None,
        "query_table_description": "",
        "table_examples_by_id": {},
        "task_info": {},
        "id_to_entry": {},
    }
    if data_source != "datalake":
        return empty

    join_col_for_search = ", ".join(join_column) if isinstance(join_column, list) else str(join_column)
    target_column = str(ctx.target_column).strip() if ctx.target_column else None
    search_domains, search_q = build_opendata_search_params(
        dimension_specifications, join_col_for_search, target_column
    )
    print("=" * 80)
    print(f"Search Domains: {search_domains}")
    print(f"Search Query: {search_q}")
    print("=" * 80)

    datalake_config = config.config.get("data", {}).get("datalake", {})
    client = SocrataDatalakeClient(datalake_config)
    max_tables = datalake_config.get("max_tables") or 10
    domain_for_fetch = (search_domains[0] if search_domains else None) or (datalake_config.get("domains") or [None])[0]
    index_path = Path(__file__).resolve().parent.parent / "opendata_table_index.json"

    existing_index = []
    if index_path.exists():
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                existing_index = json.load(f)
            if not isinstance(existing_index, list):
                existing_index = []
        except Exception:
            existing_index = []
    existing_id_set = {str(e.get("id")).strip() for e in existing_index if isinstance(e, dict) and e.get("id")}

    new_entries: List[Dict[str, Any]] = []
    candidate_ids_for_run: List[str] = []
    with timed_section(ctx.pipeline_timings, "03_datalake_metadata_and_index"):
        if domain_for_fetch:
            opendata_metadata = client.read_metadata(
                search_domains=search_domains,
                search_q=search_q if search_q.strip() else None,
                exclude_tables=[ctx.join_table_name] if ctx.join_table_name else [],
                limit=10000,
                offset=0,
            )
            batch = list((opendata_metadata.get("metadata_by_dataset") or {}).keys())
            print(f"[Opendata] One-time fetch: {len(batch)} tables")
            for ds_id in batch:
                if len(candidate_ids_for_run) >= max_tables:
                    break
                ds_id_str = str(ds_id).strip()
                if not ds_id_str:
                    continue
                if ds_id_str in existing_id_set:
                    candidate_ids_for_run.append(ds_id_str)
                    continue
                full_meta = client.get_dataset_metadata(ds_id_str, domain_for_fetch)
                if not full_meta or "error" in full_meta:
                    continue
                entry = _entry_from_full_meta(full_meta, domain_for_fetch)
                new_entries.append(entry)
                existing_id_set.add(str(entry["id"]).strip())
                candidate_ids_for_run.append(ds_id_str)
        merged_index = existing_index + new_entries
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(merged_index, f, indent=2, ensure_ascii=False)

    query_table_description = ""
    if ctx.join_meta_path.exists():
        try:
            with open(ctx.join_meta_path, "r", encoding="utf-8") as f:
                join_meta = json.load(f)
            query_table_description = (join_meta.get("resource") or {}).get("description", "") or ""
        except Exception:
            pass

    table_examples_by_id: Dict[str, List[Dict[str, Any]]] = {}
    id_to_entry = {
        str(e.get("id", "")).strip(): e
        for e in (existing_index + new_entries)
        if isinstance(e, dict) and e.get("id")
    }
    with timed_section(ctx.pipeline_timings, "04_datalake_table_examples_5rows"):
        for ds_id in candidate_ids_for_run:
            ds_id_str = str(ds_id).strip()
            if not ds_id_str:
                continue
            domain = (id_to_entry.get(ds_id_str) or {}).get("domain") or domain_for_fetch
            try:
                rows = client.read_data(ds_id_str, domain, max_rows=5)
            except Exception:
                rows = []
            table_examples_by_id[ds_id_str] = _clean_example_rows(rows)

    task_info = {
        "target_column": ctx.target_column,
        "task_type": ctx.task_type,
        "query_table_name": ctx.query_table_display_name,
        "join_columns": join_col_for_search,
        "query_table_description": query_table_description,
        "dimension_specifications": json.dumps(dimension_specifications, ensure_ascii=False),
        "table_examples_5rows_all_columns": table_examples_by_id,
    }
    return {
        "data_source": data_source,
        "candidate_ids_for_run": candidate_ids_for_run,
        "existing_index": existing_index,
        "new_entries": new_entries,
        "domain_for_fetch": domain_for_fetch,
        "query_table_description": query_table_description,
        "table_examples_by_id": table_examples_by_id,
        "task_info": task_info,
        "id_to_entry": id_to_entry,
    }

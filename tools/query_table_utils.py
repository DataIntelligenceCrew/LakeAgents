"""Minimal helpers for locating the local query table and building portal search params."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

from agent_config_loader import load_config

GEOGRAPHIC_TO_DOMAIN = {
    "nyc": "data.cityofnewyork.us",
    "new york": "data.cityofnewyork.us",
    "new york city": "data.cityofnewyork.us",
    "chicago": "data.cityofchicago.org",
}


def build_opendata_search_params(
    dimension_specifications: Dict[str, list],
    join_column: Optional[List[str]] = None,
    target_column: Optional[str] = None,
) -> tuple:
    """Build (search_domains, search_q) from dimension specifications."""
    domains = []
    where_specs = dimension_specifications.get("Geographic", []) or []
    for s in where_specs:
        key = (s or "").lower().strip()
        if key and key in GEOGRAPHIC_TO_DOMAIN and GEOGRAPHIC_TO_DOMAIN[key] not in domains:
            domains.append(GEOGRAPHIC_TO_DOMAIN[key])
    if not domains:
        config = load_config()
        domains = config.get("data", {}).get("datalake", {}).get("domains", []) or []

    skip_words = {"done", "skip", "all"}
    keywords = []
    for dim_name in ["Domain/Field", "Temporal", "Population Group"]:
        for v in dimension_specifications.get(dim_name) or []:
            s = (v if isinstance(v, str) else str(v)).strip()
            if s and s.lower() not in skip_words:
                keywords.append(s)
    return domains, " ".join(keywords)


def find_dataset_dir(dataset_name: str, base_dir: str = None) -> str:
    """Find the real query-table directory name."""
    if base_dir is None:
        base_dir = load_config()["data"]["base_dir"]

    base_path = Path(base_dir).resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_path}")

    clean_input = re.sub(r"\s+\d+$", "", dataset_name.lower().strip()).strip()
    name_map = {}
    for d in base_path.iterdir():
        if not d.is_dir():
            continue
        clean_dir_name = re.sub(r"\s+\d+$", "", d.name.lower().strip()).strip()
        name_map[clean_dir_name] = d.name

    if clean_input in name_map:
        return name_map[clean_input]

    direct_path = base_path / dataset_name
    if direct_path.exists() and direct_path.is_dir():
        return dataset_name

    raise FileNotFoundError(
        f"Dataset '{dataset_name}' not found in {base_path}. "
        f"Available datasets: {sorted(name_map.values())}"
    )

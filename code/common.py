"""Shared helpers for the data center environmental footprint pipeline."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def p(cfg: dict, key: str) -> Path:
    """Resolve a path from the config relative to the project root."""
    return ROOT / cfg["paths"][key]


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    return logging.getLogger(name)


def load_controls(cfg: dict, crs):
    """Warehouse / distribution-center candidates with stable IDs (same in every step)."""
    import geopandas as gpd

    path = p(cfg, "controls_gpkg")
    if not path.exists():
        return None
    ctl = gpd.read_file(path).to_crs(crs)
    ctl = ctl[ctl.geometry.area >= cfg["study"]["min_building_area_m2"]].reset_index(drop=True)
    ctl["site_id"] = [f"WH{i:05d}" for i in range(len(ctl))]
    ctl["group"] = "warehouse"
    return ctl


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}\n  -> {hint}\n  See DATA_MANIFEST.md")
    return path

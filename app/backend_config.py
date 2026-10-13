#!/usr/bin/env python3
"""Hot-reloaded backend runtime configuration (config.yaml).

Single source of truth for the tunable geometry/guidance parameters that were
previously hardcoded in app/nap_grid_axes.py and the Flutter mobile app.

Usage (run_full_audit.py does this per request, so edits apply live):

    from app.backend_config import load_config, apply_geometry_overrides
    cfg = load_config()                # cached by file mtime
    apply_geometry_overrides(cfg)      # sets nap_grid_axes module globals
    ox = cfg["guidance"]["offset_x_ports"]

The mapping between config keys and nap_grid_axes globals is explicit below;
missing keys (or a missing config.yaml) silently keep the code defaults.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# (config section, config key) -> nap_grid_axes module global
GEOMETRY_KEY_MAP = {
    ("geometry", "port_ht_mm"): "PORT_HT_MM",
    ("geometry", "v_gap_mm"): "V_GAP_MM",
    ("geometry", "port_len_mm"): "PORT_LEN_MM",
    ("geometry", "h_gap_mm"): "H_GAP_MM",
    ("geometry", "port_depth_mm"): "PORT_DEPTH_MM",
    ("geometry", "side_top_margin_mm"): "SIDE_TOP_MARGIN_MM",
    ("geometry", "side_bottom_margin_mm"): "SIDE_BOTTOM_MARGIN_MM",
    ("roi", "width_to_port_height_ratio"): "ROI_WIDTH_TO_PORT_HEIGHT_RATIO",
    ("roi", "height_to_port_height_ratio"): "ROI_HEIGHT_TO_PORT_HEIGHT_RATIO",
    ("roi", "ext_mm"): "ROI_EXT_MM",
}

GUIDANCE_DEFAULTS = {"offset_x_ports": 1.5, "offset_y_ports": -0.8}

_cache: dict = {"mtime": None, "config": None}


def load_config(path: Path | None = None) -> dict:
    """Load config.yaml, cached by mtime so per-request reloads are cheap."""
    p = path or CONFIG_PATH
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return {"guidance": dict(GUIDANCE_DEFAULTS)}
    if _cache["mtime"] != mtime or _cache["config"] is None:
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cfg = raw if isinstance(raw, dict) else {}
        guidance = dict(GUIDANCE_DEFAULTS)
        guidance.update(cfg.get("guidance") or {})
        cfg["guidance"] = guidance
        _cache["mtime"] = mtime
        _cache["config"] = cfg
    return copy.deepcopy(_cache["config"])


def apply_geometry_overrides(cfg: dict) -> dict:
    """Set nap_grid_axes module globals from config; returns {global: value} applied."""
    import app.nap_grid_axes as nga

    applied = {}
    for (section, key), global_name in GEOMETRY_KEY_MAP.items():
        value = (cfg.get(section) or {}).get(key)
        if value is not None:
            setattr(nga, global_name, float(value))
            applied[global_name] = float(value)
    return applied


def save_config(cfg: dict, path: Path | None = None) -> None:
    """Persist the config back to config.yaml (used by the live settings page)."""
    p = path or CONFIG_PATH
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    _cache["mtime"] = None  # force reload on next load_config()


def update_config(updates: dict, path: Path | None = None) -> dict:
    """Deep-merge `updates` into the current config, save, and return it.

    Only known sections/keys are accepted so a bad POST cannot inject garbage.
    """
    allowed = {
        "guidance": {"offset_x_ports", "offset_y_ports"},
        "geometry": {k for (s, k), _ in GEOMETRY_KEY_MAP.items() if s == "geometry"},
        "roi": {k for (s, k), _ in GEOMETRY_KEY_MAP.items() if s == "roi"},
    }
    cfg = load_config(path)
    for section, values in (updates or {}).items():
        if section not in allowed or not isinstance(values, dict):
            continue
        cfg.setdefault(section, {})
        for key, value in values.items():
            if key in allowed[section]:
                cfg[section][key] = float(value)
    save_config(cfg, path)
    return cfg

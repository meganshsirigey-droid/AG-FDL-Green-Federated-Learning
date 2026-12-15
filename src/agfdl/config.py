"""YAML config loading with deep-merge of experiment overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(base_path: str | Path, *override_paths: str | Path | None,
                overrides: dict[str, Any] | None = None) -> dict:
    """Load the base config, then apply override files in order, then a dict of overrides."""
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    for p in override_paths:
        if p:
            with open(p) as f:
                cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    """Set ``cfg['a']['b'] = value`` from the key ``'a.b'`` (used by CLI ``--set a.b=value``)."""
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value

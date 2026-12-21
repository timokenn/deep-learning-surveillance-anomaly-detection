"""YAML config loading with deep-merge overrides and ${dotted.key} interpolation."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
_INTERP = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _get(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def _interpolate(cfg: dict) -> dict:
    def resolve(value: Any, depth: int = 0) -> Any:
        if depth > 10:
            raise ValueError("Config interpolation is too deep (cycle?)")
        if isinstance(value, str):
            full = _INTERP.fullmatch(value)
            if full:
                return resolve(_get(cfg, full.group(1)), depth + 1)
            return _INTERP.sub(lambda m: str(resolve(_get(cfg, m.group(1)), depth + 1)), value)
        if isinstance(value, dict):
            return {k: resolve(v, depth) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v, depth) for v in value]
        return value

    return resolve(cfg)


def _parse_scalar(text: str) -> Any:
    value = yaml.safe_load(text)
    if isinstance(value, str):      # YAML 1.1 reads "1e-4" as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def apply_cli_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply overrides such as ``train.lr=1e-4`` or ``paths.root=/tmp/x``."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_scalar(raw)
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | None = None,
                experiment: str | Path | None = None) -> dict:
    """Load default.yaml, then an optional experiment file, then CLI overrides.

    ``path`` replaces default.yaml if given. An experiment file only lists the
    keys it changes (see configs/experiments/).
    """
    base_path = Path(path) if path else DEFAULT_CONFIG
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    if experiment:
        with open(experiment) as f:
            exp = yaml.safe_load(f) or {}
        exp.pop("description", None)
        cfg = deep_merge(cfg, exp)
    cfg = apply_cli_overrides(cfg, overrides)
    return _interpolate(cfg)


def save_config(cfg: dict, path: str | Path) -> None:
    from utils.io import atomic_write_text

    atomic_write_text(Path(path), yaml.safe_dump(cfg, sort_keys=False))


def add_config_args(parser) -> None:
    parser.add_argument("--config", default=None, help="Base config (default: configs/default.yaml)")
    parser.add_argument("--experiment", default=None, help="Experiment override YAML")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[],
                        help="Overrides like train.lr=1e-4 paths.root=/content/x")


def config_from_args(args) -> dict:
    return load_config(args.config, args.overrides, args.experiment)

"""Load configs/modern.yaml; hash it like classical (stored with every output)."""
from __future__ import annotations

from pathlib import Path

import yaml

from modern import CONFIG_PATH


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def config_hash(cfg: dict) -> str:
    from classical.config import config_hash as _h   # same hashing rule as classical
    return _h(cfg)


def pending_keys(cfg: dict, prefix: str = "") -> list[str]:
    """Config entries still set to the string 'PENDING' (decisions not yet taken by the user)."""
    out = []
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out += pending_keys(v, key + ".")
        elif v == "PENDING":
            out.append(key)
    return out

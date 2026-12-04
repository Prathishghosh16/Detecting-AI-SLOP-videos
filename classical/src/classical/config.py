"""Load configs/classical.yaml and compute its hash (stored with every output)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from classical import CONFIG_PATH


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def config_hash(cfg: dict) -> str:
    """Stable 12-hex-char hash of the parsed config (key order and formatting don't matter)."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]

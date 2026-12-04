"""Classical pipeline: handcrafted pixel/flow/spectrum features + RF / RBF-SVM (SMAI project).

Importing the package pins every cache under classical/data/cache so it can be wiped safely.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../classical
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "configs" / "classical.yaml"

_cache = DATA_DIR / "cache"
os.environ.setdefault("HF_HOME", str(_cache / "hf"))
os.environ.setdefault("MODELSCOPE_CACHE", str(_cache / "modelscope"))

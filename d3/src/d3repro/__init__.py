"""D3 reproduction package (SMAI project).

Importing this package pins the Hugging Face cache to <repo>/data/hf_cache unless
HF_HOME is already set, so model weights never land in ~/.cache by accident.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

os.environ.setdefault("HF_HOME", str(DATA_DIR / "hf_cache"))
os.environ.setdefault("MODELSCOPE_CACHE", str(DATA_DIR / "modelscope_cache"))
os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch_cache"))

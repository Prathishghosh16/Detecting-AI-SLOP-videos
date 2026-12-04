"""Modern pipeline: frozen pretrained image encoder + small temporal heads (SMAI project).

Importing the package pins the Hugging Face cache under modern/data/hf_cache (wipeable). Import `modern`
BEFORE `classical`, otherwise classical's own default cache location wins (both use setdefault).
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../modern
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "configs" / "modern.yaml"

os.environ.setdefault("HF_HOME", str(DATA_DIR / "hf_cache"))

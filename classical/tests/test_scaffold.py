import importlib
import pkgutil
import subprocess
import sys

import classical
import classical.features
from classical.config import config_hash, load_config


def test_config_loads_and_hash_is_stable():
    cfg = load_config()
    assert cfg["datasets"]["fakeparts"]["revision"] == "fd835f1ade0d81d70678be7b8266869b1d1015dc"
    assert cfg["disk"]["min_free_gb_mac"] == 45
    h = config_hash(cfg)
    assert len(h) == 12 and h == config_hash(dict(reversed(list(cfg.items()))))


def test_feature_path_never_imports_deep_learning():
    """CLAUDE.md §2: no torch/tensorflow in the feature path. Runs in a fresh interpreter."""
    mods = [m.name for m in pkgutil.walk_packages(classical.features.__path__, "classical.features.")]
    code = (
        "import sys, importlib\n"
        f"for m in {['classical.features'] + mods!r}: importlib.import_module(m)\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'tensorflow', 'jax', 'transformers')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_caches_point_inside_project():
    import os
    assert os.environ["HF_HOME"].startswith(str(classical.DATA_DIR))

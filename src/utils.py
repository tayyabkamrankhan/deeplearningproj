"""Shared helpers: paths, config loading, seeding, JSON I/O, environment info."""
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import yaml

# Work directory (runs, results, figures) and cache directory (resized images).
# Both can be overridden with environment variables, e.g. in Colab:
#   WORK_DIR=/content/drive/MyDrive/ip102_work  CACHE_DIR=/content/ip102_cache
WORK_DIR = Path(os.environ.get("WORK_DIR", "work"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", str(WORK_DIR / "cache")))
DATA_DIR = WORK_DIR / "data"
RUNS_DIR = WORK_DIR / "runs"
RESULTS_DIR = WORK_DIR / "results"
FIG_DIR = WORK_DIR / "figures"
CKPT_DIR = WORK_DIR / "checkpoints"

REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_dirs():
    for d in (WORK_DIR, CACHE_DIR, DATA_DIR, RUNS_DIR, RESULTS_DIR, FIG_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _deep_update(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path):
    """Load a YAML config. A `base:` key names a parent config that is loaded first."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        parent = load_config(path.parent / base)
        cfg = _deep_update(parent, cfg)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def env_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import torchvision
        info["torch"] = torch.__version__
        info["torchvision"] = torchvision.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        else:
            info["gpu"] = "none"
    except ImportError:
        pass
    try:
        import cv2
        info["opencv"] = cv2.__version__
    except ImportError:
        pass
    return info

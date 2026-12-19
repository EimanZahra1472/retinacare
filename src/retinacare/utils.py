"""Small helpers: seeding, run metadata, safe file writes."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_info(repo_dir: str | Path = ".") -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=repo_dir, stderr=subprocess.DEVNULL,
                                           text=True).strip()
        except Exception:
            return None
    # A folder unpacked from scripts/make_code_zip.py (Colab) has no .git of its own but carries
    # CODE_VERSION.json with the commit it was packed from. Prefer it: `git` would otherwise
    # report the commit of whatever repository happens to contain the folder.
    version_file = Path(repo_dir) / "CODE_VERSION.json"
    if version_file.exists():
        v = json.loads(version_file.read_text(encoding="utf-8"))
        return {"commit": v.get("commit"), "dirty": v.get("dirty"), "source": "CODE_VERSION.json"}
    if not (Path(repo_dir) / ".git").exists():
        return {"commit": None, "dirty": None, "source": "unknown"}
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")), "source": "git"}


def env_info() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
    }


def atomic_torch_save(obj, path: str | Path) -> None:
    """Write to a temp file then rename, so a Colab disconnect mid-save
    cannot leave a half-written checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def nan_to_none(d):
    """Replace float NaN by None recursively (valid JSON: NaN is not)."""
    if isinstance(d, dict):
        return {k: nan_to_none(v) for k, v in d.items()}
    if isinstance(d, list):
        return [nan_to_none(v) for v in d]
    if isinstance(d, float) and d != d:
        return None
    return d

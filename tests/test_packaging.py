"""The Colab code zip contains only git-tracked files, so every code file must be tracked
and must pass the zip's deny-list. (A `data/` ignore pattern once hid src/retinacare/data/.)"""
import importlib.util
import subprocess

import pytest


def _zip_module(repo_root):
    spec = importlib.util.spec_from_file_location("make_code_zip", repo_root / "scripts" / "make_code_zip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_code_file_is_tracked_and_packed(repo_root):
    try:
        tracked = set(subprocess.check_output(["git", "ls-files"], cwd=repo_root, text=True).split("\n"))
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (e.g. unpacked code zip)")
    if not (repo_root / ".git").exists():
        pytest.skip("not a git checkout (e.g. unpacked code zip)")
    denied = _zip_module(repo_root).denied
    code = [p for d in ("src", "scripts", "configs", "backend") if (repo_root / d).exists()
            for p in (repo_root / d).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")
            and "__pycache__" not in p.parts]
    rels = [p.relative_to(repo_root).as_posix() for p in code]
    untracked = [r for r in rels if r not in tracked]
    assert not untracked, f"code files not tracked by git (check .gitignore): {untracked}"
    assert not [r for r in rels if denied(r)], "code files rejected by make_code_zip deny-list"


def test_deny_list_blocks_data_and_weights(repo_root):
    denied = _zip_module(repo_root).denied
    for bad in ("data/fundus/info.yaml", "runs/E0/checkpoints/best.pt", "x/val_predictions.npz",
                "dist/old.zip", ".env", "frontend/node_modules/a.js", "secrets.txt"):
        assert denied(bad), bad
    assert not denied("src/retinacare/data/dataset.py")

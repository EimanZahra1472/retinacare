"""Pack the code for Colab into one zip (no GitHub needed).

  python scripts/make_code_zip.py            -> dist/retinacare_code_<commit>.zip

What goes in: only files tracked by git (`git ls-files`), so the dataset, runs,
checkpoints, .npz files, zips and secrets can never end up in it (they are
gitignored). A second, explicit deny-list double-checks this. The zip also gets
CODE_VERSION.json (commit hash, dirty flag, time), which every Colab run copies
into its run_info.json, so each result can be traced to the exact code.

By default the working tree must be clean (everything committed), so the commit
hash really describes the code. --allow-dirty packs uncommitted changes too and
records dirty=true; use it only for quick pipeline checks, not for reported runs.

Upload the zip to Google Drive: MyDrive/retinacare/code/ . The notebook unpacks
the newest one.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENY_SUFFIXES = (".pt", ".pth", ".ckpt", ".npz", ".zip", ".hdf5", ".tiff", ".tif", ".db", ".token", ".pdf")
DENY_TOP_DIRS = ("data/", "runs/", "dist/", ".venv/")          # top-level folders only:
# src/retinacare/data/ is code and must be included
DENY_ANYWHERE = ("node_modules/",)
DENY_NAMES = (".env", "secrets")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def denied(rel: str) -> bool:
    low = rel.lower()
    name = low.rsplit("/", 1)[-1]
    return (low.endswith(DENY_SUFFIXES) or low.startswith(DENY_TOP_DIRS)
            or any(p in low for p in DENY_ANYWHERE) or name.startswith(DENY_NAMES))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "dist"))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.allow_dirty:
        sys.exit("Uncommitted changes. Commit first (so the zip matches a commit), "
                 "or pass --allow-dirty for a pipeline check only.")
    commit = git("rev-parse", "HEAD")
    files = [f for f in git("ls-files").splitlines() if f]
    skipped = [f for f in files if denied(f)]
    files = [f for f in files if not denied(f) and (ROOT / f).is_file()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = commit[:7] + ("_dirty" if dirty else "")
    out = out_dir / f"retinacare_code_{suffix}.zip"
    version = {"commit": commit, "dirty": dirty, "packed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "n_files": len(files)}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(ROOT / f, f)
        zf.writestr("CODE_VERSION.json", json.dumps(version, indent=2))
    print(f"wrote {out} ({len(files)} files, {out.stat().st_size / 1e6:.2f} MB), commit {commit[:7]}"
          + (" DIRTY" if dirty else ""))
    if skipped:
        print("left out (deny-list):", ", ".join(skipped))
    print("Upload it to Google Drive: MyDrive/retinacare/code/")


if __name__ == "__main__":
    main()

"""Generate notebooks/colab_train.ipynb (a thin runner: all logic lives in src/ and scripts/).

  python scripts/make_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def train_cell(exp: str, cfg: str) -> dict:
    return code(f"""
# {exp}. Re-running this cell resumes from the last epoch saved on Drive, or skips if finished.
!cd /content/retinacare && python scripts/train.py --config configs/{cfg} \\
    --data-root /content/data/fundus --runs-root "{{RUNS}}" 2>&1 | tee -a "{{RUNS}}/_logs/{exp}.log"
""")


cells = [
    md("""
# RetinaCare: Colab training runner (zip workflow, no GitHub)

Everything here calls scripts from the code zip; there is no model logic in this notebook.

**Before a session (on the laptop)**
1. Commit your changes, then run `python scripts/make_code_zip.py`.
   It writes `dist/retinacare_code_<commit>.zip` (tracked code only, no data, no runs).
2. Upload that zip to Google Drive, folder **`MyDrive/retinacare/code/`**.
   The notebook always uses the newest zip in that folder.

**In Colab**
1. Runtime → Change runtime type → **T4 GPU**.
2. Run cells 1–6 in order, then the experiment cells you need.
3. If Colab disconnects: reconnect, run cells 1–5, then re-run the experiment cell. It resumes from
   the last finished epoch (checkpoints are on Drive, in `MyDrive/retinacare/runs/`).
4. At the end, run the last cell: it downloads `retinacare_runs_<time>.zip`.
   On the laptop: `python scripts/import_runs.py <that zip>`.
"""),
    code("""
# 1. GPU check
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
"""),
    code("""
# 2. Mount Drive. Code zips, the dataset zip and the runs (checkpoints, histories) live here.
from google.colab import drive
drive.mount("/content/drive")
import os
DRIVE = "/content/drive/MyDrive/retinacare"
RUNS = f"{DRIVE}/runs"
CODE = f"{DRIVE}/code"
for d in (RUNS, f"{RUNS}/_logs", CODE):
    os.makedirs(d, exist_ok=True)
print("runs folder:", RUNS)
"""),
    code("""
# 3. Unpack the newest code zip from Drive into /content/retinacare (replaces any older copy).
import glob, json, os, shutil, zipfile
zips = sorted(glob.glob(f"{CODE}/retinacare_code_*.zip"), key=os.path.getmtime)
if not zips:
    raise FileNotFoundError(f"No retinacare_code_*.zip in {CODE}. On the laptop run "
                            "scripts/make_code_zip.py and upload the zip to MyDrive/retinacare/code/.")
shutil.rmtree("/content/retinacare", ignore_errors=True)
with zipfile.ZipFile(zips[-1]) as zf:
    zf.extractall("/content/retinacare")
v = json.load(open("/content/retinacare/CODE_VERSION.json"))
print("code zip:", os.path.basename(zips[-1]), "| commit", v["commit"][:7], "| dirty", v["dirty"],
      "| packed", v["packed_at"])
if v["dirty"]:
    print("WARNING: packed from uncommitted code. Fine for checks, not for reported runs.")
"""),
    code("""
# 4. Install our package and the few missing requirements. Colab's own torch/torchvision stay.
!cd /content/retinacare && pip install -q -r requirements-colab.txt && pip install -q -e . --no-deps
import torch, torchvision, sklearn, numpy
print(torch.__version__, torchvision.__version__, sklearn.__version__, numpy.__version__)
"""),
    code("""
# 5. Dataset: download fundus.zip to Drive ONCE (md5-checked), then copy+unzip to /content each session.
!cd /content/retinacare && python scripts/prepare_data.py --zip-cache "{DRIVE}/data" --work-dir /content/data
"""),
    code("""
# 6. Tests (uses the real data in /content/data/fundus)
!cd /content/retinacare && RETINACARE_DATA=/content/data/fundus python -m pytest -q
"""),
    code("""
# 7. Overfit one small batch: a pipeline check, not a result. Both lines should end in PASS.
!cd /content/retinacare && python scripts/overfit_batch.py --data-root /content/data/fundus --model baseline_cnn --steps 150 --lr 0.003
!cd /content/retinacare && python scripts/overfit_batch.py --data-root /content/data/fundus --model densenet121 --pretrained --steps 60 --lr 0.0003
"""),
    md("## Experiments (one per cell). Session 1: E0, E1, E2. Session 2 (after the augmentation decision is committed and a new code zip is uploaded): E3, E4."),
    train_cell("E0_baseline_cnn", "e0_baseline.yaml"),
    train_cell("E1_densenet_bce", "e1_densenet.yaml"),
    train_cell("E2_densenet_aug_bce", "e2_densenet_aug.yaml"),
    train_cell("E3_densenet_weighted_bce", "e3_densenet_wbce.yaml"),
    train_cell("E4_densenet_focal", "e4_densenet_focal.yaml"),
    code("""
# Validation summary of finished runs (read from saved files)
import json, glob, os
for st in sorted(glob.glob(f"{RUNS}/*/status.json")):
    s = json.load(open(st))
    print(f"{os.path.basename(os.path.dirname(st)):28s} finished={s['finished']} best_epoch={s['best_epoch']:2d} "
          f"val_macro_PR-AUC={s['best_val_macro_pr_auc']:.4f} epochs_run={s['epochs_run']}")
"""),
    code("""
# Package results for download: configs, histories, metrics, val predictions, logs, best checkpoints.
# last.pt (resume state with optimizer) is left out to keep the zip small; it stays on Drive.
# On the laptop: python scripts/import_runs.py <downloaded zip>
import zipfile, glob, os, time
stamp = time.strftime("%Y%m%d_%H%M")
out = f"/content/retinacare_runs_{stamp}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f"{RUNS}/**/*", recursive=True):
        if os.path.isfile(f) and not f.endswith(("last.pt", ".tmp")):
            zf.write(f, os.path.relpath(f, DRIVE))     # paths start with runs/
print(out, round(os.path.getsize(out) / 1e6, 1), "MB")
from google.colab import files
files.download(out)
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)

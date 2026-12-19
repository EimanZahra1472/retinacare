# RetinaCare: multi-label retinal disease recognition

CS320 Artificial Neural Networks & Deep Learning (NUST SEECS, Fall 2026) project by Eiman Zahra
and Fatima Ahmad. **Academic and educational use only. Not a diagnosis.**

Dataset: MedIMeta `fundus` (derived from RFMiD), 3,200 images (1,920 / 640 / 640), 45 labels.
Task: one image can carry several of the 45 labels, so the model gives each label its own score
(sigmoid per label) and its own threshold.

## Results (test split, 640 images, evaluated once)
Final model **E3**: DenseNet121 (ImageNet weights) + mild augmentation + weighted BCE, chosen on
validation before the test run. All numbers from `results/test/test_comparison.csv` and
`results/test/test_metrics.json`; 95% bootstrap intervals in brackets.

| Run | What changes | Macro PR-AUC, 36 labels | Macro PR-AUC, 19 labels with 5+ cases | Sample F1 | Exact match |
|---|---|---|---|---|---|
| E0 | course baseline CNN | 0.077 | 0.130 [0.114, 0.158] | 0.215 | 0.073 |
| E1 | DenseNet121, pretrained | 0.350 | 0.558 [0.473, 0.618] | 0.618 | 0.438 |
| E2 | E1 + augmentation | 0.395 | 0.618 [0.522, 0.668] | 0.657 | 0.494 |
| **E3** | E2 + weighted BCE (final) | 0.370 | 0.606 [0.508, 0.657] | 0.675 | 0.505 |
| E4 | E2 + focal loss | 0.391 | 0.618 [0.519, 0.667] | 0.639 | 0.430 |

- E3 vs the baseline: paired 95% interval of the difference in macro PR-AUC (5+) +0.383 to +0.515.
- Weighted BCE vs plain BCE (E3 − E2): −0.044 to +0.020, includes 0. E3 won on validation by the
  pre-set rule but is not the best on test; the difference is within noise. Nothing was changed
  after the test run.
- Full tables, multi-label (P10) evidence, error analysis and limitations: `docs/report_material.md`.
  Decisions with dates: `docs/decisions.md`. AI use: `docs/AI_USAGE.md`.

## Setup (laptop, CPU)
```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
```

## Data (not in the repo)
Download `fundus.zip` (609 MB, md5 `e3ef6be180ec9583889d7ad8823e6eee`) from
https://zenodo.org/records/7884735 and extract it so that `data/fundus/info.yaml` exists, or run
`python scripts/prepare_data.py --zip-cache data/raw --work-dir data`.
On a slow connection, `python scripts/fetch_partial_dataset.py` gets only the label files and a few
images, which is enough for the tests.

## Model checkpoints (not in the repo)
The trained weights (`runs/<run id>/checkpoints/best.pt`; 29 MB for the final model E3) are not
in git. The small run records next to them (`config.yaml`, `history.json`, `run_info.json`,
`val_metrics.json`) are. To get the weights:
- from the submission folder, which has the E3 (final) and E0 (baseline) checkpoints: copy its
  `runs/` folder over this one; or
- retrain on Colab (step 1 of the workflow below) and import the results zip with
  `python scripts/import_runs.py <zip>`. A retrained model gives different weights and scores.
The app serves a checkpoint only if its SHA-256 matches `checkpoint_sha256` in
`results/thresholds/<run id>.json`, so the saved thresholds are never paired with other weights.

## Workflow
1. Train on Colab (T4): commit, run `python scripts/make_code_zip.py`, upload `dist/retinacare_code_<commit>.zip`
   to Google Drive `MyDrive/retinacare/code/`, open `notebooks/colab_train.ipynb` in Colab, run the cells.
   Download the results zip from the last cell; locally: `python scripts/import_runs.py <zip>`.
2. Validation analysis (laptop): `python scripts/evaluate_val.py --data-root data/fundus`
   (thresholds tuned on val, label-wise and image-level multi-label metrics, figures in `results/val/`).
3. Record decisions in `docs/decisions.md`; fill and commit `configs/frozen.yaml` and `results/thresholds/`.
4. Test, once: `python scripts/evaluate_test.py --data-root data/fundus` → `results/test/`.
   Done on 2026-12-19; the script refuses to run a second time.
5. Error analysis and Grad-CAM: `scripts/error_analysis.py`, `scripts/gradcam_figures.py`,
   `scripts/gradcam_sanity.py` (weight-randomisation check).

Tests: `.venv\Scripts\python -m pytest -q`. Known issue: see the end of this file.

## Run the app (laptop)
One-time setup:
```
.venv\Scripts\python -m pip install -r backend\requirements.txt
cd frontend && npm install && cd ..
```
Start (two terminals, from the repo root):
```
.venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
cd frontend && npm run dev
```
Open http://localhost:5173 . The backend serves the frozen final model (E3) from
`configs/frozen.yaml`; it needs `runs/E3_densenet_weighted_bce/checkpoints/best.pt` (not in git;
in the submission folder) and `results/thresholds/E3_densenet_weighted_bce.json`. Without the
checkpoint, model pages say "Not available yet". Another run can be served for comparison with
`$env:RETINACARE_RUN="E2_densenet_aug_bce"` (shown as "interim model").
Reports open as a printable page; use the browser's Print → Save as PDF.
History and uploaded images stay on this computer in `backend/storage/` (not in git).

## Status
Complete: training (E0–E4), validation evaluation, frozen choices, the one test evaluation, error
analysis, Grad-CAM and its sanity check, the web app with six modules. Not done (scope agreed
2026-12-19): extra seeds and experiment E5.

## Known issue
Intermittent test failure, not identified. The full test suite failed with one test twice in about
30 local runs on 2026-12-19, both times while the app server was running; the failing test's name
was not captured. A 15-minute investigation (`docs/test_logs/`: 6 runs while the server handled
analysis requests, and 4 runs with two suites in parallel) passed every time (58 of 58). Two other
failures that day were found and fixed: a backend test that read the real `configs/frozen.yaml`
(now isolated with `RETINACARE_FROZEN`), and a test that imported another test module, which broke
on Colab (helper moved to `tests/conftest.py`). If it happens again, run
`.venv\Scripts\python -m pytest -v -rf` and keep the output.

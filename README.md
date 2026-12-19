# RetinaCare: multi-label retinal disease recognition

CS320 Artificial Neural Networks & Deep Learning (NUST SEECS, Fall 2026) project by Eiman Zahra
and Fatima Ahmad. **Academic and educational use only. Not a diagnosis.**

Dataset: MedIMeta `fundus` (derived from RFMiD), 3,200 images (1,920 / 640 / 640), 45 labels.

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

## Workflow
1. Train on Colab (T4): commit, run `python scripts/make_code_zip.py`, upload `dist/retinacare_code_<commit>.zip`
   to Google Drive `MyDrive/retinacare/code/`, open `notebooks/colab_train.ipynb` in Colab, run the cells.
   Download the results zip from the last cell; locally: `python scripts/import_runs.py <zip>`.
2. Validation analysis (laptop): `python scripts/evaluate_val.py --data-root data/fundus`
   (thresholds tuned on val, label-wise and image-level multi-label metrics, figures in `results/val/`).
3. Record decisions in `docs/decisions.md`; fill and commit `configs/frozen.yaml` and `results/thresholds/`.
4. Test, once: `python scripts/evaluate_test.py --data-root data/fundus` → `results/test/`.
5. Error analysis and Grad-CAM: `scripts/error_analysis.py`, `scripts/gradcam_figures.py`.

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
Open http://localhost:5173 . Until a trained model is chosen, model pages say "Not available yet".
To serve a model: run `scripts/evaluate_val.py` (writes its thresholds), then either set
`configs/frozen.yaml` (final model) or, for a demo before that, start the backend with
`set RETINACARE_RUN=E1_densenet_bce` (PowerShell: `$env:RETINACARE_RUN="E1_densenet_bce"`).
History and uploaded images stay on this computer in `backend/storage/` (not in git).

## Status
Training, evaluation and the web app are in progress. The results table will be filled from saved
run files. Not run yet.

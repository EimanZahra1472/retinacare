# RetinaCare: notes for Claude Code sessions

CS320 (NUST SEECS, Fall 2026) project by Eiman Zahra and Fatima Ahmad: multi-label
retinal disease recognition on MedIMeta `fundus` (RFMiD), plus the RetinaCare web app.
The proposal PDF in this folder is the agreement with the instructor; the CS320 course project
document (also in this folder) sets the baseline, report structure and contribution statement.
Deadline: **21 Dec 2026**.

## Rules that must never be broken
1. **No invented results.** Every number/plot/table comes from a real run, read from saved files.
   Not run yet → write "not run yet". No placeholder numbers in app or report.
2. **No test leakage.** Official splits unchanged. Train on train; choose epochs, hyperparameters,
   loss, augmentation, architecture and thresholds on val only. Only `scripts/evaluate_test.py`
   may load the test split (guarded by `allow_test`; `tests/test_no_leakage.py`). Thresholds and
   frozen choices are committed BEFORE evaluate_test.py runs.
3. **One change at a time** between compared experiments.
4. **Report bad results too.** No extra tuning to make the proposed model win.
5. **Do not guess facts.** Label order/names/split sizes from dataset files; full names from the
   RFMiD paper (cited in `src/retinacare/data/labels.py`), otherwise "unverified".
6. **Not a medical device.** "Academic and educational use only. Not a diagnosis." on analysis
   page, explanation page, every report. No treatment advice. Outputs are "model scores".
7. **Do not fake authorship.** Claude's help is logged in `docs/AI_USAGE.md`; commits carry the
   Claude co-author line.
- Smoke tests (CPU, tiny subsets, `smoke: true`, run ids `smoke_*`) are never results.
- Do not touch the git repo in `C:\Users\user`. This repo's top level is `RetinaCare/`.
- Before every push: no dataset, checkpoints, `.npz`, zips or tokens staged (`git diff --cached --stat`).
- PDFs (course documents, final report), `.docx`, checkpoints and the dataset stay out of git (`.gitignore`).
  The final report PDF is copied into the submission folder separately. Never force push.

## Scope for the deadline (agreed 2026-12-19)
Must: E0–E4 (one seed each), correct evaluation, Grad-CAM, all six app modules (Dashboard,
Learning Center with 6 sourced articles, History kept simple), report material, README, AI_USAGE.
Skipped: E5 and extra seeds (list as "not done" in the report). Viva guide written last.
App priority: Retinal Image Analysis + Explainable AI first, the other four kept simple.

## Commands (Windows, from repo root)
```
.venv\Scripts\python -m pytest -q                       # all tests (uses data/fundus if present)
.venv\Scripts\python scripts\eda.py --data-root data\fundus --out results\eda --check-images
.venv\Scripts\python scripts\train.py --config configs\smoke.yaml --data-root data\fundus --runs-root runs\smoke --max-train-samples 32 --max-val-samples 32 --num-workers 0
.venv\Scripts\python scripts\make_colab_notebook.py     # regenerate notebooks/colab_train.ipynb
.venv\Scripts\python scripts\make_code_zip.py           # dist/retinacare_code_<commit>.zip -> Drive MyDrive/retinacare/code/
.venv\Scripts\python scripts\import_runs.py <results zip>
.venv\Scripts\python scripts\evaluate_val.py --data-root data\fundus   # thresholds + val metrics + P10 analysis
.venv\Scripts\python scripts\error_analysis.py --run <id> --split val
.venv\Scripts\python scripts\gradcam_figures.py --run <id> --data-root data\fundus --compare E0_baseline_cnn
.venv\Scripts\python scripts\evaluate_test.py --data-root data\fundus  # ONCE, after configs/frozen.yaml is committed
```
Data: `data/raw/fundus.zip` (md5 e3ef6be180ec9583889d7ad8823e6eee, Zenodo record 7884735)
extracted to `data/fundus/` (images.hdf5 skipped). Training runs on Colab (free T4) via
`notebooks/colab_train.ipynb`. Code is on the private GitHub repo
https://github.com/EimanZahra1472/retinacare (remote `origin`, branch `main`, tag `ui-v1`). Colab
training still uses the code zip, not GitHub (`make_code_zip.py`, committed files only, carries the
commit hash); results come back as a zip (`import_runs.py`).
`.gitignore` uses `/data/` (root only): an unanchored `data/` once hid `src/retinacare/data/`.

## Layout
`src/retinacare/{data,models,losses,training,evaluation,explain}`, `scripts/`, `configs/`,
`tests/`, `results/` (EDA, val, thresholds, test, error analysis, Grad-CAM), `runs/` (gitignored
checkpoints), `backend/` (FastAPI), `frontend/` (React+Vite+TS+Tailwind), `docs/`.

## Status
- [x] Phase 1: repo, venv (torch 2.6.0+cpu), dataset downloaded + verified, EDA (results/eda)
- [x] Phase 2 code: dataset, preprocessing, models, losses, metrics, thresholds, bootstrap,
      trainer (AMP, resume), Grad-CAM, Colab notebook
- [x] Course document checked (baseline matches); zip-based Colab workflow (tested locally)
- [x] Evaluation code: P10 image-level analysis, evaluate_val, guarded evaluate_test, error
      analysis, Grad-CAM figures (43 tests). Report notes + contribution template drafted.
- [x] Colab session 1 (E0, E1, E2) imported, commit 712b7d7; evaluate_val done (results/val, results/thresholds)
- [x] Augmentation decision (val only): E2's augmentation for E3/E4 (docs/decisions.md); code zip ee288d7
- [x] E3, E4 imported (commit ee288d7); evaluate_val on E0–E4
- [x] Frozen (commit 1b704e9): final E3_densenet_weighted_bce, baseline E0, references E1/E2/E4; thresholds committed
- [x] evaluate_test.py run ONCE (commit 8dcffb0, results b5695c5). Never re-run. E3 stays final.
- [x] Error analysis (val, test) + Grad-CAM figures + weight-randomisation check for E3
- [x] App shows test scores; report_material.md filled with real numbers
- [x] Backend (FastAPI) + frontend (React), all six modules; 6 sourced Learning Center articles.
      Served model: RETINACARE_RUN or configs/frozen.yaml final_run_id, needs best.pt + matching
      results/thresholds/<id>.json; smoke only with RETINACARE_ALLOW_SMOKE=1 (red banner).
- [x] App serves the frozen final model E3 by default (no env var); RETINACARE_RUN=<id> serves another run as "interim"
- [x] demo_script (docs/demo_script.md), demo checked 2026-12-19
- [x] Docs: README with results, demo_script, viva_guide. Submission folder: see README
- [x] UI redesign (ui-v1 tag = old UI): all six pages, demo samples (configs/demo_samples.json, val only),
      screenshots in docs/screenshots/. Submission folder NOT rebuilt since.

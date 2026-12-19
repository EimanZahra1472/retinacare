# Demo script (about 6 minutes)

For Eiman and Fatima. Checked end to end on 2026-12-19 after the redesign, with the frozen final model
(E3), in a scripted headless Edge: real upload through the file input, "Try a sample", Grad-CAM,
history, the delete dialog and the printed PDF report. Drag-and-drop and touch were not tested:
try them once before the demo.

**Academic and educational use only. Not a diagnosis.** Say this at the start and when showing the report.

## Before the demo (10 minutes earlier)
1. From the repo (or submission) root, start the backend, then the frontend, in two terminals:
   ```
   .venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
   cd frontend; npm run dev
   ```
2. Open http://localhost:5173 . The bottom of the sidebar should say **Final model: DenseNet121 +
   weighted loss (E3)**. If it says "Model not available yet", `runs/E3_densenet_weighted_bce/checkpoints/best.pt`
   is missing.
3. Reports & History: delete old analyses so the demo starts empty (each delete asks to confirm).
4. The two demo images are in the **Try a sample** row on Image Analysis (validation images only,
   never test images), so no file has to be found during the demo:
   - "Three labels, all found" = `002088.tiff`: true labels DR, TSLN, LS. E3 finds all three.
   - "A wrong prediction" = `001920.tiff`: true labels DR, TSLN. E3 predicts MH and MYA instead.
   The six samples were picked by a fixed rule from E3's saved validation predictions
   (`scripts/pick_demo_samples.py`). Say so if asked; do not present 002088 as typical.
   Keep `data\fundus\images\002088.tiff` ready too, to show a real upload.

## 1. Dashboard (45 s)
- The hero shows the real Grad-CAM for DR on validation image 002088, fading in and out.
- One image can show several conditions at once, so this is multi-label: 45 labels, each with its
  own score and threshold.
- The three test results against the course baseline: macro PR-AUC 0.606 vs 0.130, sample F1
  0.675 vs 0.215, exact match 0.505 vs 0.073, each with its interval. Then the imbalance chart:
  DR has 376 training images; 17 labels have fewer than 5.

## 2. Image Analysis (90 s)
- Upload `002088.tiff` (or click "Three labels, all found"). A progress bar shows while it is scored.
- The labels at or above their threshold come first: DR 0.97, LS 0.96, TSLN 0.31, each with its
  full name, code, a bar and a tick at the threshold. A score is the model's output for one label,
  not a probability of disease. Each label has its own threshold, tuned on validation images
  (TSLN's is 0.11, DR's 0.66).
- For a sample the page also shows the dataset labels, so the audience can compare.
- Open "Other 42 labels" and search, e.g. "macular". Labels marked "low reliability" had fewer than
  5 validation images, so their score is less certain. The zoom buttons (or a double-click) enlarge the image.

## 3. Explainable AI (90 s)
- Press "Explain with Grad-CAM". Drag the divider: original on the left, Grad-CAM on the right.
  Change the opacity; switch DR, LS and TSLN with the label buttons.
- Red = regions that raised that label's score most. It shows where the score came from, not where
  a lesion is.
- The map is hidden outside the retina for display. Turn on **Show full map** to show nothing is
  hidden: this is how you would notice the model looking at the black border. The PDF report always
  shows the full map.
- Mention the check: when the trained weights are replaced with random ones, the maps stop
  resembling the trained maps (rank correlation about 0.07 once the last dense block is random), so the
  maps depend on what the model learned.

## 4. An error, honestly (45 s)
- Image Analysis → "A wrong prediction" (001920). E3 predicts MH and MYA; the dataset says DR and
  TSLN. Open Grad-CAM for MYA.
- Say: the model is wrong here; on test it finds all labels in only 40 of 139 multi-label images.

## 5. Reports & History (45 s)
- Both analyses are listed with a thumbnail, file name, time and the full label names. Show the
  search and the "With a label / No label" filter.
- Press "Report": a two-page A4 report with the notice at the top and bottom, the image, the full
  Grad-CAM map for the top label, the labels above threshold, and all 45 scores (marked † when less
  certain). Print → Save as PDF.

## 6. Model Performance (60 s)
- The main finding comes first: the pretrained DenseNet121 made the difference (macro PR-AUC
  +0.348 to +0.474 over the baseline); the two loss changes for imbalance did not
  (weighted BCE −0.044 to +0.020, focal −0.033 to +0.028).
- Say plainly: E3 was chosen on validation by a rule fixed in advance; on test it is not better than
  E2, and we did not switch.
- Optional: the per-label F1 chart (baseline vs final) and the 0 / 1 / 2+ labels panel. Tables and
  validation numbers are in the tabs below.
- Learning Center (optional, 15 s): six short articles, each from one public health page, with a
  training image that has that dataset label.

## If something fails
- A red "backend is not reachable" message: the backend terminal is closed or still loading (about 10 s).
- A Grad-CAM image does not appear: reload the page; the first map takes a few seconds on CPU.
- Fallback: the page screenshots in `docs/screenshots/`.

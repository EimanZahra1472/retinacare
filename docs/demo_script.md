# Demo script (about 6 minutes)

For Eiman and Fatima. Checked end to end on 2026-12-19 with the frozen final model (E3): analysis,
scores, Grad-CAM, history and the PDF report. The file picker itself was not clicked in that check
(headless browser); click through it once before the demo.

**Academic and educational use only. Not a diagnosis.** Say this at the start and when showing the report.

## Before the demo (10 minutes earlier)
1. From the repo (or submission) root, start the backend, then the frontend, in two terminals:
   ```
   .venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
   cd frontend; npm run dev
   ```
2. Open http://localhost:5173 . The sidebar should say **Final model: DenseNet121 + weighted loss (E3)**.
   If it says "Model not available yet", `runs/E3_densenet_weighted_bce/checkpoints/best.pt` is missing.
3. Reports & History: delete old analyses so the demo starts empty.
4. Have two **validation** images ready (do not use test images in the demo):
   - `data\fundus\images\002088.tiff`: true labels DR, TSLN, LS. E3 finds all three.
   - `data\fundus\images\001920.tiff`: true labels DR, TSLN. E3 predicts MH and MYA instead (a miss).
   These two were picked from E3's saved validation predictions: one fully correct multi-label
   image and one clear error. Say so if asked; do not present 002088 as typical.

## 1. Dashboard (45 s)
- One image can show several conditions at once, so this is multi-label: 45 labels, each with its
  own score and threshold.
- Point at "The data": 3,200 images; 24% of training images have 2+ labels; the chart shows the
  imbalance (DR 376 training images; 17 labels have fewer than 5).
- Point at the Model box: final model E3, validation and **test** scores, labelled by split.

## 2. Image Analysis (90 s)
- Upload `002088.tiff`, press Analyse.
- "Labels at or above their threshold": DR 0.97, LS 0.96, TSLN 0.31. Explain: a score is the
  model's output for one label, not a probability of disease. Each label has its own threshold,
  tuned on validation images (TSLN's is 0.11, DR's 0.66).
- "Show all 45": most labels are near 0. The tick on each bar is the threshold.

## 3. Explainable AI (90 s)
- Press "Explain with Grad-CAM". Choose LS, then DR, from the label list.
- Red = regions that raised that label's score most. Read "How to read Grad-CAM" aloud in short:
  it shows where the score came from, not where a lesion is.
- Mention the check: when the trained weights are replaced with random ones, the maps stop
  resembling the trained maps (rank correlation about 0.07 once the last dense block is random), so the
  maps depend on what the model learned.

## 4. An error, honestly (45 s)
- Upload `001920.tiff`. E3 predicts MH and MYA; the dataset says DR and TSLN. Open Grad-CAM for MYA.
- Say: the model is wrong here; on test it finds all labels in only 40 of 139 multi-label images.

## 5. Reports & History (45 s)
- Both analyses are listed with file name and time. Press "Report": printable page with the
  disclaimer at the top and bottom. Print → Save as PDF to show the PDF.

## 6. Model Performance (60 s)
- Test table for E0–E4. Final model vs baseline: macro PR-AUC (19 labels with 5+ cases) 0.606 vs
  0.130; paired interval +0.383 to +0.515.
- Paired differences: E3 − E2 "includes 0". Say plainly: E3 was chosen on validation by a rule fixed
  in advance; on test it is not better than E2, and we did not switch.
- Learning Center (optional, 15 s): six short articles, each from a public health page.

## If something fails
- "Server not reachable": the backend terminal is closed or still loading (it takes about 10 s).
- A Grad-CAM image does not appear: reload the page; the first map takes a few seconds on CPU.
- Use the screenshots in `results/` figures as a fallback.

# Report material (notes for the technical report)

Prepared by Claude Code as **notes and a checklist**, not as the report itself. The report is
written by Eiman and Fatima in their own words (see `docs/AI_USAGE.md`). Structure = the
"Suggested Report Structure" of the CS320 course project document (p.5), plus the required
contribution statement and AI-use statement.

Rules: every number comes from a saved file (path given). Where a run has not happened yet the
text says **not run yet**. Validation numbers are labelled as validation; test numbers come only
from `results/test/test_metrics.json` (one evaluation).

---

## 1. Problem and motivation
- Task: CS320 pool project **P10, Multi-label Retinal Disease Recognition** (Fundus Multi-disease).
  Statement: "multiple conditions may be present in the same image. The group must choose suitable
  evaluation criteria and provide evidence that the system handles the multi-label nature of the
  problem effectively."
- P10 is listed for groups of 3; we are 2. The course document allows a smaller group to take a
  larger group's project "provided it fulfills the complete project requirements". Say this.
- Why multi-label and not multi-class: one image can carry several findings (EDA: 458 of 1,920 train
  images have 2 or more labels, `results/eda/split_summary.json`), and 401 have none. Softmax over
  45 classes would force exactly one label per image.
- Educational use only; not a diagnostic system (course document p.1, proposal §10).

## 2. Dataset and task
All from `results/eda/` (computed by `scripts/eda.py` from the dataset files).
- MedIMeta `fundus` (Woerner et al., 2025), derived from RFMiD (Pachade et al., 2021).
  Zenodo record 7884735, `fundus.zip` md5 `e3ef6be180ec9583889d7ad8823e6eee`.
- 3,200 images, 224×224 RGB, official splits 1,920 / 640 / 640, used unchanged
  (`splits/` identical to `original_splits/`, checked).
- Task "disease labels": K = 45 binary labels, order from `info.yaml`. Full names from the RFMiD
  paper §3.2 (`src/retinacare/data/labels.py`).
- Imbalance: table `label_table.csv`, figure `fig_label_counts.png`. DR is the most frequent label
  (376 train positives); 17 labels have fewer than 5 train positives; ODPM and HR have 0 train positives
  (cannot be learned at all); 24 labels have fewer than 5 val positives.
- Labels per image: `labels_per_image.csv`, `fig_labels_per_image.png`. Mean 1.078 (train).
- Co-occurrence: `cooccurrence_train.csv`, `fig_cooccurrence.png`.
- Integrity: no missing label values, no corrupt images, no exact duplicate images within or across
  splits (`split_summary.json` → `image_checks`).
- Test label counts appear in the EDA as dataset description (the proposal promised per-split
  distributions). No modelling choice used them.

## 3. Baseline (E0)
Course document "Common Suggested Baseline Model" (p.1–2), implemented as written:
`src/retinacare/models/baseline_cnn.py`, `configs/e0_baseline.yaml`.

| Item | Course document | Ours | Note |
|---|---|---|---|
| Blocks | 3 × [Conv 3×3 (32/64/128), padding 1 → ReLU → MaxPool 2×2] | same | |
| Head | GAP → FC with K logits | GAP → Linear(128, 45) | |
| Init | random | PyTorch default | |
| Optimiser | Adam, lr 1e-3 | Adam, lr 1e-3, no weight decay, no schedule | |
| Epochs | about 20 | 20; checkpoint with best val macro PR-AUC kept | selection on val only |
| Loss | BCE with logits | `BCEWithLogitsLoss` | |
| Batch | fits hardware | 32 | |
| Preprocessing | resizing, normalisation | images already 224×224; ImageNet mean/std | same input for all runs |
| Not included | pretrained, ensembles, search, main technique | none of these | |

Deviations to report: none in the model. Mixed precision (float16 autocast) on the GPU is a speed
setting used for all runs, with the loss in float32. Normalising with ImageNet statistics rather
than dataset statistics keeps E0 and E1 inputs identical, so E1−E0 measures the model only.

## 4. Proposed approach and technical justification
One line of justification per choice; the decision log with dates is `docs/decisions.md`.

| Choice | Justification |
|---|---|
| DenseNet121, ImageNet weights (E1) | 1,920 training images is small for 45 labels; pretrained features need less data. DenseNet121 was named in the proposal and is common for retinal and chest images. Fixed before training, not searched. |
| Replace classifier with Linear(1024, 45) | one independent logit per label = multi-label output |
| Sigmoid per label, not softmax | labels are not mutually exclusive |
| 3 head-only epochs, backbone frozen, BN frozen | a random head would send large gradients into the pretrained weights at the start |
| Then full fine-tuning, AdamW lr 1e-4, wd 1e-4 | standard transfer-learning recipe; lower lr protects pretrained features |
| ReduceLROnPlateau (×0.5, patience 2) and early stopping (patience 6), max 30 epochs | stops when val stops improving; all on val |
| Same recipe E1–E4 | only one factor changes per comparison (course document instruction 5) |
| Augmentation (E2): flip, ±10° rotation, ±5% shift, 0.95–1.05 scale, ±10% brightness/contrast, no hue/saturation | fundus geometry varies slightly between captures; colour carries disease signs (haemorrhage, exudate, pallor) so colour is left almost untouched |
| Weighted BCE (E3): pos_weight = min(√(neg/pos), 10) from train labels | raw ratios reach 1,919 and would let 1–2 images dominate; square root and cap soften this; labels with 0 train positives get weight 1 |
| Focal loss (E4): γ = 2, α none | down-weights easy negatives (most of the 45 × N decisions); α = 0.25 from detection would down-weight positives, the opposite of what rare labels need |
| Model selection metric: val macro PR-AUC (labels with ≥ 1 val positive) | threshold-free, sensitive to rare positives, equal weight per label |
| Thresholds per label tuned for F1 on val if ≥ 5 val positives, else one shared threshold | a threshold fitted to 1–4 images is noise |
| Grad-CAM on the final feature map, from the logit | standard method (Selvaraju et al., 2017); logit avoids sigmoid saturation |
| Bootstrap 95% CIs over test images (1,000 resamples), paired for differences | one seed per experiment, so the CI shows sampling uncertainty of the test set (not training variance) |

## 5. Experimental setup
- Experiments (one change each):
  E0 baseline → E1 DenseNet121 (architecture + pretraining) → E2 E1 + augmentation →
  E3 best(E1, E2) + weighted BCE → E4 best(E1, E2) + focal loss.
  E3 and E4 both differ from the same reference in the loss only.
- Seed 42, one seed per experiment (scope agreed 2026-12-19). Extra seeds: **not done**. E5: **not done**.
- Hardware: Google Colab T4 (training); laptop CPU (evaluation). Software versions per run in
  `runs/<id>/run_info.json` → `env`; code commit in `run_info.json` → `git`.
- Splits: train for fitting; val for epoch selection, augmentation decision, final-model choice,
  thresholds; test once (`scripts/evaluate_test.py`, guarded; `tests/test_no_leakage.py`).
- Metrics and why:
  - Label-wise: per-label precision, recall, F1, ROC-AUC, PR-AUC; macro averages (equal weight per
    label, so rare labels count) and micro F1 (pooled, dominated by frequent labels). Macro values are
    given over labels with ≥ 1 positive (`*_all`) and over labels with ≥ 5 positives (`*_supported`),
    with the number of labels averaged. Rule fixed before any test result.
  - Image-level (P10 evidence, `src/retinacare/evaluation/multilabel.py`): sample-averaged F1,
    Hamming loss, exact-match ratio, results grouped by number of true labels (0, 1, 2+), true vs.
    predicted number of labels, all/some/none recovery for 2+ label images, true vs. predicted
    label co-occurrence. Conventions in the module docstring (e.g. an image with no true and no
    predicted label has sample F1 = 1; `sample_f1_labelled` excludes such images).
  - **Why Hamming loss looks good here:** Hamming loss is the share of the N × 45 image-label
    decisions that are wrong. With about 1.08 positive labels per image (val mean 1.083,
    `split_summary.json`), roughly 1.08 / 45 ≈ 2.4% of decisions are "present". A model that predicts
    "absent" for every label is therefore wrong on only ≈ 2.4% of decisions (Hamming loss ≈ 0.024)
    while finding no disease at all. So Hamming loss is always reported next to this all-negative
    reference on the same images (`hamming_loss_all_negative`), and next to sample F1 on labelled
    images, which is 0 for that trivial model. Test: `tests/test_multilabel.py::test_all_negative_predictor_hamming_equals_label_density`.
  - Trivial reference: train prevalence as the score for every image (ROC-AUC 0.5, PR-AUC = positive
    rate), in `test_metrics.json` → `prevalence_reference`.

## 6. Results and controlled comparisons
Not run yet. Fill from:
- Validation (development): `results/val/val_comparison.csv`, `fig_training_curves.png`,
  `fig_by_true_count_*.png`, `fig_<run>_count_confusion.png` (`scripts/evaluate_val.py`).
  Label them "validation; thresholds tuned on the same images".
- Augmentation decision E1 vs E2: val macro PR-AUC → `docs/decisions.md`.
- Final test table, E0 vs final (+ any others listed in `configs/frozen.yaml`), with 95% CIs and
  paired differences: `results/test/test_metrics.json`.
- Per-label: `results/test/<run>_per_label.csv`, `fig_per_label_f1_E0_vs_final.png`.
- P10 multi-label evidence, E0 vs final: `results/test/<run>_summary.json` → `multilabel`,
  `<run>_by_true_count.csv`, `<run>_count_confusion.csv`, `<run>_cooccurrence_pairs.csv`, figures.

Suggested tables: (a) E0–E4 val; (b) E0 vs final on test with CI; (c) P10 image-level, E0 vs final:
sample F1, sample F1 (labelled), Hamming loss and its all-negative reference, exact match;
(d) by number of true labels; (e) all/some/none for 2+ label images; (f) co-occurrence summary.
Report a loss in any comparison as plainly as a gain.

## 7. Error analysis and discussion
Not run yet. Fill from `scripts/error_analysis.py` (val during development; test after the one
evaluation) and `scripts/gradcam_figures.py` (val images):
- labels never predicted although present; lowest-F1 supported labels;
- "missed X, predicted Y instead" pairs (`*_missed_vs_predicted.csv`);
- normal images (no label) that received a predicted label (`*_normals_flagged.csv`);
- most confident false positives / negatives, with Grad-CAM (`results/gradcam/`);
- whether 2+ label images lose their second label (count confusion below the diagonal).
Grad-CAM shows regions that raised a label's score; it is not a lesion map.

## 8. Limitations
- 45 labels on 1,920 train images; ODPM and HR have no train positives; many labels have < 5 val or
  test positives, so their per-label numbers are very uncertain and thresholds are shared.
- One seed per experiment: differences smaller than training noise cannot be separated from it.
- Val is used for epoch selection, augmentation choice, final choice and thresholds, so val numbers
  are optimistic; only test numbers are unbiased, and the test set is small (640 images).
- Images are 224×224 (MedIMeta); small lesions may be lost by downsampling from up to 4288×2848.
- Single source dataset (RFMiD); no external validation.
- Grad-CAM is coarse (7×7 for DenseNet121) and not proof of what the model uses.
- Not a medical device; outputs are model scores.

## 9. Conclusion
Not run yet. Answer: did DenseNet121 beat the baseline (with CI)? Did augmentation, weighted BCE or
focal loss help on val, and does the frozen final model hold up on test? What does the image-level
analysis show about multi-label handling (2+ label images, label counts, co-occurrence)?

## 10. References and acknowledgement of external code/resources
Verify each entry before submission.
1. Woerner S., Jaques A., Baumgartner C. F. (2025). A comprehensive and easy-to-use multi-domain
   multi-task medical imaging meta-dataset. *Scientific Data* 12, 666. doi:10.1038/s41597-025-04866-4
2. Pachade S. et al. (2021). Retinal Fundus Multi-Disease Image Dataset (RFMiD). *Data* 6(2):14.
   doi:10.3390/data6020014
3. Huang G., Liu Z., van der Maaten L., Weinberger K. Q. (2017). Densely Connected Convolutional
   Networks. CVPR.
4. Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. (2017). Focal Loss for Dense Object Detection. ICCV.
5. Selvaraju R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
   Localization. ICCV.
6. Kingma D. P., Ba J. (2015). Adam: A Method for Stochastic Optimization. ICLR.
7. Loshchilov I., Hutter F. (2019). Decoupled Weight Decay Regularization. ICLR.
8. Zhang M.-L., Zhou Z.-H. (2014). A Review on Multi-Label Learning Algorithms. *IEEE TKDE* 26(8).
   (example-based metrics: Hamming loss, subset accuracy, sample F1)
9. Efron B., Tibshirani R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
10. PyTorch, torchvision (ImageNet DenseNet121 weights), scikit-learn, NumPy, pandas, matplotlib;
    FastAPI and React for the app.
- External code: none copied; Grad-CAM written from the paper with PyTorch hooks.
- AI tools: Claude Code, see `docs/AI_USAGE.md` (must be summarised in the report: code, writing, other).

## Contribution statement
Template: `docs/contribution_statement.md` (filled in by Eiman and Fatima).

## Academic and educational use only. Not a diagnosis.

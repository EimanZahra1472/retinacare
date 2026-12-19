# Report material (notes for the technical report)

Prepared by Claude Code as **notes and a checklist**, not as the report itself. The report is
written by Eiman and Fatima in their own words (see `docs/AI_USAGE.md`). Structure = the
"Suggested Report Structure" of the CS320 course project document (p.5), plus the required
contribution statement and AI-use statement.

Rules: every number comes from a saved file (path given). Where a run has not happened yet the
text says **not run yet**. Status 2026-12-19: all five runs trained, validation evaluation done,
choices frozen (commit 1b704e9), the one test evaluation run (commit 8dcffb0, results committed
in b5695c5). Numbers below are rounded to 3 decimals from the files named. Validation numbers are labelled as validation; test numbers come only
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
  E3 E2 + weighted BCE → E4 E2 + focal loss. E2 was the better of E1/E2 on val (decision in
  `docs/decisions.md`), so E2, E3 and E4 differ only in the loss (checked on the saved run configs).
- Code: E0–E2 trained from commit 712b7d7, E3–E4 from ee288d7; only the E3/E4 config files differ
  between those commits. The test evaluation ran at commit 8dcffb0 (clean tree).
- "Best epoch" is counted from 0. E3's best epoch was **the last of its 30 epochs** (see Limitations).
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

### 6.1 Validation (development; optimistic)
Source: `results/val/val_comparison.csv`. Thresholds, best epochs and the final choice were all
chosen on these images. Macro PR-AUC averages the 39 labels with a val case; "5+" = the 21 labels
with at least 5 val cases.

| Run | Best epoch / run | Macro PR-AUC | Macro PR-AUC 5+ | Macro F1 5+ | Micro F1 | Sample F1 | Exact match |
|---|---|---|---|---|---|---|---|
| E0 baseline CNN | 17 / 20 | 0.085 | 0.150 | 0.201 | 0.210 | 0.239 | 0.064 |
| E1 DenseNet121 | 11 / 18 | 0.337 | 0.543 | 0.561 | 0.598 | 0.621 | 0.433 |
| E2 + augmentation | 18 / 25 | 0.370 | 0.573 | 0.589 | 0.640 | 0.669 | 0.511 |
| E3 + weighted BCE | 29 / 30 | **0.399** | 0.593 | 0.615 | 0.655 | 0.676 | 0.505 |
| E4 + focal loss | 17 / 24 | 0.361 | 0.567 | 0.580 | 0.584 | 0.597 | 0.383 |

Val paired bootstraps (`results/val/bootstrap_*.json`): E2−E1 macro PR-AUC [−0.006, +0.070];
E3−E2 macro PR-AUC [−0.020, +0.071]. Both include 0. Figures: `fig_training_curves.png`,
`fig_by_true_count_*.png`, `fig_<run>_count_confusion.png`.

### 6.2 Test (one evaluation, frozen choices) — the main result
Source: `results/test/test_comparison.csv`, `test_metrics.json` (640 images). Thresholds tuned on
val. On test, 36 labels have at least 1 case, 19 have at least 5, 9 have none. Brackets: 95%
bootstrap CI (1,000 resamples, seed 0).

| Metric | E0 | E1 | E2 | **E3 (final)** | E4 |
|---|---|---|---|---|---|
| Macro PR-AUC, 36 labels (selection metric; no CI, see below) | 0.077 | 0.350 | 0.395 | 0.370 | 0.391 |
| Macro PR-AUC, 19 labels 5+ | 0.130 [0.114, 0.158] | 0.558 [0.473, 0.618] | 0.618 [0.522, 0.668] | 0.606 [0.508, 0.657] | 0.618 [0.519, 0.667] |
| Macro ROC-AUC, 5+ | 0.679 | 0.925 | 0.938 | 0.933 [0.885, 0.945] | 0.928 |
| Macro F1, 5+ (tuned thresholds) | 0.135 | 0.510 | 0.561 | 0.563 [0.442, 0.594] | 0.579 |
| Macro F1, 5+, threshold 0.5 | 0.025 | 0.384 | 0.442 | 0.493 | 0.433 |
| Macro F1, 36 labels | 0.072 | 0.287 | 0.334 | 0.323 | 0.339 |
| Micro F1 | 0.184 | 0.567 | 0.609 | 0.612 [0.580, 0.643] | 0.585 |
| Micro F1, threshold 0.5 | 0.092 | 0.588 | 0.614 | 0.627 | 0.603 |
| Sample F1 | 0.215 [0.193, 0.239] | 0.618 | 0.657 | 0.675 [0.641, 0.706] | 0.639 |
| Hamming loss (all-negative: 0.023) | 0.088 | 0.023 | 0.018 | 0.019 | 0.022 |
| Exact match | 0.073 | 0.438 | 0.494 | 0.505 [0.466, 0.545] | 0.430 |

Trivial reference (train prevalence as score): macro PR-AUC 0.029 (36 labels), 0.052 (5+),
ROC-AUC 0.5.

**Test macro PR-AUC two ways** (from `results/test/<run>_per_label.csv`; mean of per-label PR-AUC):

| Run | All 36 labels with ≥ 1 test case (selection metric) | 19 labels with ≥ 5 cases [95% CI] | The other 17 labels (1–4 cases, 40 cases in total) |
|---|---|---|---|
| E0 | 0.077 | 0.130 [0.114, 0.158] | 0.018 |
| E1 | 0.350 | 0.558 [0.473, 0.618] | 0.118 |
| E2 | 0.395 | 0.618 [0.522, 0.668] | 0.145 |
| **E3** | **0.370** | **0.606 [0.508, 0.657]** | 0.107 |
| E4 | 0.391 | 0.618 [0.519, 0.667] | 0.137 |

Why they differ: the 36-label mean is our selection metric (on val it averaged the 39 labels with a
val case). It includes 17 labels that have only 1–4 test cases. Their PR-AUC is very low (E3:
0.107 on average; 0 to 0.39 per label) and very unstable: with 1 case, PR-AUC is decided by where
one image ranks. So the 36-label mean is pulled down and moves with a handful of images. The
19-label (5+) mean is more stable and is the version we give intervals for.

Why we do not give intervals for the 36-label mean: in a bootstrap resample, a label with 1–4 test
cases often has no case drawn and is then left out of that resample's mean. Its low value drops
out, so the resampled means sit above the full-sample value (E3: 0.370, but the resampled 95% range
is 0.367–0.475). That interval would be misleading; use the 5+ intervals.

**Paired differences on test** (second minus first; planned in `configs/frozen.yaml` before the run):

| Comparison | Macro PR-AUC 5+ | Macro F1 5+ | Micro F1 | Sample F1 | Exact match |
|---|---|---|---|---|---|
| E1 − E0 (pretrained DenseNet) | +0.348 to +0.474 | +0.286 to +0.415 | +0.353 to +0.414 | +0.366 to +0.436 | +0.323 to +0.403 |
| E2 − E1 (augmentation) | +0.014 to +0.088 | +0.003 to +0.088 | +0.017 to +0.066 | +0.013 to +0.068 | +0.023 to +0.092 |
| E3 − E2 (weighted BCE) | −0.044 to +0.020 | −0.045 to +0.040 | −0.019 to +0.026 | −0.005 to +0.039 | −0.019 to +0.042 |
| E4 − E2 (focal loss) | −0.033 to +0.028 | −0.017 to +0.051 | −0.045 to −0.000 | −0.042 to +0.005 | −0.095 to −0.031 |
| E3 − E0 (final vs baseline) | +0.383 to +0.515 | +0.328 to +0.457 | +0.395 to +0.460 | +0.421 to +0.497 | +0.389 to +0.473 |

**What we can claim**
- The final model (E3) is far better than the course baseline on every metric; the whole paired
  interval is well above 0 (e.g. macro PR-AUC 5+ +0.38 to +0.52, sample F1 +0.42 to +0.50).
- Most of that gain comes from the pretrained DenseNet121 (E1 − E0).
- Mild augmentation helped on test too: every E2 − E1 interval is above 0 (small, +0.01 to +0.09).
- Tuning thresholds on val helps compared with a fixed 0.5 (E3 macro F1 5+: 0.563 vs 0.493).
- E3 is far above the trivial prevalence reference (macro PR-AUC 5+ 0.606 vs 0.052).

**What we cannot claim**
- That weighted BCE (E3) beats plain BCE (E2): every E3 − E2 interval includes 0, and on macro
  PR-AUC E3 is slightly *below* E2 on test (0.606 vs 0.618 on 5+; 0.370 vs 0.395 on 36 labels).
  E3 won on val by the pre-set rule; on test the loss change makes no detectable difference.
- That E3 is the best model on test: E2 and E4 have equal or higher macro PR-AUC. We report this
  as found and do not switch models (the choice was fixed on val before the test run).
- That focal loss helps: E4 − E2 is not better on any metric and clearly worse on exact match
  (−0.095 to −0.031) and slightly worse on micro F1.
- Anything about labels with fewer than 5 test cases (26 of 45 labels): too few cases.
- Training-to-training variation: one seed per run, so the intervals cover test-set sampling only.

### 6.3 P10 evidence: multi-label handling on test (E0 vs E3)
Source: `results/test/<run>_summary.json` → `multilabel`, `<run>_by_true_count.csv`,
`<run>_count_confusion.csv`, `<run>_cooccurrence_pairs.csv`; figures `fig_by_true_count_*.png`,
`fig_<run>_count_confusion.png`, `fig_per_label_f1_E0_vs_final.png`.

- Labels per image: true mean 1.045; E3 predicts 1.150, E0 predicts 3.788 (E0 floods labels).
- By number of true labels (exact match / sample F1):

| True labels | Images | E0 exact | E0 sample F1 | E3 exact | E3 sample F1 | E3 label recall |
|---|---|---|---|---|---|---|
| 0 | 134 | 0.164 | 0.164 | 0.903 | 0.903 | – |
| 1 | 367 | 0.065 | 0.197 | 0.493 | 0.621 | 0.703 |
| 2+ | 139 | 0.007 | 0.312 | 0.151 | 0.597 | 0.570 |

- Images with 2+ labels (139): E3 found **all** labels in 40, **some** in 80, **none** in 19
  (E0: 23 / 69 / 47); E3 found all and nothing extra in 21 (E0: 1).
- True vs predicted label count (E3, rows = true 0/1/2/3+, columns = predicted 0/1/2/3+):
  0: 121 10 3 0 · 1: 44 219 76 28 · 2: 7 51 31 27 · 3+: 0 5 5 13. Many 2-label images get only one
  label (51), and many 1-label images get two (76).
- Co-occurrence: 58 label pairs occur together in test. E3 predicts 90 different pairs (E0: 522);
  55 of 188 true pair instances found (pooled pair recall 0.29, E0 0.18); correlation of true vs
  predicted pair counts 0.62 (E0 0.28). Most common true pair DR+ODC (26 images): E3 predicted both
  in only 3. TSLN+ODC (19): 12 found.
- **Hamming loss** (see §5): E3 0.019 vs 0.023 for "predict nothing"; E0 0.088 is *worse than
  predicting nothing*. This is why Hamming loss is never shown alone.

## 7. Error analysis and discussion
Sources: `results/error_analysis/test/E3_densenet_weighted_bce_*` (from the saved test
predictions; no test images reloaded), same for `val/`; Grad-CAM `results/gradcam/` on
**validation** images only (only `evaluate_test.py` may load test images).

- Errors on test: 306 false-positive and 239 false-negative label decisions over 640 images.
- Strong labels (test, 5+ cases): MYA PR-AUC 0.94, DR 0.91, MH 0.85, BRVO 0.81, ODE 0.78.
  Weak: ERM 0.12, MS 0.22, CRS 0.27, DN 0.28, ODP 0.39 (`E3_..._per_label.csv`).
- Ten labels with test cases were never predicted: ST, RP, CWS, CB, PRH, HR, TD, CME, CF, CL
  (all rare; HR has no training images at all).
- Missed X, predicted Y instead (`*_missed_vs_predicted.csv`): DR→TSLN (8 images), ODC→MH (7),
  DR→MH (7), DR→DN (7), DN→MH (6), CSR→DN (5). MH (media haze) is the label most often predicted
  instead of the true one. Possible explanations (not checked; verify with the images or a source
  before using them): MH relates to overall image clarity rather than one spot, and DR and DN may
  share small spot-like findings.
- Normal images flagged: 13 of 134 images without any label got at least one predicted label.
- Second labels are lost: for 2-label images, 51 of 116 got only one predicted label.
- Grad-CAM (`gradcam_val_E3_..._vs_E0_baseline_cnn.png`, validation cases; observations from these nine examples only): E3 maps are broad and
  centred on the posterior pole or optic disc; E0 maps are small and scattered, or highlight the
  image border. For confident false negatives (score ≈ 0) the map is nearly empty: nothing raised
  the score, so Grad-CAM has nothing to show. Grad-CAM shows where the score came from, not lesions.
- **Weight-randomisation check** (Adebayo et al., 2018; `sanity_E3_densenet_weighted_bce.json`,
  `fig_sanity_E3_densenet_weighted_bce.png`, 24 validation images): trained weights replaced by
  random ones step by step from the classifier down; Spearman rank correlation with the trained
  map: classifier only 0.55 (median 0.67); + dense block 4: 0.07; + block 3: 0.05; + block 2: 0.07;
  all weights: −0.34. Maps become empty in up to 8 of 24 images and are left out of those means.
  So E3's Grad-CAM depends on the learned weights (it passes the check); once the last dense block
  is random, the map no longer resembles the trained one. A fully random network highlights the
  black border, the opposite of the trained maps.

## 8. Limitations
- 45 labels on 1,920 train images; ODPM and HR have no train positives; many labels have < 5 val or
  test positives (26 of 45 on test), so their per-label numbers are very uncertain and thresholds
  are shared.
- One seed per experiment: differences smaller than training noise cannot be separated from it.
  The E3 vs E2 and E4 vs E2 differences are within that range.
- **E3's best epoch was the last of its 30 epochs** and val macro PR-AUC was still rising (0.3915 in
  the second-to-last epoch, 0.3987 in the last). A longer run might have scored higher; not retrained,
  by decision, to keep the plan fixed.
- The model chosen on val (E3) is not the best on test by macro PR-AUC (E2, E4 slightly higher,
  within noise). Choosing on val and reporting test as-is is the correct procedure; it shows how
  small and noisy the loss effects are.
- Val is used for epoch selection, augmentation choice, final choice and thresholds, so val numbers
  are optimistic (E3 val sample F1 0.676 vs test 0.675; macro PR-AUC 0.399 vs 0.370); only test
  numbers are unbiased, and the test set is small (640 images).
- Images are 224×224 (MedIMeta); small lesions may be lost by downsampling from up to 4288×2848.
- Single source dataset (RFMiD); no external validation.
- Grad-CAM is coarse (7×7 for DenseNet121) and not proof of what the model uses; empty maps for
  low scores.
- Not a medical device; outputs are model scores.

## 9. Conclusion
- A pretrained DenseNet121 with mild augmentation and val-tuned per-label thresholds is far better
  than the course baseline on the held-out test set (E3 vs E0: macro PR-AUC on 19 labels 0.606 vs
  0.130, sample F1 0.675 vs 0.215, both with paired intervals well above 0).
- Pretraining gives most of the gain; augmentation adds a small but consistent gain; the two
  imbalance losses (weighted BCE, focal) do not give a detectable improvement over plain BCE on
  test, and focal loss lowers exact match.
- Multi-label handling: E3 predicts about the right number of labels per image (1.15 vs 1.05),
  keeps 90% of normal images clean, finds all labels in 40 of 139 multi-label images and some in
  80 more, and its predicted label pairs follow the true pair pattern (r = 0.62). Its main weakness
  is the second label of multi-label images and rare labels.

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
11. Adebayo J., Gilmer J., Muelly M., Goodfellow I., Hardt M., Kim B. (2018). Sanity Checks for
    Saliency Maps. NeurIPS. (weight-randomisation check)
- External code: none copied; Grad-CAM written from the paper with PyTorch hooks.
- AI tools: Claude Code, see `docs/AI_USAGE.md` (must be summarised in the report: code, writing, other).

## Contribution statement
Template: `docs/contribution_statement.md` (filled in by Eiman and Fatima).

## Academic and educational use only. Not a diagnosis.

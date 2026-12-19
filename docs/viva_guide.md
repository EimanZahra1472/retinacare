# Viva guide

For Eiman and Fatima to practise with. Short answers, each tied to a file you can open in the viva.
Learn the reasoning, not the wording; answer in your own words. Numbers are from
`results/test/test_comparison.csv`, `results/test/test_metrics.json` and `results/val/val_comparison.csv`
unless stated.

## The question you will most likely get

**Why isn't your final model the best on test?**
- We chose the final model on validation, with a rule fixed before training: highest validation
  macro PR-AUC. E3 had it (0.399 vs E2 0.370, E4 0.361).
- On test, E3 is slightly below E2 and E4 on macro PR-AUC (19 labels with 5+ cases: 0.606 vs 0.618
  and 0.618), but the paired 95% interval for E3 − E2 is −0.044 to +0.020: it includes 0. So the
  test set cannot tell E3 and E2 apart. The same was true on validation (E3 − E2: −0.020 to +0.071).
- So the honest reading is: the loss change (weighted BCE) makes no detectable difference. Which of
  E2/E3/E4 looks best depends on which 640 images you happen to test on.
- We did not switch to E2 after seeing test results. That would be choosing on the test set, and the
  test number would no longer be an unbiased estimate. The rule is in `configs/frozen.yaml`, committed
  before the test run (commit 1b704e9; test run at 8dcffb0).
- E3 is still far better than the baseline (E3 − E0: +0.383 to +0.515), which is the main claim.
- On some metrics E3 is highest on test (sample F1 0.675, exact match 0.505, micro F1 0.612), so
  "best" depends on the metric, which is another sign the differences are small.

## Problem and data
**Why multi-label and not multi-class?** One image can carry several findings: 24% of training
images have 2+ labels and 21% have none (`results/eda/`). Softmax forces exactly one label; we use
one sigmoid per label, so each label is a separate yes/no decision.

**How imbalanced is it?** DR has 376 training images; 17 of 45 labels have fewer than 5; HR and ODPM
have none (cannot be learned). On test, only 19 labels have 5+ cases and 9 have none.

**Did you change the splits?** No. Official 1,920 / 640 / 640 splits, checked identical to the
original splits file.

## Baseline (E0)
**What is it?** The course document's baseline: 3 conv blocks (32/64/128 filters, 3×3, padding 1,
ReLU, max-pool), global average pooling, linear layer to 45 logits, Adam lr 1e-3, 20 epochs, BCE
with logits.

**Why is E0 so weak?** It is small, trained from scratch on 1,920 images for 45 labels. It predicts
about 3.8 labels per image when the truth is about 1.0, and its Hamming loss (0.088) is worse than
predicting nothing at all (0.023).

## Method choices
**Why DenseNet121 with ImageNet weights?** Little data for 45 labels; pretrained features need less.
It was named in our proposal. E1 − E0 is the biggest gain (macro PR-AUC 5+: +0.348 to +0.474).

**Why freeze the backbone for 3 epochs first?** The new classifier starts random; its large early
gradients would disturb the pretrained weights. Train the head first, then fine-tune everything with
a smaller learning rate (1e-4).

**Why that augmentation?** Mild flips, small rotations, shifts, scale and brightness/contrast, no hue
change: retinal colour carries disease signs. E2 − E1 on test: +0.014 to +0.088 (macro PR-AUC 5+).

**Weighted BCE: how are the weights set?** pos_weight = min(√(negatives/positives), 10) from the
training labels. Raw ratios reach 1,919; square root and cap stop 1–2 images dominating.

**Focal loss: why γ = 2 and no α?** γ = 2 is the value the focal loss paper (Lin et al., 2017) reports as working best. α = 0.25 would down-weight
positives, the opposite of what rare labels need. Result: no better than BCE, and worse exact match
(E4 − E2: −0.095 to −0.031).

**Why one change at a time?** So each difference has one cause. E2, E3, E4 differ only in the loss;
we checked the saved configs.

## Evaluation
**Why macro PR-AUC as the selection metric?** It does not need a threshold, gives each label equal
weight (rare labels count), and unlike ROC-AUC it is not flattered by the many easy negatives.

**Why two versions of macro PR-AUC (36 vs 19 labels)?** The 36-label mean includes 17 labels with
only 1–4 test cases; their PR-AUC is very low and decided by a few images (E3: 0.107 on average), so
they pull the mean down (0.370 vs 0.606 on the 19 labels with 5+ cases). We give intervals only for
the 19-label version: in bootstrap resamples the rare labels often vanish, which shifts the 36-label
values upwards, so its interval would mislead.

**How were thresholds chosen?** On validation only, per label to maximise F1 if the label has at
least 5 validation cases (21 labels), otherwise one shared threshold (24 labels). A threshold fitted
to 1–4 images is noise. Tuned thresholds beat a fixed 0.5 on test (E3 macro F1 5+: 0.563 vs 0.493).

**Why does Hamming loss look good?** About 1 label in 45 is present, so "predict nothing" is right
on about 97.7% of decisions (Hamming loss 0.023). We always show it next to that reference. E3: 0.019.

**What evidence shows it handles the multi-label problem (P10)?**
- Labels per image: E3 predicts 1.15, truth 1.05 (E0: 3.79).
- 121 of 134 images with no label stay empty.
- Images with 2+ labels (139): all found in 40, some in 80, none in 19 (E0: 23 / 69 / 47).
- Predicted label pairs follow the true pairs (correlation of pair counts 0.62; E0 0.28).
- Weakness: the second label; 51 of 116 two-label images get only one predicted label.
Files: `results/test/E3_densenet_weighted_bce_summary.json`, `_by_true_count.csv`, `_count_confusion.csv`.

**What do the confidence intervals mean?** 1,000 bootstrap resamples of the 640 test images; a
paired interval scores both models on the same resamples. They show test-set sampling uncertainty
only, not training randomness (one seed per experiment).

**How did you avoid test leakage?** Only `scripts/evaluate_test.py` can load the test split
(`allow_test` guard, `tests/test_no_leakage.py`). It refuses to run if the frozen choices or
thresholds are not committed, if code is uncommitted, or if it has run before. Grad-CAM figures use
validation images.

## Grad-CAM
**What does it show?** Regions that raised one label's score, from the last feature map (7×7 for
DenseNet121), using the logit. Not lesion locations, not proof of disease.

**How do you know the maps are not just image edges?** The weight-randomisation check (Adebayo et
al., 2018): replace trained weights by random ones, step by step from the classifier down. Rank
correlation with the trained map: 0.55 after the classifier, about 0.07 once dense block 4 is random,
−0.34 when everything is random (`results/gradcam/sanity_E3_densenet_weighted_bce.json`). The maps
depend on learned weights.

**Why are some maps empty?** If nothing in the image raises the score (score near 0), Grad-CAM has
nothing to show. This happens for confident false negatives.

## Limitations (say them before you are asked)
- One seed per experiment; E5 and extra seeds not done.
- E3's best epoch was the last of its 30 epochs; it might have improved with more training. Not
  retrained, to keep the plan fixed.
- 26 of 45 labels have fewer than 5 test cases; 10 labels with test cases were never predicted.
- 224×224 images; single dataset, no external validation.
- Validation numbers are optimistic (used for every choice); only test numbers are unbiased.

## The app
**What is it?** FastAPI backend + React frontend; six modules (Dashboard, Image Analysis,
Explainable AI, Model Performance, Learning Center, Reports & History). It serves the frozen final
model, shows model scores with their thresholds, and says "Academic and educational use only. Not a
diagnosis." on every analysis page and report.

**Is it a medical device?** No. No treatment advice; outputs are model scores.

## Use of AI
Claude Code helped with code, documents and analysis; everything is logged in `docs/AI_USAGE.md`.
Be ready to explain any file you submit, in your own words. The report text is yours.

## Who did what
See `docs/contribution_statement.md` (filled in by the two of you).

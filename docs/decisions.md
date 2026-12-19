# Decisions log

Every modelling/evaluation choice, when it was made, and on what evidence. Choices are made on
train/val only; test is used once, after the "Frozen" section is complete and committed.

## Fixed before any training (2026-12-19)

| Decision | Value | Why |
|---|---|---|
| Splits | MedIMeta `splits/` unchanged (identical to `original_splits/`, verified) | proposal §3 |
| Task / K | `disease labels`, K = 45 read from `info.yaml` | dataset files |
| Input normalisation | ImageNet mean/std for all runs | same preprocessing for every model |
| Baseline conv padding | 1 (spatial size kept before each pool) | course project document p.2 specifies padding 1 (the proposal's table omits it) |
| Batch size | 32 for all runs | fits a T4; proposal: "according to hardware" |
| Seed | 42, one seed per experiment | scope agreed for the deadline |
| E0 optimiser | Adam lr 0.001, no weight decay, no schedule, 20 epochs, best epoch on val | course document p.2 ("Adam ... 1×10⁻³, a maximum of about 20 epochs"), proposal §4 |
| E0 loss | BCEWithLogitsLoss, 45 logits | course document p.2: "For a K-label multilabel task, use K output logits with binary cross-entropy with logits" |
| E0 AMP (float16 autocast on GPU) | on, as for all runs | numerical speed-up only; loss computed in float32; not a modelling change |
| DenseNet (E1–E4, identical) | 3 head-only epochs (AdamW lr 1e-3, backbone frozen, BN in eval), then full fine-tune AdamW lr 1e-4, weight decay 1e-4, ReduceLROnPlateau(×0.5, patience 2) on val macro PR-AUC, early stopping patience 6, max 30 epochs | standard transfer-learning recipe; set once, not tuned |
| Output bias init | PyTorch default for all runs | brief: same for all |
| Selection metric | val macro PR-AUC over labels with ≥1 val positive | brief §5 |
| Weighted BCE | pos_weight = min(sqrt(neg/pos), 10) from TRAIN labels; labels with 0 train positives → 1 | raw ratios up to 1919 would dominate the loss |
| Focal loss | gamma 2, alpha none | alpha 0.25 down-weights positives, wrong for rare labels |
| Augmentation (E2) | hflip, rotate ±10°, shift ±5%, scale 0.95–1.05, brightness/contrast ±10%, no hue/saturation | colour carries disease information |
| Threshold rule | per-label F1-optimal on val if ≥5 val positives; otherwise one shared threshold maximising pooled F1 on val; grid 0.01–0.99 | per-label thresholds on 1–4 images are noise |
| "Supported" macro minimum | ≥5 positives in the evaluated split | fixed now, before any test result exists |
| Bootstrap | 1000 resamples of test images, percentile 95% CI, paired for differences | brief §6 |

| P10 image-level metrics | sample F1 (image with no true and no predicted label = 1; also reported over labelled images only), Hamming loss always next to the all-negative reference on the same images, exact match; groups 0 / 1 / 2+ true labels; count confusion (0,1,2,3+); all/some/none for 2+ label images; true vs predicted co-occurrence | P10 asks for evidence of multi-label handling; conventions fixed in `evaluation/multilabel.py` before any result |
| Test evaluation set | E0 and the final model (+ any run listed in `configs/frozen.yaml` → `other_run_ids` before the test run) | baseline comparison required by the course document |

## Augmentation for E3/E4 (decided 2026-12-19, validation only)
Decision: E3 and E4 use E2's mild augmentation (`data.augment: true`). Between E2, E3 and E4 the
loss is the only change (E3 weighted BCE, E4 focal loss); every other setting equals E2.

Evidence (validation split only, read from `runs/<id>/status.json`; all three runs trained on Colab T4
from code commit 712b7d7, clean tree, seed 42, one seed each):

| Run | Change from previous | Best epoch (counted from 0) / epochs run | Best val macro PR-AUC |
|---|---|---|---|
| E0_baseline_cnn | course baseline | 17 / 20 | 0.0853 |
| E1_densenet_bce | DenseNet121, ImageNet weights | 11 / 18 (early stop) | 0.3368 |
| E2_densenet_aug_bce | E1 + augmentation | 18 / 25 (early stop) | 0.3698 |

The macro PR-AUC used for model selection averages over the labels with at least one validation
positive (39 of 45). E2 is higher than E1 by 0.033 on one seed. The test split was not used.

Uncertainty (added after the decision, same validation images; `scripts/bootstrap_val.py`, 1000 paired
resamples, seed 0, file `results/val/bootstrap_E2_densenet_aug_bce_vs_E1_densenet_bce.json`), E2 minus E1:
macro PR-AUC over labels with a val positive 95% CI [-0.006, +0.070] (includes 0); over labels with 5+
val positives [+0.001, +0.071]; sample F1 [+0.023, +0.073]; exact match [+0.048, +0.111]. So the
selection metric alone does not separate E1 and E2 with confidence; the image-level metrics favour E2.
These intervals are optimistic (val also chose the epoch and thresholds) and come from one seed.
The decision rule (higher val macro PR-AUC) was fixed before the runs and is kept; the report must
state that the augmentation gain is small and uncertain.

## Frozen before test evaluation (2026-12-19, validation only)
All five runs finished on Colab T4, seed 42, one seed each. E0–E2 from commit 712b7d7, E3–E4 from
ee288d7; between the two commits only the E3/E4 config files changed (`git diff 712b7d7 ee288d7`).
E3 and E4 differ from E2 only in the loss (checked on the saved run configs).

| Run | Loss | Best epoch (counted from 0) / epochs run | Val macro PR-AUC (39 labels with a val case) |
|---|---|---|---|
| E0_baseline_cnn | BCE | 17 / 20 | 0.0853 |
| E1_densenet_bce | BCE | 11 / 18 | 0.3368 |
| E2_densenet_aug_bce | BCE | 18 / 25 | 0.3698 |
| E3_densenet_weighted_bce | weighted BCE | 29 / 30 | 0.3987 |
| E4_densenet_focal | focal | 17 / 24 | 0.3611 |

- **Final model: E3_densenet_weighted_bce**, by the rule fixed before training (highest val macro
  PR-AUC). No retraining or further tuning after this choice.
- **Baseline: E0_baseline_cnn.** E1, E2 and E4 are evaluated on test as references only; their
  test numbers are reported but choose nothing.
- **Thresholds:** tuned on validation for every run by `scripts/evaluate_val.py` (per label,
  F1-optimal, for the 21 labels with at least 5 val positives; one shared threshold for the other
  24), tied to each checkpoint by sha256, committed in `results/thresholds/` with this file.
- **min_support 5**, **bootstrap 1000 resamples, seed 0** (unchanged).

Uncertainty on validation (`results/val/bootstrap_E3_densenet_weighted_bce_vs_E2_densenet_aug_bce.json`,
E3 minus E2, paired, 1000 resamples): macro PR-AUC [-0.020, +0.071], sample F1 [-0.016, +0.030],
exact match [-0.038, +0.027]. Every interval includes 0: on validation, weighted BCE is not clearly
better than plain BCE. The choice follows the pre-set rule; the report must say the gain is uncertain.

**Limitations to report:**
- **E3's best epoch was its last one (the last of 30 epochs, the cap set in the config).** Its val macro PR-AUC was
  still rising (0.3915 in the second-to-last epoch, 0.3987 in the last), so a longer run might have scored higher. Not
  retrained, by decision, to keep the plan and the one-change-at-a-time comparison.
- One seed per experiment (extra seeds and E5 not done).
- Validation chose the epochs, the thresholds and the final model, so all validation numbers are
  optimistic; only the test numbers are unbiased.
- Focal loss (E4) did worse than plain BCE (E2) on val macro PR-AUC and sample F1 (0.597 vs 0.669).

## After the test evaluation (2026-12-19)
The one test run (commit 8dcffb0, results in `results/test/`, committed in b5695c5) evaluated
E0–E4 with the frozen thresholds. On test, E3 is not the highest on macro PR-AUC (E2 and E4 are
slightly higher; the E3 − E2 paired interval includes 0). As planned, nothing was retrained,
retuned or switched: E3 stays the final model and the result is reported as found
(`docs/report_material.md` §6.2).

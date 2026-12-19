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

## Augmentation for E3/E4 (pending E1 vs E2 val results)
not decided yet

## Frozen before test evaluation
not frozen yet

# Results: experiments after the original ablation study

Methods are in `METHODS.md`. All numbers are exactly as measured, including collapsed runs (a run that predicts one
class for every test window, pred_up_share 0 or 1) and pipelines that did worse.

## 1. New encodings, same setup as the original ablation study

Setup: ResNet-34, 14 macro channels, the original 282 / 70 / 70 split, test 2025-05-16 → 2026-10-01, seeds 490 and
491, mean ± std over the 2 seeds. The test split is 64.3% up, so always predicting up scores accuracy 0.643,
macro-F1 0.391 and balanced accuracy 0.500. Read AUC and balanced accuracy rather than accuracy.

| Pipeline | Config | AUC | Balanced acc | Accuracy | Macro-F1 | pred_up_share | best_epoch | Params | s/epoch | Collapsed |
|---|---|---|---|---|---|---|---|---|---|---|
| GASF *(original)* | `enc_gasf` | 0.446 ± 0.065 | 0.479 ± 0.058 | 0.536 ± 0.091 | 0.474 ± 0.051 | 0.69 ± 0.13 | 3.5 ± 0.7 | 21,284,354 | 3.38 ± 0.06 | 0/2 |
| GADF *(original baseline)* | `baseline` | 0.459 ± 0.003 | 0.502 ± 0.003 | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.44 ± 0.63 | 1.5 ± 0.7 | 21,284,354 | 3.77 ± 0.74 | 1/2 |
| GASF+GADF *(original)* | `enc_both` | 0.561 ± 0.021 | 0.538 ± 0.053 | 0.629 ± 0.020 | 0.484 ± 0.131 | 0.83 ± 0.24 | 4.5 ± 4.9 | 21,292,418 | 3.84 ± 0.61 | 1/2 |
| Fusion, fixed w = 0.5 | `enc_fused_fixed` | 0.488 ± 0.019 | 0.489 ± 0.016 | 0.571 ± 0.101 | 0.434 ± 0.060 | 0.79 ± 0.30 | 4.5 ± 2.1 | 21,284,354 | 2.68 ± 0.08 | 1/2 |
| Fusion, learned w | `enc_fused_learned` | 0.507 ± 0.003 | 0.477 ± 0.002 | 0.436 ± 0.091 | 0.406 ± 0.098 | 0.35 ± 0.31 | 2.5 ± 0.7 | 21,284,368 | 2.78 ± 0.04 | 0/2 |
| MTF | `enc_mtf` | 0.436 ± 0.075 | 0.461 ± 0.061 | 0.479 ± 0.111 | 0.451 ± 0.075 | 0.55 ± 0.19 | 3.5 ± 2.1 | 21,284,354 | 2.83 ± 0.25 | 0/2 |
| GAF+MTF | `enc_gaf_mtf` | 0.586 ± 0.042 | 0.529 ± 0.041 | 0.600 ± 0.061 | 0.469 ± 0.109 | 0.76 ± 0.34 | 4.0 ± 2.8 | 21,300,482 | 2.82 ± 0.02 | 1/2 |
| Recurrence plot | `enc_rp` | 0.515 ± 0.018 | 0.500 ± 0.000 | 0.643 ± 0.000 | 0.391 ± 0.000 | 1.00 ± 0.00 | 2.5 ± 0.7 | 21,284,354 | 2.70 ± 0.03 | **2/2** |
| Logistic regression *(original)* | `logreg` | **0.620 ± 0.000** | **0.593 ± 0.000** | 0.614 ± 0.000 | **0.590 ± 0.000** | 0.60 ± 0.00 | – | 673 | – | 0/2 |

Per-run values: `new_encodings/runs.csv` (new) and `original_ablation_reference/runs.csv` (original). Seed means and
stds for every pipeline: `summary_all_pipelines.csv`. Figure: `figures/auc_by_pipeline.png`.

**Per-seed results for the new pipelines:**

| Config | Seed | AUC | Balanced acc | Accuracy | Macro-F1 | pred_up_share | best_epoch / epochs run | s/epoch |
|---|---|---|---|---|---|---|---|---|
| `enc_fused_fixed` | 490 | 0.502 | 0.478 | 0.500 | 0.476 | 0.571 | 6 / 10 | 2.74 |
| `enc_fused_fixed` | 491 | 0.475 | 0.500 | 0.643 | 0.391 | **1.000 (collapsed: all up)** | 3 / 7 | 2.63 |
| `enc_fused_learned` | 490 | 0.505 | 0.478 | 0.500 | 0.476 | 0.571 | 2 / 6 | 2.81 |
| `enc_fused_learned` | 491 | 0.509 | 0.476 | 0.371 | 0.337 | 0.129 | 3 / 7 | 2.76 |
| `enc_mtf` | 490 | 0.489 | 0.504 | 0.557 | 0.504 | 0.686 | 2 / 6 | 3.01 |
| `enc_mtf` | 491 | 0.382 | 0.418 | 0.400 | 0.398 | 0.414 | 5 / 9 | 2.65 |
| `enc_gaf_mtf` | 490 | 0.616 | 0.500 | 0.643 | 0.391 | **1.000 (collapsed: all up)** | 2 / 6 | 2.81 |
| `enc_gaf_mtf` | 491 | 0.556 | 0.558 | 0.557 | 0.546 | 0.514 | 6 / 10 | 2.84 |
| `enc_rp` | 490 | 0.502 | 0.500 | 0.643 | 0.391 | **1.000 (collapsed: all up)** | 2 / 6 | 2.68 |
| `enc_rp` | 491 | 0.527 | 0.500 | 0.643 | 0.391 | **1.000 (collapsed: all up)** | 3 / 7 | 2.71 |

**Findings:**

- **No image pipeline beats logistic regression** on AUC, balanced accuracy or macro-F1.
- **GAF+MTF has the highest mean AUC of any image pipeline (0.586).** That is above GASF+GADF (0.561) but below
  logistic regression (0.620). One of its two seeds collapsed to always predicting up: seed 490 had AUC 0.616 but
  balanced accuracy 0.500, so it ranks windows somewhat but never predicts down. With 2 seeds and 70 test windows,
  the 0.025 AUC gap over GASF+GADF is within seed noise (seed std 0.042).
- **Weighted fusion did not help.** Fixed w = 0.5 gives AUC 0.488 and learned w gives 0.507. Both are lower than
  stacking GASF and GADF as separate channels (0.561) and close to chance. The learned weights stayed near 0.5 on
  average (0.484 and 0.480) and the two seeds disagree per series, so the fusion layer did not find a stable
  preference (`METHODS.md`).
- **MTF alone is the worst pipeline:** AUC 0.436 ± 0.075. Seed 491 scored 0.382, below chance.
- **The recurrence plot collapsed on both seeds** to always predicting up, so its accuracy of 0.643 is just the
  always-up score.
- **Collapsed runs:** 4 of the 10 new runs collapsed to all up (fused fixed 491, GAF+MTF 490, RP 490
  and 491). In the original study, GADF 490 collapsed to all down and GASF+GADF had 1 collapsed seed.
- **Timing:** seconds per epoch for the new runs (2.6–3.0) and the original rows (3.4–3.8) were measured in
  different sessions on the same MPS device. Treat the difference as machine load, not model cost. The parameter
  counts differ by under 0.1%.

## 2. Idea 1 / idea 2 small models on the ablation's test set (`test70`)

Copied from `results/ideas/20261114_121217/`: 3 seeds, mean ± std. The `stride5` pool uses the ablation's data
(282 training windows). `idea1_merged` is the fixed w = 0.5 fusion with a small CNN.

| Config | Pool | AUC | Balanced acc | Accuracy | Macro-F1 | pred_up_share | best_epoch | Params | Collapsed |
|---|---|---|---|---|---|---|---|---|---|
| `logreg` | stride5 | **0.620 ± 0.000** | **0.593 ± 0.000** | 0.614 ± 0.000 | 0.590 ± 0.000 | 0.60 ± 0.00 | – | (not logged) | 0/3 |
| `idea2_tokens` | stride5 | 0.513 ± 0.033 | 0.489 ± 0.008 | 0.571 ± 0.052 | 0.460 ± 0.035 | 0.79 ± 0.15 | 5.0 ± 2.0 | 58,034 | 0/3 |
| `idea1_merged` | stride5 | 0.484 ± 0.058 | 0.500 ± 0.000 | 0.586 ± 0.057 | 0.458 ± 0.058 | 0.80 ± 0.20 | 3.0 ± 1.0 | 96,898 | 1/3 |
| `small_cnn_both` | stride5 | 0.471 ± 0.031 | 0.507 ± 0.043 | 0.462 ± 0.115 | 0.419 ± 0.146 | 0.34 ± 0.32 | 3.3 ± 2.5 | 100,930 | 1/3 |
| `resnet34_gadf` | stride5 | 0.419 ± 0.019 | 0.487 ± 0.023 | 0.462 ± 0.157 | 0.343 ± 0.070 | 0.41 ± 0.52 | 2.3 ± 1.5 | 21,284,354 | 2/3 |
| `logreg` | stride1 | 0.560 ± 0.000 | 0.533 ± 0.000 | 0.571 ± 0.000 | 0.533 ± 0.000 | 0.64 ± 0.00 | – | (not logged) | 0/3 |
| `resnet34_gadf` | stride1 | 0.533 ± 0.120 | 0.541 ± 0.086 | 0.567 ± 0.108 | 0.539 ± 0.092 | 0.60 ± 0.10 | 1.0 ± 0.0 | 21,284,354 | 0/3 |
| `idea2_tokens` | stride1 | 0.508 ± 0.036 | 0.437 ± 0.036 | 0.448 ± 0.030 | 0.432 ± 0.032 | 0.52 ± 0.04 | 3.0 ± 0.0 | 58,034 | 0/3 |
| `idea1_merged` | stride1 | 0.487 ± 0.044 | 0.490 ± 0.084 | 0.424 ± 0.086 | 0.391 ± 0.129 | 0.27 ± 0.24 | 1.3 ± 0.6 | 96,898 | 0/3 |
| `small_cnn_both` | stride1 | 0.472 ± 0.066 | 0.464 ± 0.059 | 0.471 ± 0.065 | 0.457 ± 0.059 | 0.51 ± 0.07 | 1.7 ± 1.2 | 100,930 | 0/3 |

Seconds per epoch were not recorded in this run. The test350 results and per-run rows are in
`ideas_small_models/`.

## 3. Walk-forward benchmarks (different protocol; not comparable with sections 1 and 2)

**v2 dataset** (`v2_walkforward/results.csv`): 15 walk-forward folds, July 2019 – October 2026, small CNN (not
ResNet-34). Each CNN row averages the probabilities of 3 seeds, so per-seed std, best_epoch and seconds per epoch
are not available. Gain = accuracy minus the best constant guess on the same test labels. Fracdiff inputs unless
noted.

| Label | Model | AUC | Balanced acc | Accuracy | Macro-F1 | pred_up_share | Gain | Params |
|---|---|---|---|---|---|---|---|---|
| `up` | GAF CNN | 0.505 | 0.506 | 0.587 | 0.444 | 0.91 | −0.013 | 96,898 |
| `up` | MTF CNN | 0.483 | 0.500 | 0.545 | 0.491 | 0.73 | −0.055 | 96,898 |
| `up` | MTF CNN, returns | 0.511 | 0.510 | 0.549 | 0.505 | 0.70 | −0.051 | 96,898 |
| `up` | RP CNN | 0.474 | 0.510 | 0.575 | 0.480 | 0.83 | −0.025 | 96,898 |
| `up` | GAF+MTF CNN (42 ch) | 0.492 | 0.493 | 0.557 | 0.462 | 0.82 | −0.043 | 104,962 |
| `up` | GAF+MTF CNN, VIX + MAG7 (6 ch) | 0.508 | 0.484 | 0.571 | 0.404 | 0.93 | −0.029 | 94,594 |
| `up` | logistic regression | 0.508 | 0.501 | 0.565 | 0.471 | 0.82 | −0.034 | – |
| `vol_high` | GAF CNN | 0.559 | 0.544 | 0.548 | 0.539 | 0.37 | +0.034 | 96,898 |
| `vol_high` | MTF CNN | 0.544 | 0.506 | 0.504 | 0.501 | 0.58 | −0.010 | 96,898 |
| `vol_high` | RP CNN | 0.577 | 0.555 | 0.556 | 0.555 | 0.46 | +0.042 | 96,898 |
| `vol_high` | GAF+MTF CNN (42 ch) | 0.604 | 0.585 | 0.587 | 0.585 | 0.44 | +0.073 | 104,962 |
| `vol_high` | logistic regression, all 14 series | 0.672 | 0.645 | 0.646 | 0.645 | 0.44 | +0.132 | – |
| `vol_high` | logistic regression, VIX + MAG7 only | **0.742** | **0.697** | **0.699** | **0.697** | 0.44 | **+0.185** | – |
| `vol_high` | HAR | 0.742 | 0.688 | 0.689 | 0.688 | 0.46 | +0.175 | – |

The `up_deadzone` and `triple_barrier` rows are in `results.csv`; no model beats the constant guess on either.
Not run (stopped early): the VIX + MAG7 CNN for every label except `up`, and every new encoding on returns inputs
except MTF / `up`.

- **Direction:** no encoding beats the constant guess on any direction label.
- **Volatility:** GAF+MTF is the best image model (+7.3 points over the constant). It still trails logistic regression
  on VIX and the Mag 7 index alone by 11 points.

**v1 walk-forward** (`v1_accuracy_walkforward/`): the original tables, in their own format. The image models
(`idea1_cnn`, `idea2_tokens`) do not beat always-up on direction.

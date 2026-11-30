# Methods: experiments after the original ablation study

Everything here is produced by `experiments/share_for_slides.py`. There are three groups of experiments:

1. **New encodings under the original ablation setup** (`new_encodings/`). These are run for this folder and are
   the like-for-like comparison with the original GASF / GADF / GASF+GADF results.
2. **Idea 1 / idea 2 small models** (`ideas_small_models/`), copied from `results/ideas/20261114_121217/`.
3. **Walk-forward benchmarks** on the v1 data (`v1_accuracy_walkforward/`) and the rebuilt v2 dataset
   (`v2_walkforward/`). These use a different protocol and are not directly comparable with group 1.

## 1. New encodings under the original ablation setup

### Shared setup, identical to the original study

| Item | Value | Same as original study? |
|---|---|---|
| Data | `data/processed/gaf/MAG7_gaf_48d_stride5.npz`: 444 windows of 48 trading days, stride 5 | yes |
| Channels | 14 "macro" series: 7 stock returns, Mag 7 index return, VIX return, TNX change, curve change, DXY return, HYG return, mean MSPR | yes |
| Target | Mag 7 index 5-day return > 0 | yes |
| Split | train 282 (2017-12-06 → 2023-07-11), val 70 (2023-10-04 → 2025-02-20), test 70 (2025-05-16 → 2026-10-01); purge gap of 11 windows between splits | yes, same indices |
| Model | ResNet-34 from scratch, 3×3 stride-1 stem with the number of input channels changed to match the encoding, max-pool kept, 2-class head | yes; only the stem's input channels change |
| Loss | cross-entropy with balanced class weights n / (2·count) from the training split ([1.270, 0.825]) | yes |
| Optimiser | Adam, lr 1e-3, weight decay 1e-4, batch 32 | yes, except the 14 fusion logits (see weighted fusion) |
| Epochs and early stopping | max 15 epochs; patience 4 on validation loss; best-validation weights restored before testing | yes |
| Seeds | 490, 491 | yes |
| Metrics | test AUC, balanced accuracy, accuracy, macro-F1 at threshold 0.5, pred_up_share, best_epoch, params, seconds per epoch; mean ± sample std over the 2 seeds | yes |
| Device | Apple MPS | yes |

The GASF, GADF, GASF+GADF and logistic regression rows are copied unchanged from
`results/ablation/latest_share/runs.csv` (configs `enc_gasf`, `baseline`, `enc_both`, `logreg`). They were not
re-run, so their seconds per epoch were measured in a different session from the new runs.

**Input series for MTF and the recurrence plot.** These use the same scaled series the GAF images are built from:
x = cos(φ), the exact inverse of notebook 02's arccos. That series is the trailing z-score squashed into [−1, 1].

### MTF (`enc_mtf`)

- **Bins:** 8 quantile bins.
- **How the bins are fit:** on the training split only, using all values of all 282 training windows, pooled
  across the 14 channels. Validation and test values are not used. The same 7 interior edges are applied to every
  channel and window: −0.4886, −0.2716, −0.1215, 0.0000, 0.1120, 0.2716, 0.4807.
- **Transition matrix:** estimated separately inside each window and channel. W[a, b] is the share of the window's
  47 consecutive steps from bin a that go to bin b. Rows with no visits are 0.
- **Image:** MTF_ij = W[bin(x_i), bin(x_j)], values in [0, 1]. The image is 48 × 48, with no pooling or PAA.
- **Input shape:** 14 × 48 × 48 (one MTF per series).

### Weighted GASF + GADF fusion

Before this folder, the only GASF + GADF fusion in the project was idea 1's merged image
M = (GASF + GADF)/2: a fixed equal weighting used with the small CNN (`ideas_small_models/`, config
`idea1_merged`). No learned-weight fusion model existed, so it was built and run here. Both variants were run
under the ablation setup.

**Fixed (`enc_fused_fixed`).** X_c = 0.5·GASF_c + 0.5·GADF_c for each of the 14 series. w = 0.5 is fixed, not
learned. The fusion is done in preprocessing, before the model. Input shape 14 × 48 × 48.

**Learned (`enc_fused_learned`).**

- **Formula:** X_c = w_c·GASF_c + (1 − w_c)·GADF_c with w_c = sigmoid(a_c). There is one learned scalar per series,
  14 in total, shared across all pixels.
- **Initialisation:** a_c = 0, so every w_c starts at 0.5. The model therefore starts as the fixed fusion.
- **Where the fusion happens:** in the model, as a layer in front of the ResNet-34 stem. The model receives the
  28 × 48 × 48 stack [GASF (14), GADF (14)], fuses it to 14 × 48 × 48, then passes that to the ResNet (stem with 14
  input channels).
- **Training difference from the original study:** the 14 fusion logits use lr 0.05 with no weight decay. Everything
  else uses the study's lr 1e-3 and weight decay 1e-4. With lr 1e-3, runs stop after about 50 optimiser steps, so
  the logits could move only about ±0.05 and w would stay within about 0.49–0.51.
- **Reported weights:** taken from the best-validation epoch, the weights actually used on the test set. Full
  values are in `new_encodings/fusion_weights.csv`, and `new_encodings/histories.csv` has them per epoch.

Final w_c (weight on GASF; the weight on GADF is 1 − w_c):

| Series | seed 490 | seed 491 |
|---|---|---|
| AAPL_return | 0.614 | 0.486 |
| MSFT_return | 0.489 | 0.559 |
| AMZN_return | 0.402 | 0.472 |
| GOOGL_return | 0.414 | 0.591 |
| META_return | 0.570 | 0.444 |
| NVDA_return | 0.479 | 0.384 |
| TSLA_return | 0.545 | 0.377 |
| MAG7_return | 0.513 | 0.552 |
| VIX_return | 0.618 | 0.435 |
| TNX_change | 0.458 | 0.450 |
| CURVE_change | 0.427 | 0.435 |
| DXY_return | 0.382 | 0.538 |
| HYG_return | 0.379 | 0.492 |
| MAG7_mean_mspr | 0.491 | 0.497 |
| **Mean (range)** | **0.484 (0.379–0.618)** | **0.480 (0.377–0.591)** |

The two seeds disagree on which way most series lean. For example, VIX is 0.618 with seed 490 and 0.435 with seed
491, and TSLA is 0.545 against 0.377. The learned weights show no consistent preference for GASF or GADF.

### GAF + MTF stacking (`enc_gaf_mtf`)

- **Stacked channels:** [GASF₁ … GASF₁₄, GADF₁ … GADF₁₄, MTF₁ … MTF₁₄]. This is all 14 series in each encoding, in
  that order. The MTF is the same as in `enc_mtf`, with bins fit on the training split.
- **Input shape:** 42 × 48 × 48. The ResNet-34 stem takes 42 input channels.

### Recurrence plot (`enc_rp`, extra)

RP_ij = 1 − |x_i − x_j|, with no threshold. Values are in [−1, 1] and the input shape is 14 × 48 × 48. It was
included because it was also tried in the v2 benchmarks.

### Parameter counts

These are ResNet-34 counts, which change only through the stem's input channels:

| Input | Params |
|---|---|
| 14 channels | 21,284,354 |
| 14 channels + 14 fusion logits | 21,284,368 |
| 28 channels | 21,292,418 |
| 42 channels | 21,300,482 |

## 2. Idea 1 / idea 2 small models (`ideas_small_models/`)

These are copied from the run on 2026-11-14 (`config.json` in that folder).

- **Models:**
  - `idea1_merged`: a small CNN (3 conv blocks, 96,898 params) on M = (GASF + GADF)/2. This is the fixed w = 0.5
    fusion.
  - `idea2_tokens`: a shared per-series encoder with tokens (58,034 params).
  - Reference models: `resnet34_gadf`, `small_cnn_both` and `logreg`.
- **Data:** the same 14 channels and target. The `stride5` pool is the ablation's 282 / 70 windows; `stride1` uses
  a window every trading day over the same dates (1,413 / 353).
- **Test sets:** `test70` is the ablation's 70 test windows and `test350` is the 349 stride-1 windows over the same
  period (2025-03-11 → 2026-10-13), as described in that run's `SUMMARY.md`.
- **Logistic regression params:** recorded as 0 in that run's `runs.csv`, which is a logging gap, not a real count.
- **Seeds:** 490, 491, 492 (three seeds; the original study used two).
- **Training:** max 15 epochs and patience 4 on validation loss, as in the original study.
- **Not recorded:** seconds per epoch.

## 3. Walk-forward benchmarks (different protocol)

**v2 (`v2_walkforward/`).** This uses the rebuilt dataset (`docs/data_pipeline.md`).

- **Data:** 2,158 daily windows, robust-scaled.
- **Inputs:** three representations (returns, fracdiff, vol).
- **Labels:** four (`up`, `up_deadzone`, `triple_barrier`, `vol_high`).
- **Evaluation:** 15 expanding walk-forward folds with 6-month test blocks from July 2019.
- **Model:** the idea-1 small CNN, not ResNet-34. Its input channels change with the encoding: 14 for GAF, MTF and
  RP; 42 for GAF + MTF (`cnn_gaf3`); 6 for VIX + MAG7 only (`cnn_gaf3_vm`).
- **MTF bins:** 8, fit on data before the first test block.
- **Training:** uniqueness-weighted loss, max 15 epochs, patience 4.
- **Seeds:** 3, with predicted probabilities averaged before scoring. Per-seed metrics, best_epoch and seconds per
  epoch were not saved, so they cannot be reported.
- **Metrics:** recomputed from the saved predictions with the metrics above (`results.csv`).
- **Not run:** the returns-input runs of the new encodings were stopped before completion. Only `cnn_mtf` / `up` /
  `returns` exists.

**v1 (`v1_accuracy_walkforward/`).** Tables copied from `results/accuracy/`: walk-forward on the original
stride-5 data with block-bootstrap intervals. See `experiments/accuracy/ACCURACY_EXPERIMENTS.md`.

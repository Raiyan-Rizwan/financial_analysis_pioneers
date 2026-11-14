# Market Vision ablation study

## Overview

- **Target:** 5-day direction of the equal-weight Mag 7 index, not AAPL as in notebook 03. The question is whether *the market* goes up, and the study feeds all 8–14 market-wide channels into one model; the index is the target that matches those inputs (notebook 03 pairs AAPL with AAPL's own channel only).
- **Share of windows labelled up (index, return > 0):** train 60.6% (n=282, 2017-12-06 → 2023-07-11), val 58.6% (n=70, 2023-10-04 → 2025-02-20), test 64.3% (n=70, 2025-05-16 → 2026-10-01); purge gap 11 windows between splits.
- **Logistic regression (G) vs the 15 image-model configs (ResNet-34, small CNN, Vision-LSTM):** on mean test AUC it beats every image-model config (0.620 vs best image model vil_gadf_micro 0.570); on mean balanced accuracy it beats every image-model config (0.593 vs best vil_both_macro 0.558). Logistic regression is deterministic, so its two seeds are identical (std 0).
- **Collapsed runs:** 6 of 32 runs predicted a single class for every test window (details in section 3).

Setup: test split 70 windows (2025-05-16 → 2026-10-01). Seeds [490, 491]; values are mean ± std across seeds. Device mps; total runtime 26.3 min.

Noise level: standard error of accuracy, SE = sqrt(p(1−p)/n_test) with p = the reference config's mean accuracy. A difference is called "within noise" when |Δaccuracy| ≤ SE. Caveat: the test split is 64% up, so accuracy largely tracks how often a model predicts up (always-up scores the highest accuracy here). An accuracy gain that exceeds noise with little change in balanced accuracy or AUC is a threshold shift, not better ranking; read Δbal.acc and ΔAUC alongside it.

## 1. Results by ablation

### A. Encoding (macro channels)

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| enc_gasf | 0.536 ± 0.091 | 0.474 ± 0.051 | 0.479 ± 0.058 | 0.446 ± 0.065 | 0.693 ± 0.131 | 3.5 ± 0.7 |
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| enc_both | 0.629 ± 0.020 | 0.484 ± 0.131 | 0.538 ± 0.053 | 0.561 ± 0.021 | 0.829 ± 0.242 | 4.5 ± 4.9 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### B. Channel set (GADF)

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| ch_micro | 0.586 ± 0.020 | 0.539 ± 0.004 | 0.540 ± 0.003 | 0.546 ± 0.019 | 0.671 ± 0.081 | 5.5 ± 3.5 |
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### C. Class weight

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| cw_none | 0.629 ± 0.000 | 0.447 ± 0.038 | 0.507 ± 0.013 | 0.466 ± 0.038 | 0.929 ± 0.040 | 1.5 ± 0.7 |
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| cw_down2 | 0.379 ± 0.030 | 0.322 ± 0.084 | 0.494 ± 0.008 | 0.454 ± 0.013 | 0.093 ± 0.131 | 2.0 ± 1.4 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### D. Channel set × encoding

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| micro_gasf | 0.579 ± 0.091 | 0.470 ± 0.048 | 0.490 ± 0.064 | 0.481 ± 0.020 | 0.807 ± 0.111 | 5.0 ± 1.4 |
| enc_gasf | 0.536 ± 0.091 | 0.474 ± 0.051 | 0.479 ± 0.058 | 0.446 ± 0.065 | 0.693 ± 0.131 | 3.5 ± 0.7 |
| ch_micro | 0.586 ± 0.020 | 0.539 ± 0.004 | 0.540 ± 0.003 | 0.546 ± 0.019 | 0.671 ± 0.081 | 5.5 ± 3.5 |
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| micro_both | 0.593 ± 0.071 | 0.416 ± 0.034 | 0.479 ± 0.030 | 0.453 ± 0.018 | 0.893 ± 0.152 | 3.5 ± 2.1 |
| enc_both | 0.629 ± 0.020 | 0.484 ± 0.131 | 0.538 ± 0.053 | 0.561 ± 0.021 | 0.829 ± 0.242 | 4.5 ± 4.9 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### E. Model capacity

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| small_cnn | 0.371 ± 0.061 | 0.349 ± 0.088 | 0.453 ± 0.028 | 0.471 ± 0.062 | 0.200 ± 0.121 | 4.0 ± 0.0 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### F. Label definition

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| label_median | 0.457 ± 0.000 | 0.383 ± 0.099 | 0.484 ± 0.023 | 0.430 ± 0.033 | 0.814 ± 0.263 | 2.0 ± 1.4 |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |
| *always up (median label)* | 0.457 | 0.314 | 0.500 | 0.500 | 1.000 | – |

### G. Non-image baseline

| config | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|
| **baseline** | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| logreg | 0.614 ± 0.000 | 0.590 ± 0.000 | 0.593 ± 0.000 | 0.620 ± 0.000 | 0.600 ± 0.000 | – |
| *always up* | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

### H. Vision-LSTM vs ResNet-34

| config | model | params | s/epoch | accuracy | macro_f1 | balanced_accuracy | roc_auc | pred_up_share | best_epoch |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** | ResNet-34 | 21,284,354 | 3.8 | 0.486 ± 0.182 | 0.364 ± 0.143 | 0.502 ± 0.003 | 0.459 ± 0.003 | 0.443 ± 0.626 | 1.5 ± 0.7 |
| vil_gadf_macro | Vision-LSTM (rowwise) | 1,397,986 | 15.2 | 0.500 ± 0.081 | 0.432 ± 0.002 | 0.451 ± 0.013 | 0.440 ± 0.004 | 0.657 ± 0.242 | 1.0 ± 0.0 |
| vil_diag_gadf_macro | Vision-LSTM (diagonal) | 1,397,986 | 13.7 | 0.586 ± 0.081 | 0.514 ± 0.014 | 0.540 ± 0.006 | 0.491 ± 0.003 | 0.671 ± 0.303 | 1.0 ± 0.0 |
| enc_both | ResNet-34 | 21,292,418 | 3.8 | 0.629 ± 0.020 | 0.484 ± 0.131 | 0.538 ± 0.053 | 0.561 ± 0.021 | 0.829 ± 0.242 | 4.5 ± 4.9 |
| vil_both_macro | Vision-LSTM (rowwise) | 1,426,658 | 16.1 | 0.471 ± 0.162 | 0.423 ± 0.227 | 0.558 ± 0.082 | 0.558 ± 0.033 | 0.214 ± 0.303 | 8.5 ± 4.9 |
| vil_diag_both_macro | Vision-LSTM (diagonal) | 1,426,658 | 12.9 | 0.450 ± 0.111 | 0.402 ± 0.162 | 0.519 ± 0.011 | 0.558 ± 0.011 | 0.264 ± 0.354 | 8.0 ± 7.1 |
| ch_micro | ResNet-34 | 21,280,898 | 3.4 | 0.586 ± 0.020 | 0.539 ± 0.004 | 0.540 ± 0.003 | 0.546 ± 0.019 | 0.671 ± 0.081 | 5.5 ± 3.5 |
| vil_gadf_micro | Vision-LSTM (rowwise) | 1,385,698 | 11.8 | 0.614 ± 0.081 | 0.525 ± 0.035 | 0.558 ± 0.013 | 0.570 ± 0.032 | 0.714 ± 0.323 | 1.0 ± 0.0 |
| *always up* | – | – | – | 0.643 | 0.391 | 0.500 | 0.500 | 1.000 | – |

params = trainable parameters; s/epoch = run wall time ÷ epochs run (includes model setup and test inference; device mps). Vision-LSTM: official VisionLSTM2, dim 128, 6 block pairs (= 12 mLSTM blocks, alternating scan direction), 4×4 patches → 144 tokens, mean-pooled, linear head. "diagonal" reorders only the mLSTM scan along anti-diagonals (i + j constant); the blocks' 2D convolution still sees the real patch grid.

## 2. Takeaways (effect vs noise)

- **A. Encoding (macro channels):** enc_gasf vs baseline: Δacc +0.050 (within noise, SE 0.060), Δbal.acc -0.023, ΔAUC -0.013; enc_both vs baseline: Δacc +0.143 (exceeds noise, better, SE 0.060), Δbal.acc +0.036, ΔAUC +0.102.
- **B. Channel set (GADF):** ch_micro vs baseline: Δacc +0.100 (exceeds noise, better, SE 0.060), Δbal.acc +0.038, ΔAUC +0.087.
- **C. Class weight:** cw_none vs baseline: Δacc +0.143 (exceeds noise, better, SE 0.060), Δbal.acc +0.004, ΔAUC +0.007; cw_down2 vs baseline: Δacc -0.107 (exceeds noise, worse, SE 0.060), Δbal.acc -0.008, ΔAUC -0.005.
- **D. Channel set × encoding:** micro_gasf vs enc_gasf: Δacc +0.043 (within noise, SE 0.060), Δbal.acc +0.011, ΔAUC +0.035; ch_micro vs baseline: Δacc +0.100 (exceeds noise, better, SE 0.060), Δbal.acc +0.038, ΔAUC +0.087; micro_both vs enc_both: Δacc -0.036 (within noise, SE 0.058), Δbal.acc -0.059, ΔAUC -0.108.
- **E. Model capacity:** small_cnn vs baseline: Δacc -0.114 (exceeds noise, worse, SE 0.060), Δbal.acc -0.049, ΔAUC +0.012.
- **F. Label definition:** label_median vs baseline: Δacc -0.029 (within noise, SE 0.060), Δbal.acc -0.018, ΔAUC -0.029.
- **G. Non-image baseline:** logreg vs baseline: Δacc +0.129 (exceeds noise, better, SE 0.060), Δbal.acc +0.091, ΔAUC +0.161.
- **H. Vision-LSTM vs ResNet-34:** vil_gadf_macro vs baseline: Δacc +0.014 (within noise, SE 0.060), Δbal.acc -0.051, ΔAUC -0.020; vil_both_macro vs enc_both: Δacc -0.157 (exceeds noise, worse, SE 0.058), Δbal.acc +0.020, ΔAUC -0.004; vil_gadf_micro vs ch_micro: Δacc +0.029 (within noise, SE 0.059), Δbal.acc +0.018, ΔAUC +0.024; vil_diag_gadf_macro vs vil_gadf_macro: Δacc +0.086 (exceeds noise, better, SE 0.060), Δbal.acc +0.089, ΔAUC +0.051; vil_diag_both_macro vs vil_both_macro: Δacc -0.021 (within noise, SE 0.060), Δbal.acc -0.039, ΔAUC +0.000.

## 3. Collapsed runs (all test predictions in one class)

- baseline, seed 490: pred_up_share = 0 (always predicts down)
- enc_both, seed 491: pred_up_share = 1 (always predicts up)
- cw_down2, seed 490: pred_up_share = 0 (always predicts down)
- micro_both, seed 490: pred_up_share = 1 (always predicts up)
- label_median, seed 491: pred_up_share = 1 (always predicts up)
- vil_both_macro, seed 490: pred_up_share = 0 (always predicts down)
- Near-collapse: cw_none, seed 490: pred_up_share = 0.900
- Near-collapse: cw_none, seed 491: pred_up_share = 0.957
- Near-collapse: vil_diag_both_macro, seed 490: pred_up_share = 0.014
- Near-collapse: vil_gadf_micro, seed 491: pred_up_share = 0.943

## 4. Key findings

- **Nothing beats "always up" (0.643 accuracy), and the ResNet-34 baseline is at chance.** 0 of 15 configs on the >0 label beat always-up by more than one SE (±0.060; closest: enc_both at 0.629). The baseline has balanced accuracy 0.502 and AUC 0.459.
- **5 of 15 image-model configs rank above chance (AUC > 0.5) on both seeds**: enc_both (0.561), ch_micro (0.546), vil_both_macro (0.558), vil_diag_both_macro (0.558), vil_gadf_micro (0.570). Small margins on 70 windows and 2 seeds: leads to re-test, not results.
- **A linear model on the raw 48-day series beats every image model** on AUC (0.620 vs best 0.570) and balanced accuracy (0.593 vs best 0.558); its accuracy 0.614 is still below always-up.
- **Vision-LSTM performs about the same as ResNet-34** on matching inputs (ΔAUC -0.020, -0.004, +0.024; largest |ΔAUC| 0.024) with 15× fewer parameters, but is 3.8× slower per epoch on mps. Diagonal scan vs rowwise: vil_diag_gadf_macro ΔAUC +0.051 (AUC 0.491); vil_diag_both_macro ΔAUC +0.000 (AUC 0.558).
- **Class weighting only moves the threshold:** predicted-up share 0.93 → 0.44 → 0.09 (none → balanced → down×2) while AUC stays 0.47/0.46/0.45 and balanced accuracy ≈ 0.50.
- **Image models overfit almost immediately and are unstable:** median best epoch 3 of 15, 6 of 32 runs collapsed to one class, and the mean seed-to-seed std of accuracy (0.072) is about the size of the sampling SE.

## Figures

- `figures/ablation_bars.png`
- `figures/encoding_compare.png`
- `figures/class_weight_compare.png`
- `figures/curves_baseline.png`
- `figures/example_inputs.png`
- `figures/resnet_vs_vil.png`

# Ideas 1 and 2: results

Target: 5-day direction of the equal-weight Mag 7 index. Seeds [490, 491, 492]; mean ± std across seeds. Runtime 6.5 min.

- **stride5 pool:** 282 train / 70 val windows (the ablation's data).
- **stride1 pool:** 1413 train / 353 val windows, same dates, a new window every trading day.
- **Test:** 349 stride-1 windows, 2025-03-11 → 2026-10-13, 61.0% up. `test70` is the ablation's 70-window subset. Overlapping windows mean the 350 are not independent: there are only about 70 non-overlapping 5-day periods, so treat differences under ~0.05 AUC as noise.

## test350

| config | pool | params | AUC | balanced acc | accuracy | pred up share | best epoch |
|---|---|---|---|---|---|---|---|
| logreg | stride5 | — | 0.546 ± 0.000 | 0.533 ± 0.000 | 0.550 ± 0.000 | 0.58 | — |
| logreg | stride1 | — | 0.538 ± 0.000 | 0.509 ± 0.000 | 0.524 ± 0.000 | 0.57 | — |
| resnet34_gadf | stride5 | 21,284,354 | 0.471 ± 0.015 | 0.489 ± 0.019 | 0.473 ± 0.120 | 0.43 | 2.3 |
| resnet34_gadf | stride1 | 21,284,354 | 0.544 ± 0.094 | 0.540 ± 0.056 | 0.562 ± 0.080 | 0.61 | 1.0 |
| small_cnn_both | stride5 | 100,930 | 0.484 ± 0.043 | 0.521 ± 0.018 | 0.487 ± 0.087 | 0.35 | 3.3 |
| small_cnn_both | stride1 | 100,930 | 0.498 ± 0.049 | 0.479 ± 0.044 | 0.485 ± 0.049 | 0.52 | 1.7 |
| idea1_merged | stride5 | 96,898 | 0.458 ± 0.041 | 0.486 ± 0.012 | 0.551 ± 0.055 | 0.79 | 3.0 |
| idea1_merged | stride1 | 96,898 | 0.501 ± 0.042 | 0.502 ± 0.060 | 0.454 ± 0.064 | 0.28 | 1.3 |
| idea2_tokens | stride5 | 58,034 | 0.519 ± 0.041 | 0.508 ± 0.027 | 0.569 ± 0.029 | 0.78 | 5.0 |
| idea2_tokens | stride1 | 58,034 | 0.500 ± 0.042 | 0.466 ± 0.028 | 0.471 ± 0.026 | 0.52 | 3.0 |
| *always up* | — | — | 0.500 | 0.500 | 0.610 | 1.00 | — |

## test70

| config | pool | params | AUC | balanced acc | accuracy | pred up share | best epoch |
|---|---|---|---|---|---|---|---|
| logreg | stride5 | — | 0.620 ± 0.000 | 0.593 ± 0.000 | 0.614 ± 0.000 | 0.60 | — |
| logreg | stride1 | — | 0.560 ± 0.000 | 0.533 ± 0.000 | 0.571 ± 0.000 | 0.64 | — |
| resnet34_gadf | stride5 | 21,284,354 | 0.419 ± 0.019 | 0.487 ± 0.023 | 0.462 ± 0.157 | 0.41 | 2.3 |
| resnet34_gadf | stride1 | 21,284,354 | 0.533 ± 0.120 | 0.541 ± 0.086 | 0.567 ± 0.108 | 0.60 | 1.0 |
| small_cnn_both | stride5 | 100,930 | 0.471 ± 0.031 | 0.507 ± 0.043 | 0.462 ± 0.115 | 0.34 | 3.3 |
| small_cnn_both | stride1 | 100,930 | 0.472 ± 0.066 | 0.464 ± 0.059 | 0.471 ± 0.065 | 0.51 | 1.7 |
| idea1_merged | stride5 | 96,898 | 0.484 ± 0.058 | 0.500 ± 0.000 | 0.586 ± 0.057 | 0.80 | 3.0 |
| idea1_merged | stride1 | 96,898 | 0.487 ± 0.044 | 0.490 ± 0.084 | 0.424 ± 0.086 | 0.27 | 1.3 |
| idea2_tokens | stride5 | 58,034 | 0.513 ± 0.033 | 0.489 ± 0.008 | 0.571 ± 0.052 | 0.79 | 5.0 |
| idea2_tokens | stride1 | 58,034 | 0.508 ± 0.036 | 0.437 ± 0.036 | 0.448 ± 0.030 | 0.52 | 3.0 |
| *always up* | — | — | 0.500 | 0.500 | 0.643 | 1.00 | — |

## Seed-averaged AUC with 95% block-bootstrap CI (test350, blocks of 10 windows)

| config | stride5 | stride1 |
|---|---|---|
| logreg | 0.546 [0.493, 0.606] | 0.538 [0.459, 0.632] |
| resnet34_gadf | 0.439 [0.347, 0.520] | 0.538 [0.429, 0.641] |
| small_cnn_both | 0.511 [0.425, 0.608] | 0.498 [0.381, 0.622] |
| idea1_merged | 0.466 [0.369, 0.566] | 0.508 [0.401, 0.610] |
| idea2_tokens | 0.529 [0.443, 0.626] | 0.504 [0.410, 0.604] |

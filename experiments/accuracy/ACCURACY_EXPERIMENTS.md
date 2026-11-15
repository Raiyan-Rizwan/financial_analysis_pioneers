# Accuracy experiments

**Goal:** improve the accuracy of predicting whether the equal-weight Mag 7 index is up 5 trading days after a
48-day window.

**Result in one line:** across 24 methods plus an ensemble, over 1,780 out-of-sample trading days (Jul 2019 – Oct 2026), **no method
beat "always predict up" (60.1%)**. That includes the GAF image models (ideas 1 and 2), logistic regression,
gradient boosting, pooled-stock models, threshold tuning, regime-relative features and ensembles. The best methods
tie the base rate; most fall below it.

This file records every change, formula, architecture, result and observation, in the order they were tried.

---

## 1. Data and encodings

### 1.1 Inputs (unchanged from notebook 02)

14 daily series $f_t$: returns of the 7 stocks and the Mag 7 index, VIX return, 10-year yield change, yield-curve
change, dollar index return, high-yield bond (HYG) return, and mean insider sentiment (MSPR, lagged one month).

Each series is scaled with a trailing one-year z-score squashed into $(-1, 1)$:

$$z_t = \frac{f_t - \mu_t^{(252)}}{\sigma_t^{(252)}}, \qquad x_t = \tanh\!\left(\frac{z_t}{2}\right)$$

where $\mu^{(252)}, \sigma^{(252)}$ are the mean and standard deviation of the previous 252 sessions (min. 126).

### 1.2 Label

For a window ending on day $t$ with index level $P_t$ and horizon $h$ (5 days; 20 in §5.4):

$$y_t = \mathbb{1}\!\left[\frac{P_{t+h}}{P_t} - 1 > 0\right]$$

### 1.3 Gramian Angular Fields

Each scaled value becomes a polar angle $\phi_i = \arccos(x_i) \in [0, \pi]$, $i = 1..48$:

$$\text{GASF}_{ij} = \cos(\phi_i + \phi_j), \qquad \text{GADF}_{ij} = \sin(\phi_i - \phi_j)$$

### 1.4 Change: merged GAF image (idea 1)

One image per series instead of two:

$$M_{ij} = \tfrac{1}{2}\left(\text{GASF}_{ij} + \text{GADF}_{ij}\right)
         = \cos\!\left(\phi_i - \tfrac{\pi}{4}\right)\cos\!\left(\phi_j + \tfrac{\pi}{4}\right)$$

The second form follows from the sum-to-product identity. Nothing is lost, because GASF is symmetric and GADF is
antisymmetric:

$$\text{GASF} = M + M^\top, \qquad \text{GADF} = M - M^\top$$

(checked numerically in `architectures/models.py`, max error $4\times10^{-7}$). $M$ is an outer product of two
48-vectors (rank 1), so the image holds no information beyond the 1-D series it was built from.

### 1.5 Change: larger data pool (stride 1)

Notebook 02 starts a window every 5 trading days (444 windows). The experiments here start one every trading day
(2,219 windows, Dec 2017 → Oct 2026), with the same features and scaling. The stride-5 rebuild matches the saved
`.npz` exactly (max angle difference 0). Consecutive windows share 47 of 48 days, so they add far less new
information than the count suggests.

### 1.6 Change: engineered features (for non-image models)

All are computed only from data up to the window's last day $t$. $P$ is a price level, $r$ a daily return.

| Feature | Formula |
|---|---|
| $k$-day return, $k \in \{5, 20, 60\}$ | $P_t / P_{t-k} - 1$ |
| 20-day volatility | $\text{std}(r_{t-19..t})$ |
| Moving-average gap, $n \in \{50, 200\}$ | $P_t / \text{MA}_n(P)_t - 1$ |
| VIX vs. its average | $\ln\left(\text{VIX}_t / \text{MA}_{20}(\text{VIX})_t\right)$ |
| VIX 5-day change | $\text{VIX}_t - \text{VIX}_{t-5}$ |
| Rates | 10-year level, curve level (10y − 3m), and their 20-day changes |
| Dollar, credit | DXY 20-day return; HYG 5- and 20-day returns |
| Breadth | $\frac{1}{7}\sum_s \mathbb{1}[P^s_t > \text{MA}_{50}(P^s)_t]$ |
| Dispersion | cross-sectional std of the 7 stocks' 20-day returns |
| Insider sentiment | MSPR level |

- **Market set (19 features):** the six price features of the Mag 7 index plus the 13 macro/breadth features.
- **Full set (61 features):** the market set plus the six price features for each of the 7 stocks.
- **Small set (4 features):** `mag7_ma200gap`, `mag7_ret60`, `mag7_vol20`, `vix_vs_20d`.
- **Regime-relative versions (§5.3):** each feature is z-scored against its own trailing 252 days, using the same
  formula as §1.1, and clipped to $[-4, 4]$.

---

## 2. Evaluation protocol

### 2.1 Why it changed

The ablation and the first round here tested on one 70-window period (May 2025 – Oct 2026). Every confidence
interval included chance, and the base rate swings from 41% to 78% up depending on the period. One period cannot
separate methods.

### 2.2 Walk-forward

There are 15 expanding-window folds. Each tests a 6-month block, starting Jul 2019 (the last block is partial).

```
|------------- train -------------| purge |-- val (126) --| purge |-- test (6 months) --|
```

- **Test:** every window starting in the 6-month block.
- **Val:** the last 126 windows whose label is known before the test block starts. Used for hyper-parameter
  selection and CNN early stopping.
- **Train:** every window whose label is known before the first val window starts.
- **Purge:** asserted in code as $\text{target\_date}(\text{last train}) < \text{start}(\text{first val})$, and the
  same for val → test, so no label overlaps the next block.
- sklearn models are refit on train + val after selection. CNNs are trained on train only.

The 15 test blocks pool to 1,780 windows, 60.1% up.

### 2.3 Metrics

- **Accuracy** at a 0.5 threshold, and **Δ vs always-up**: accuracy minus the share of up windows.
- **Balanced accuracy** $= \tfrac{1}{2}(\text{TPR} + \text{TNR})$. Always-up scores 0.5.
- **AUC**, pooled over all test windows.
- **Within-fold AUC**: the mean of the per-fold AUCs. This removes the effect of base rates shifting between
  periods and measures ranking skill inside a period.
- **Folds beating always-up**, out of 15.
- **95% CIs** from a moving-block bootstrap: 2,000 resamples of contiguous blocks of $2h$ windows (10 for the
  5-day label), because neighbouring windows have overlapping labels.

---

## 3. Architectures tested

| Model | Input | Trainable params | Details |
|---|---|---|---|
| ResNet-34 (previous baseline) | GADF, 14 × 48 × 48 | 21,284,354 | torchvision ResNet-34, random init, 3×3 stride-1 stem |
| Small CNN (control) | GASF + GADF, 28 × 48 × 48 | 100,930 | 3 × [conv3×3 → BN → ReLU → maxpool2] (32, 64, 128) → global avg pool → dropout 0.3 → linear |
| **Idea 1: `MergedSmallCNN`** | $M$, 14 × 48 × 48 | 96,898 | Same as the small CNN, with 14 input channels |
| **Idea 2: `SeriesTokenNet`** | $M$, 14 × 48 × 48 | 58,034 | See below |
| Logistic regression | raw window (672) or feature sets | — | StandardScaler + L2 logistic, $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1\}$ chosen by val log-loss |
| Gradient boosting | feature sets | — | sklearn `HistGradientBoosting`, depth ∈ {2, 3}, iterations ∈ {50, 150, 300}, lr 0.05, min leaf 40, L2 1.0; chosen by val log-loss |
| Pooled-stock | 32 features per (window, stock) | — | One row per stock: own 6 + market 19 + stock one-hot 7; label = that stock up. Index prediction $\hat p = \frac{1}{7}\sum_s \hat p_s$ |

**Idea 2: `SeriesTokenNet`.** No frame ever mixes two series:

```
M (B, 14, 48, 48)
  └─ each series separately → shared TinyEncoder: 3 × [conv3×3 → BN → ReLU → maxpool2] (16, 32, 64) → GAP → 64-d
     → 14 tokens × 64  + learned series embedding (14 × 64)
     → 1 Transformer encoder layer (4 heads, FFN 128, dropout 0.2)
     → mean over tokens → LayerNorm → dropout 0.3 → linear → 2 logits
```

**CNN training.** Adam (lr $10^{-3}$, weight decay $10^{-4}$), batch 32, up to 15 epochs, early stopping on val
cross-entropy with patience 4, unweighted loss (accuracy is the goal). Three seeds; their probabilities are
averaged. `idea2_tokens_reg` uses lr $3\times10^{-4}$, weight decay $10^{-2}$ and Gaussian noise
($\sigma = 0.05$) on the input images.

Diagrams of these and four more ideas: `architectures/index.html`.

---

## 4. Round 1: ideas 1 and 2 on a single split

Script `architectures/run_ideas.py`; results in `results/ideas/20261114_121217/`. Same 70-window test period as
the ablation, plus its 349-window stride-1 superset. Seed-averaged AUC on 349 windows, with 95% CI:

| Model | Stride 5 (282 train) | Stride 1 (1,413 train) |
|---|---|---|
| Logistic regression | 0.546 [0.49, 0.61] | 0.538 [0.46, 0.63] |
| ResNet-34, GADF | 0.439 [0.35, 0.52] | 0.538 [0.43, 0.64] |
| Small CNN, GASF + GADF | 0.511 [0.43, 0.61] | 0.498 [0.38, 0.62] |
| Idea 1, merged | 0.466 [0.37, 0.57] | 0.508 [0.40, 0.61] |
| Idea 2, tokens | 0.529 [0.44, 0.63] | 0.504 [0.41, 0.60] |

**Observations**
- Every interval includes 0.5.
- The merged image matches the 28-channel control with half the channels: a fair simplification, but no gain.
- Five times more (overlapping) windows did not help. Most CNNs early-stopped at epoch 1–2.
- Logistic regression's 0.620 AUC in the ablation came from the specific 70 windows. On the 349-window superset of
  the same period it is 0.546.

This motivated the walk-forward protocol in §2.

---

## 5. Walk-forward results (5-day horizon)

Scripts `experiments/accuracy/run.py` (methods) and `report.py` (scoring). Full table:
`results/accuracy/table_h5.md`. Pooled test: 1,780 windows, 60.1% up.

### 5.1 Round 2a: baselines, features, pooling, CNNs

| Method | Accuracy | Δ vs always-up [95% CI] | AUC | Within-fold AUC | Folds won |
|---|---|---|---|---|---|
| always_up | 0.601 | — | 0.500 | 0.500 | — |
| trend200: up iff $P_t > \text{MA}_{200}$ | 0.589 | −0.012 [−0.049, +0.025] | 0.524 | 0.492 | 4/15 |
| momentum20: up iff 20-day return > 0 | 0.562 | −0.039 [−0.084, +0.007] | 0.527 | 0.500 | 3/15 |
| logreg_raw_c1 (ablation setting, C = 1) | 0.517 | −0.084 [−0.133, −0.031] | 0.488 | 0.515 | 6/15 |
| logreg_raw (C tuned) | 0.581 | −0.020 [−0.037, −0.004] | 0.500 | 0.522 | 1/15 |
| logreg_feat (61 features) | 0.571 | −0.030 [−0.049, −0.010] | 0.471 | 0.523 | 0/15 |
| hgb_feat (61 features) | 0.538 | −0.063 [−0.103, −0.025] | 0.480 | 0.493 | 3/15 |
| hgb_market (19 features) | 0.529 | −0.072 [−0.110, −0.037] | 0.444 | 0.441 | 1/15 |
| pooled_logreg (7× labels) | 0.557 | −0.044 [−0.076, −0.008] | 0.488 | 0.534 | 3/15 |
| pooled_hgb | 0.552 | −0.049 [−0.092, −0.010] | 0.483 | 0.446 | 2/15 |
| **idea1_cnn** | 0.535 | −0.066 [−0.108, −0.023] | 0.471 | 0.495 | 2/15 |
| **idea2_tokens** | 0.531 | −0.070 [−0.112, −0.026] | 0.481 | 0.512 | 2/15 |
| **idea2_tokens_reg** | 0.546 | −0.056 [−0.093, −0.015] | 0.480 | 0.498 | 2/15 |

**Observations**
- **Tuning regularization helped logistic regression the most:** 51.7% → 58.1%. A stronger penalty pulls the model
  toward the base rate, and that is the whole gain.
- **Gradient boosting and the market-only model rank backwards** (AUC 0.44–0.48, below chance). Relationships
  learned in earlier years point the other way later on (see §5.3).
- **Pooling the 7 stocks** gave 7× the labels but no accuracy gain. The stocks' 5-day moves are highly correlated,
  so the extra labels are not independent.
- **Both GAF CNNs are about 6–7 points below always-up.** Heavier regularization (`_reg`) recovered 1.5 points.
  Idea 2 is no better than idea 1. GAF images did not help any model in any setting tested.

### 5.2 Round 2b: fewer features, recent data, tuned thresholds

**Changes**
- **Small model:** the 4-feature set from §1.6.
- **Rolling training:** only the last 504 windows (about 2 years) of each fold's training data, in case older data
  is stale.
- **Threshold tuning:** choose the decision threshold $\tau \in \{0\} \cup \{0.30, 0.31, \dots, 0.70\}$ that
  maximizes validation accuracy ($\tau = 0$ means always up), then shift
  $\hat p' = \text{clip}(\hat p - \tau + 0.5,\ 0,\ 1)$. This leaves AUC unchanged.

| Method | Accuracy | Δ vs always-up [95% CI] | AUC | Within-fold AUC | Folds won |
|---|---|---|---|---|---|
| small_lr | 0.601 | +0.000 | 0.475 | 0.445 | 0/15 (predicts up every time) |
| small_lr_roll | 0.598 | −0.003 [−0.017, +0.011] | 0.472 | 0.474 | 1/15 |
| logreg_raw_roll | 0.579 | −0.022 [−0.048, +0.004] | 0.504 | 0.527 | 4/15 |
| hgb_feat_roll | 0.561 | −0.040 [−0.080, −0.003] | 0.470 | 0.545 | 6/15 |
| small_lr_thr | 0.549 | −0.052 [−0.092, −0.010] | 0.511 | 0.416 | 2/15 |
| logreg_raw_thr | 0.574 | −0.028 [−0.061, +0.010] | 0.503 | 0.568 | 1/15 |
| hgb_feat_thr | 0.528 | −0.074 [−0.121, −0.024] | 0.494 | 0.476 | 3/15 |

**Observations**
- **The small model predicted up for every one of the 1,780 test windows.** Validation selection settled on a model whose probabilities never fell below 0.5. This is the honest answer
  from model selection: there was nothing worth betting against the base rate.
- **Threshold tuning hurt every model.** Validation accuracy over 126 overlapping windows is too noisy to tune on.
- **Rolling 2-year training helped gradient boosting** (−6.3 → −4.0 points, 6/15 folds won) but not enough.

### 5.3 Round 3: regime-relative features

**Diagnosis.** Spearman correlation between each feature and the next 5-day index return, within each calendar year:

| Feature | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| mag7_ma200gap | −0.09 | −0.03 | −0.21 | −0.31 | −0.28 | −0.29 | −0.33 | −0.19 | −0.24 |
| mag7_ret20 | −0.09 | −0.05 | −0.05 | −0.10 | −0.14 | −0.17 | −0.19 | +0.04 | −0.00 |
| mag7_vol20 | +0.03 | +0.04 | +0.05 | +0.04 | +0.15 | +0.22 | −0.16 | −0.01 | +0.23 |
| vix_vs_20d | +0.08 | +0.01 | −0.11 | +0.00 | −0.02 | +0.08 | +0.05 | +0.05 | −0.08 |

Up-rate by year: 2018 58%, 2019 66%, 2020 70%, 2021 61%, **2022 41%**, 2023 65%, 2024 63%, 2025 59%, 2026 56%.

- **Within every year, being far above the 200-day average predicts a weaker next week.** This is short-term mean
  reversion, and the sign is consistent from 2018 to 2026.
- **Across years the sign reverses.** 2022 was both below trend and down, so in pooled data "below trend" looks
  bearish. That is why the trend200 rule has positive pooled AUC (0.524) but within-fold AUC below 0.5.
- Models fit on raw feature levels mix the two effects. `small_lr` learned the between-year sign and ranks
  backwards within periods (within-fold AUC 0.445).

**Change:** z-score each market feature against its own trailing year (§1.6), so a model sees "stretched relative
to recent history" instead of the regime level.

**Caveat:** this change was motivated partly by the table above, which includes test years. It is a post-hoc idea,
not a pre-registered one.

| Method | Accuracy | Δ vs always-up [95% CI] | AUC | Within-fold AUC | Folds won |
|---|---|---|---|---|---|
| small_lr_z | 0.590 | −0.011 [−0.024, −0.001] | 0.519 | 0.470 | 0/15 |
| small_lr_z_thr | 0.567 | −0.034 [−0.065, +0.000] | 0.482 | 0.441 | 2/15 |
| logreg_market_z | 0.571 | −0.030 [−0.067, +0.005] | 0.517 | 0.499 | 1/15 |
| hgb_market_z | 0.540 | −0.061 [−0.101, −0.020] | 0.510 | 0.500 | 1/15 |

**Observations**
- Regime-relative features fixed the backwards ranking: pooled AUC rose from 0.44–0.48 to about 0.52.
- Within-fold AUC stayed near 0.5 and accuracy stayed below always-up. The mean-reversion pattern is real in the
  correlations but too weak to flip a 60/40 call.

### 5.4 Ensemble (pre-specified)

`ens_all_learned` is the plain average of all 21 learned methods' probabilities, fixed before looking at the
result. Accuracy 0.572 (Δ −0.029 [−0.054, −0.004]), AUC 0.487, within-fold AUC 0.526, 1/15 folds won. Averaging
weak, uncorrelated-to-truth models does not create signal.

### 5.5 Exploration: 20-day horizon

Same protocol with $h = 20$ (1,765 test windows, 67.6% up). Table: `results/accuracy/table_h20.md`.

| Method | Accuracy | Δ vs always-up [95% CI] | AUC |
|---|---|---|---|
| always_up | 0.676 | — | 0.500 |
| trend200 | 0.670 | −0.006 [−0.073, +0.063] | 0.562 |
| hgb_feat | 0.641 | −0.035 [−0.105, +0.032] | 0.535 |
| small_lr | 0.633 | −0.042 [−0.105, +0.000] | 0.457 |
| logreg_feat | 0.629 | −0.046 [−0.118, +0.017] | 0.478 |
| pooled_logreg | 0.629 | −0.046 [−0.100, +0.022] | 0.552 |
| momentum20 | 0.628 | −0.048 [−0.124, +0.036] | 0.575 |
| logreg_raw | 0.623 | −0.053 [−0.091, −0.015] | 0.461 |
| small_lr_roll | 0.596 | −0.080 [−0.151, −0.025] | 0.457 |

**Observations**
- The base rate rises to 67.6%, and nothing beats it.
- The trend rules rank best (momentum20 AUC 0.575, trend200 0.562), but the intervals are wide: only about 88
  non-overlapping 20-day periods are in the test.

---

## 6. Round 4: a predictable target (volatility)

### 6.1 Targets

With $r$ the index's daily returns, $\widehat{\sigma}^{\text{past}}_t = \text{std}(r_{t-4..t})$ and
$\widehat{\sigma}^{\text{fut}}_t = \text{std}(r_{t+1..t+5})$:

| Target | Label $y_t = 1$ when | Test base rate |
|---|---|---|
| `vol_up` | $\widehat{\sigma}^{\text{fut}}_t > \widehat{\sigma}^{\text{past}}_t$ | 51.5% |
| `vol_high` | $\widehat{\sigma}^{\text{fut}}_t > \text{median}\big(\widehat{\sigma}^{\text{past}}_{t-251..t}\big)$ | 48.7% |

Both are close to 50/50, so here, unlike direction, accuracy above 70% would be real skill. The label uses the
same days ($t+1..t+5$) as the direction label, so the same folds and purge apply. Volatility is computed on the full
price history so the trailing median has no warm-up gap.

### 6.2 Changes: volatility features and models

The extra features are added only for these targets, so the cached direction results are unaffected:

- $\widehat{\sigma}^{\text{past}}$, $\ln(\widehat{\sigma}^{\text{past}} / \text{median})$,
  $\ln(\widehat{\sigma}^{\text{past}} / \sigma_{20})$, and $|r_t|$.
- **HAR features** (heterogeneous autoregressive model of realized volatility, Corsi 2009): log realized vol over 1,
  5, 22 and 66 days, plus the VIX-implied daily vol $\text{VIX}/100/\sqrt{252}$. Each is taken relative to the
  trailing median, so all are scale-free.

| Method | Description |
|---|---|
| majority | Constant: the training majority class |
| vol_revert | Rule: `vol_up` iff this week was calmer than the last 20 days |
| vol_persist | Rule: `vol_high` iff this week was above the median |
| vol_lr / vol_hgb | Logistic regression / gradient boosting on 8 volatility features (past vol, ratios, $\lvert r_t\rvert$, 20-day vol, VIX level / ratio / change) |
| **har_lr** | Logistic regression on the 5 HAR features (chosen from the literature before running) |
| har_vol_lr | HAR + the 8 volatility features |
| logreg_raw, logreg_feat, hgb_feat | The direction models from §5, retrained on the new label |
| idea1_cnn, idea2_tokens_reg | The GAF CNNs from §3, retrained on the new label |

### 6.3 Results: `vol_up` is an artifact

| Method | Accuracy | Δ vs best constant [95% CI] | AUC | Folds won |
|---|---|---|---|---|
| vol_lr | 0.721 | +0.207 [+0.165, +0.244] | 0.795 | 15/15 |
| vol_hgb | 0.706 | +0.192 [+0.143, +0.235] | 0.778 | 15/15 |
| vol_revert | 0.694 | +0.179 [+0.138, +0.219] | 0.692 | 15/15 |
| logreg_feat | 0.691 | +0.176 [+0.131, +0.217] | 0.751 | 15/15 |
| logreg_raw | 0.522 | +0.007 [−0.031, +0.042] | 0.530 | 8/15 |

These look like a win, but the label compares next week with *this week's* noisy 5-day estimate. A calm week is
likely to be followed by a less calm one even when nothing about volatility is predictable: regression to the mean.

**Null test.** I ran the same rule and model on 60,000 simulated i.i.d. normal returns with constant volatility, so
no real volatility signal exists:

| Simulated i.i.d. returns | Base rate | vol_revert rule | Logistic regression |
|---|---|---|---|
| `vol_up` | 49.9% | 71.2% | **74.6%** |
| `vol_high` | 50.0% | 49.7% | **50.5%** |

Pure noise scores *higher* on `vol_up` (74.6%) than real data does (72.1%). **The `vol_up` result is a statistical
artifact, not skill**, and is not counted below. `vol_high` compares against a smooth one-year median, and noise
scores 50.5% on it, so `vol_high` is the valid target.

### 6.4 Results: `vol_high`

Full table: `results/accuracy/table_vol_high.md`. 1,780 test windows, 48.7% high.

| Method | Accuracy | Δ vs best constant [95% CI] | Balanced acc | AUC [95% CI] | Folds won |
|---|---|---|---|---|---|
| majority | 0.487 | −0.027 | 0.500 | 0.500 | 6/15 |
| vol_revert | 0.472 | −0.041 [−0.104, +0.034] | 0.475 | 0.475 | 4/15 |
| logreg_raw (GAF input series) | 0.576 | +0.062 [−0.008, +0.144] | 0.577 | 0.630 [0.581, 0.679] | 7/15 |
| hgb_feat | 0.602 | +0.089 [+0.025, +0.158] | 0.601 | 0.631 [0.577, 0.679] | 8/15 |
| vol_persist | 0.630 | +0.117 [+0.056, +0.185] | 0.630 | 0.630 [0.588, 0.671] | 9/15 |
| logreg_feat | 0.634 | +0.121 [+0.054, +0.192] | 0.633 | 0.664 [0.610, 0.710] | 9/15 |
| vol_hgb | 0.635 | +0.122 [+0.056, +0.192] | 0.634 | 0.681 [0.632, 0.728] | 8/15 |
| vol_lr | 0.670 | +0.156 [+0.088, +0.227] | 0.670 | 0.729 [0.683, 0.771] | 9/15 |
| har_vol_lr | 0.689 | +0.176 [+0.110, +0.246] | 0.689 | 0.744 [0.694, 0.787] | 8/15 |
| **har_lr** | **0.703** | **+0.189 [+0.126, +0.257]** | **0.702** | **0.753 [0.707, 0.794]** | **11/15** |
CNN_ROWS

**Observations**
- **The HAR model reaches 70.3% accuracy and 70.2% balanced accuracy**, 7 points above simple persistence and 19
  points above the best constant guess, with a confidence interval well clear of zero.
- **Five textbook features beat 61 hand-built ones** (63.4%) and gradient boosting (60.2–63.5%). Adding the
  8 hand-picked volatility features to HAR made it slightly worse (68.9%).
- **"Folds won" is lower than for direction-free metrics** (11/15) because the base rate swings by period. In calm
  half-years nearly every week is "low", so the constant guess is hard to beat there.
- **Logistic regression on the 672 raw GAF input values scored 57.6%.** The scaled series do carry volatility
  information, via $|x|$, but far less efficiently than explicit realized-vol features.
CNN_OBS
- **Multiple comparisons:** 12 methods were scored on `vol_high`. HAR was picked from the literature before running,
  and its margin over the next best (+1.4 points) and over persistence (+7.3) is large relative to that.

---

## 7. Round 4: selective prediction

**Change** (`experiments/accuracy/selective.py`). Make a call only when confidence $|\hat p - 0.5|$ is in the top
$c\%$, for coverage $c \in \{10, 20, 30, 50, 100\}$. The cutoff for fold $k$ is the $(1-c)$ quantile of the
confidences the same method produced on folds $1..k-1$, so it is set using only the past. Fold 1 is skipped
(1,652 windows remain). Each selected set is compared with a baseline on the same days. Binary rules have equal
confidence everywhere, so they always cover 100%.

### 7.1 Direction (5-day up/down)

Accuracy on selected days vs always-up on the same days (n = days selected):

| Method | Top 10% | Top 20% | Top 30% | Top 50% | All |
|---|---|---|---|---|---|
| logreg_raw | 0.575 vs 0.575 (134) | 0.578 vs 0.581 (303) | 0.586 vs 0.591 (474) | 0.588 vs 0.592 (784) | 0.574 vs 0.591 |
| logreg_raw_roll | 0.571 vs 0.565 (161) | 0.551 vs 0.548 (301) | 0.586 vs 0.586 (452) | 0.586 vs 0.589 (688) | 0.571 vs 0.591 |
| logreg_feat | 0.592 vs 0.603 (179) | 0.534 vs 0.561 (294) | 0.558 vs 0.571 (448) | 0.571 vs 0.586 (660) | 0.561 vs 0.591 |
| hgb_feat_roll | 0.519 vs 0.519 (216) | 0.538 vs 0.541 (344) | 0.520 vs 0.525 (444) | 0.539 vs 0.557 (779) | 0.562 vs 0.591 |
| pooled_logreg | 0.558 vs 0.598 (199) | 0.570 vs 0.601 (291) | 0.563 vs 0.590 (366) | 0.560 vs 0.577 (620) | 0.565 vs 0.591 |
| small_lr_z | 0.633 vs 0.633 (354) | 0.635 vs 0.635 (466) | 0.619 vs 0.619 (607) | 0.621 vs 0.621 (734) | 0.580 vs 0.591 |
| idea1_cnn | 0.551 vs 0.553 (423) | 0.558 vs 0.568 (516) | 0.548 vs 0.568 (611) | 0.551 vs 0.586 (945) | 0.550 vs 0.591 |
| idea2_tokens_reg | 0.627 vs 0.631 (217) | 0.602 vs 0.608 (342) | 0.605 vs 0.609 (575) | 0.570 vs 0.581 (859) | 0.560 vs 0.591 |

**Observations**
- **No model beats always-up on its own confident days.** The confident calls are almost entirely "up" calls (0–8%
  "down"), so selecting them just picks days where always-up does equally well.
- `small_lr_z` reaches 63.5% at 20% coverage, but always-up scores exactly the same on those days.
- Selective prediction cannot create direction skill that the models do not have.

### 7.2 Volatility (`vol_high`)

Accuracy on selected days: model vs the persistence rule on the same days (n = days selected):

| Method | Top 10% | Top 20% | Top 30% | Top 50% | All |
|---|---|---|---|---|---|
| **har_lr** | **0.780** vs 0.695 (82) | **0.799** vs 0.751 (189) | **0.814** vs 0.751 (345) | **0.805** vs 0.733 (682) | 0.704 vs 0.631 |
| vol_lr | 0.740 (131) | 0.798 (282) | 0.811 (434) | 0.770 (771) | 0.678 |
| logreg_feat | 0.693 (127) | 0.719 (228) | 0.730 (300) | 0.702 (604) | 0.627 |

**Observations**
- **Calling only the most confident half of weeks gives about 80% accuracy** (HAR, 682 days), and the top 30% gives
  81%.
- HAR beats persistence by 5–8 points on the same selected days, so the confidence ranking reflects real skill,
  not just easy days.
- The top-10% bucket is less accurate than top-30%. The most extreme forecasts (mostly "high" calls after volatility
  spikes) are slightly overconfident.

---

## 8. Conclusions

1. **Direction (the original task): nothing beat always-up**, at either horizon, across 24 methods plus an
   ensemble (5-day) and 9 methods (20-day), with or without selective prediction. The best methods tie the base
   rate (`small_lr`, `small_lr_roll`, `trend200`, `small_lr_z`).
2. **Volatility is predictable, and 70% is reachable there.** HAR logistic regression is 70.3% accurate on
   `vol_high` (base rate 48.7%), and about 80% on its most confident half of weeks. The comparable "will next week
   be more volatile than this week" label (`vol_up`) is a regression-to-the-mean artifact: random data scores 74.6%.
   Any volatility target needs a null test like §6.3.
3. **GAF images did not help direction** in any configuration: ResNet-34, small CNN, merged image (idea 1),
   per-series tokens (idea 2), with or without heavy regularization, on 444 or 2,219 windows. They were
   consistently 5–7 points below the base rate. CNN_CONC
4. **The single-split numbers were misleading.** The ablation's 0.620 AUC was a property of one 70-window period.
   Walk-forward evaluation over 15 periods is needed to compare methods on this problem.
5. **For direction, the main obstacle is non-stationarity, not model capacity.** Feature–return relationships
   change sign between years, and the base rate swings from 41% to 78% by half-year. More parameters, more
   overlapping windows and more pooled labels all failed for the same reason.
6. **A weak, consistent direction signal exists:** within-year mean reversion relative to the 200-day average. It
   shows in correlations but is too weak to change accuracy.
7. **Multiple comparisons:** many methods were scored on the same test windows. Any result near a baseline needs a
   fresh test period before being believed.

## 9. Suggested next steps

- **Use `vol_high` as a second task in the project.** It has real signal, so it is a fair place to answer the
  proposal's questions: do macro channels help, and does Vision-LSTM beat ResNet-34? Report HAR as the baseline to
  beat.
- **Give the image models volatility-aware inputs.** The current GAF inputs are $\tanh(z/2)$-scaled returns, where
  volatility is only implicit in $|x|$. GAF images of $\ln|r_t|$ or of rolling realized vol would encode it
  directly.
- **Keep the walk-forward protocol** (`experiments/accuracy/data.py: folds`) for every comparison, and report Δ vs
  the best constant guess with its CI.
- **Test the direction mean-reversion hypothesis on new data** (e.g. 2027 onward), since it was found after looking
  at the test years.

## 10. Reproduce

```bash
.venv/bin/python architectures/models.py --figure                                # shapes, params, identity check
.venv/bin/python architectures/run_ideas.py                                      # round 1 (~7 min)
.venv/bin/python experiments/accuracy/run.py --methods all                       # walk-forward, 5-day direction (~2.5 h with CNNs)
.venv/bin/python experiments/accuracy/run.py --horizon 20 --methods always_up trend200 momentum20 logreg_raw small_lr small_lr_roll logreg_feat hgb_feat pooled_logreg
.venv/bin/python experiments/accuracy/run.py --target vol_high --methods majority vol_revert vol_persist vol_lr vol_hgb har_lr har_vol_lr logreg_raw logreg_feat hgb_feat idea1_cnn idea2_tokens_reg
.venv/bin/python experiments/accuracy/run.py --target vol_up --methods majority vol_revert vol_persist vol_lr vol_hgb logreg_raw logreg_feat hgb_feat
.venv/bin/python experiments/accuracy/report.py [--horizon 20] [--target vol_high]   # tables
.venv/bin/python experiments/accuracy/selective.py [--target vol_high]               # coverage tables
```

Predictions are cached in `results/accuracy/preds*/`; pass `--force` to recompute. Hardware: Apple MPS. The idea-2
walk-forward took 97 minutes because it shared the GPU with other runs. The i.i.d. null test in §6.3 is a
20-line simulation (60,000 normal returns, σ = 1.5%, first half to train, second half to test).

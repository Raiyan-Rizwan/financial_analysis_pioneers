# Data and methods: the Market Vision v2 dataset

This document describes how the v2 dataset is built and evaluated, written so it can serve as the data and methods
section of a paper. Code: `marketvision/data/`. Tests: `tests/test_data_pipeline.py` (15 tests). Each build writes
`data/processed/v2/mv2_<config hash>/` with the arrays, a per-sample table, a manifest, a quality report and a
data card. The current build is `mv2_093005bbb3bf`.

```bash
.venv/bin/python -m marketvision.data.build        # build (about 5 s)
.venv/bin/python -m pytest tests -q                 # 15 tests
.venv/bin/python experiments/v2/benchmarks.py fast  # benchmarks (also: cnn, tokens, encodings, vixmag, report)
```

## 1. Sources

| Source | Series | Field |
|---|---|---|
| Yahoo Finance, daily | AAPL, MSFT, AMZN, GOOGL, META, NVDA, TSLA | Adjusted close (dividends and splits) |
| Yahoo Finance, daily | VIX, 10-year yield (^TNX), 3-month yield (^IRX), dollar index | Close |
| Yahoo Finance, daily | High-yield bond ETF (HYG) | Adjusted close |
| Finnhub, monthly | Insider sentiment (MSPR) for the 7 companies | `mspr` |

Raw files are never modified. Each build records their SHA-256 hashes, so any result can be traced to the exact
raw snapshot it used.

## 2. Calendar and point-in-time alignment

- **Master calendar:** trading days on which all seven stocks have an adjusted close (2,458 days, Jan 2017 to Oct 2026).
- **Daily macro series** are reindexed to that calendar and forward-filled across at most 3 missing days. Longer gaps
  stay missing, and any window touching them is dropped. Dates outside the calendar (2 for VIX, 2 for the dollar
  index) are dropped.
- **Insider sentiment** for month $M$ is first used on the first trading day of month $M+2$. Finnhub aggregates Form 4
  filings, which are due within two business days of a trade, so a month's value is complete shortly after it
  ends; the extra month is a conservative release lag.
- **The Mag 7 index** is recomputed from the stock prices as a daily-rebalanced equal-weight index,
  $I_t = 100\prod_{s \le t}\big(1 + \tfrac{1}{7}\sum_i r_{i,s}\big)$, instead of being read from a derived file. It
  matches notebook 01's index file to within $4\times10^{-15}$.

## 3. Data-quality audit

Every raw file is checked for duplicate dates, missing values, non-positive prices, closes outside the high-low
range, dates off the calendar, runs of identical closes (stale feeds), adjusted-close factor changes, and extreme
moves, defined as $|r_t - \text{med}(r)| > 10 \times 1.4826\,\text{MAD}(r)$. Problems are reported, not silently
fixed. Findings for the current snapshot:

- **Extreme moves kept as real events:** AAPL 2, MSFT 3, META 5 (e.g. −30.6% on 2022-02-03), VIX 1 (+76.8% on
  2018-02-05), HYG 12 (mostly March 2020), and 31 large daily changes in the 3-month yield (March 2020 rate cuts).
- **3-month yield:** 2 rows with the close outside the day's high-low range, and a 7-day run of identical values.
  Both are vendor artifacts in a series used only through the yield curve.
- No duplicates, missing values or non-positive prices in any file.

## 4. Channels and representations

The model sees 14 channels: the seven stocks, the Mag 7 index, VIX, the 10-year yield (TNX), the yield curve
(TNX − IRX), the dollar index (DXY), HYG and mean MSPR. Each channel is built in three representations:

**Returns.** $\ln(P_t/P_{t-1})$ for prices, the dollar index and HYG; $\ln(\text{VIX}_t/\text{VIX}_{t-1})$; first
differences $\Delta y_t$ for TNX and the curve; $\text{MSPR}_t/100$.

**Fractionally differenced levels** (Hosking 1981; López de Prado 2018, ch. 5). Integer differencing makes a price
series stationary but discards its memory. The fractional difference of order $d \in [0, 1]$ keeps more of it:

$$\tilde x_t = \sum_{k=0}^{K} w_k\, x_{t-k}, \qquad w_0 = 1, \qquad w_k = -w_{k-1}\,\frac{d-k+1}{k}$$

with the fixed-width window truncated where $|w_k| < 10^{-3}$, capped at 126 terms. For each channel, $d$ is the
smallest value on the grid $\{0, 0.05, \ldots, 1\}$ for which the augmented Dickey-Fuller test rejects a unit root
at 5%. To keep test data out of this choice, $d$ is chosen **only on data up to 2019-06-30**, before the first test
period.

| Channel | AAPL | MSFT | AMZN | GOOGL | META | NVDA | TSLA | MAG7 | VIX | TNX | CURVE | DXY | HYG | MSPR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $d$ | 0.20 | 0.30 | 0.30 | 0.10 | 0.10 | 0.15 | 0.10 | 0.15 | 0.00 | 0.30 | 0.30 | 0.20 | 0.25 | 0.10 |

The fractionally differenced series keep a correlation of 0.90 or more with their levels, against near zero for
returns. A full-sample ADF test, used as a diagnostic only, shows that stationarity did *not* hold after 2019 for
the seven stocks and the index. Their trends during 2020–2026 exceeded anything in the fit period. The macro
channels stayed stationary. The data card reports this per channel.

**Volatility-aware.** $a_t = \ln(|r_t| + \varepsilon)$ with $\varepsilon = 0.1 \times \text{median}(|r| > 0)$
per channel, applied to the returns representation.

## 5. Scaling

GAF encoding needs values in $[-1, 1]$. Every representation is scaled with a trailing robust z-score, winsorised,
then squashed:

$$z_t = \frac{x_t - \text{med}_{252}(x)_t}{1.4826\;\text{MAD}_{252}(x)_t}, \qquad z_t \leftarrow \text{clip}(z_t, -5, 5), \qquad x'_t = \tanh(z_t / 2)$$

Median and MAD use the 252 trading days up to and including $t$, with at least 126 observations. Where MAD is zero
(a flat stretch, such as monthly MSPR) the rolling standard deviation is used. The median and MAD resist the extreme
moves found in the audit, unlike the mean and standard deviation used in notebook 02.

## 6. Windows and images

A sample is the 48 trading days ending on decision day $t$, a new one every day. A window is kept only if all three
representations are complete, which leaves 2,158 samples with decision days from March 2018 to October 2026. GAF images are
computed on demand from the scaled windows:

$$\phi_i = \arccos x'_i, \qquad \text{GASF}_{ij} = \cos(\phi_i + \phi_j), \qquad \text{GADF}_{ij} = \sin(\phi_i - \phi_j), \qquad M = \tfrac12(\text{GASF} + \text{GADF})$$

$M$ is lossless ($\text{GASF} = M + M^\top$, $\text{GADF} = M - M^\top$). Piecewise aggregate approximation
(`gaf.paa`) is available to shorten windows before encoding (Wang & Oates 2015).

## 7. Labels

All labels are for the Mag 7 index, decided at the close of day $t$, with horizon $h = 5$. $\sigma_t$ is an EWMA
(span 20) of daily log-return volatility using returns up to $t$, and $R_t = \ln(I_{t+h}/I_t)$.

| Label | Definition | Labelled | Share = 1 | Mean uniqueness |
|---|---|---|---|---|
| `up` | $R_t > 0$ | 2,158 (100%) | 59.7% | 0.200 |
| `up_deadzone` | $R_t > 0$; no label if $\lvert R_t\rvert < 0.25\,\sigma_t\sqrt h$ | 1,758 (81%) | 60.8% | 0.246 |
| `triple_barrier` | 1 if $\ln(I_{t+j}/I_t)$ reaches $+\sigma_t\sqrt h$ before $-\sigma_t\sqrt h$ for some $j \le h$, 0 if the lower barrier is reached first, no label if neither is reached | 951 (44%) | 55.5% | 0.440 |
| `vol_high` | $\text{sd}(r_{t+1..t+h}) > \text{median}_{252}\big(\text{sd}(r_{s-h+1..s})\big)$ | 2,158 (100%) | 50.2% | 0.200 |

The dead zone removes weeks whose move is too small to call. The triple barrier (López de Prado 2018, ch. 3) labels
by which volatility-scaled move happens first, and its label ends at the first touch rather than always at $t+h$.
`vol_high` compares future volatility with a smooth one-year reference. The alternative "next week more volatile
than this week" is not used, because i.i.d. noise scores about 75% on it through regression to the mean
(`experiments/accuracy/null_test.py`).

## 8. Overlapping labels and sample weights

With daily windows and 5-day labels, each day's return enters up to five labels. Label $i$ covers the return days
$(t_i, t_{1,i}]$. With $c_d$ the number of labels covering day $d$, its average uniqueness is

$$u_i = \frac{1}{t_{1,i} - t_i} \sum_{d = t_i + 1}^{t_{1,i}} \frac{1}{c_d}$$

(López de Prado 2018, ch. 4). The `_w` models train with sample weights proportional to $u_i$, computed within the
training set only and normalised to mean 1.

## 9. Evaluation

**Walk-forward.** 15 expanding folds with 6-month test blocks from July 2019. Validation is the last 126 labelled
samples whose labels end before the test block, and training samples' labels end before the first validation
decision. A sample is purged whenever its label span overlaps the next block's. Hyper-parameters (the L2 strength
$C$, CNN early stopping) are chosen on validation only.

**Combinatorial purged cross-validation (CPCV)** (López de Prado 2018, ch. 12). The labelled samples are cut into
$N = 6$ contiguous groups. Every choice of $k = 2$ test groups gives $\binom{6}{2} = 15$ splits, which assemble into
$\binom{5}{1} = 5$ complete backtest paths, so each result has a spread rather than a single number. Two kinds of
leakage are removed:
- **Purge:** training samples whose label span overlaps a test group's.
- **Embargo:** the $\max(0.01\,n,\ 48 + 5) = 53$ samples after each test group. A training window that starts after
  a test group would otherwise contain test-period returns in its 48-day features. The standard 1% embargo is not
  enough for 48-day windows.

Validation within CPCV is the last 15% of each split's training set, purged from the rest.

**Metrics.** Accuracy at 0.5; gain = accuracy minus the best constant guess on the same test labels; balanced
accuracy; AUC. Walk-forward gains carry 95% moving-block bootstrap intervals (blocks of 10 samples, 1,000
resamples). CPCV reports the mean and standard deviation over the 5 paths.

## 10. Results on v2

Full tables: `results/v2/mv2_093005bbb3bf/RESULTS.md`.

### Direction (`up`, `up_deadzone`, `triple_barrier`)

No model beats the constant guess under either protocol. The best walk-forward gains:

| Label | Best constant | Best model | Gain [95% range] | CPCV best gain |
|---|---|---|---|---|
| `up` | 60.0% | `lr_w`, returns: 58.7% | −1.3 [−2.7, +0.1] | −2.4 |
| `up_deadzone` | 61.4% | `lr_w`, returns: 59.8% | −1.6 [−3.2, −0.1] | −2.8 |
| `triple_barrier` | 57.1% | `lr`, vol: 55.8% | −1.2 [−5.9, +4.0] | −1.9 |

Better labels did not create a signal: removing small moves and labelling by volatility-scaled barriers leave
direction as unpredictable as before. Fractionally differenced inputs rank slightly better on CPCV (AUC 0.53–0.54
vs 0.47–0.50 for returns) but do not raise accuracy.

### Volatility (`vol_high`)

| Model | Input | Walk-forward accuracy | Gain [95% range] | CPCV accuracy (sd) | CPCV AUC |
|---|---|---|---|---|---|
| HAR logistic | 1/5/22/66-day realised vol, VIX | **68.9%** | +17.5 [+11.1, +24.3] | **70.3% (0.4)** | 0.764 |
| Logistic | `vol` window | 66.4% | +15.1 [+9.3, +21.3] | 67.4% (0.4) | 0.727 |
| Logistic | `fracdiff` window | 64.6% | +13.2 [+7.6, +19.6] | 66.2% (1.9) | 0.709 |
| Logistic | `returns` window | 56.7% | +5.3 [−1.4, +12.5] | 58.1% (1.4) | 0.619 |

**GAF CNN (idea 1, merged images, uniqueness-weighted loss, 3 seeds), walk-forward:**

| Label | Input | CNN accuracy | Gain [95% range] | AUC | Logistic, same input |
|---|---|---|---|---|---|
| `vol_high` | returns | 57.3% | +5.9 [+0.4, +11.9] | 0.614 | 56.7% |
| `vol_high` | fracdiff | 54.8% | +3.4 [−2.7, +10.0] | 0.559 | 64.6% |
| `vol_high` | vol | 47.1% | −4.3 [−10.6, +1.9] | 0.474 | 66.4% |
| `up` | fracdiff | 58.7% | −1.3 [−3.6, +1.0] | 0.505 | 56.5% |
| `up_deadzone` | fracdiff | 59.2% | −2.2 [−4.7, +0.1] | 0.481 | 57.6% |
| `triple_barrier` | fracdiff | 56.1% | −1.0 [−5.2, +2.7] | 0.557 | 52.2% |
| `up` | returns | 47.6% | −12.4 [−17.2, −7.8] | 0.444 | 58.4% |

(Full grid of 12 label × input combinations in `RESULTS.md`.)

- **On returns images the CNN matches logistic regression** for `vol_high` (57.3% vs 56.7%). The image encoding
  neither adds nor loses information there.
- **On the inputs where logistic regression does best, the CNN does worst.** With volatility-aware images it scores
  47.1% against 66.4% for logistic regression on the same windows, reproducing the v1 result (47.3%). It fails on
  both counts: its ranking within each 6-month test block is at chance (mean within-fold AUC 0.49, against 0.58 for
  logistic regression), and its average predicted probability swings from 0.24 to 0.99 between folds (0.28–0.76 for
  logistic regression). With about 1,400 overlapping training windows, the CNN fits each training period's
  volatility level rather than a relationship that carries over.
- **For direction, fracdiff images are the CNN's best input** and roughly tie logistic regression, but nothing
  beats the constant guess.
- The idea-2 per-series encoder was not re-run on v2, because in v1 it was within 1 point of idea 1 on every target.

### Other image encodings

`marketvision/data/images.py` adds two encodings beside the GAF, both computed from the same scaled windows:

- **Markov transition field (MTF)** (Wang & Oates 2015). Values are binned into 8 quantile bins whose edges are fixed
  from pre-test data, so a bin means the same magnitude in every window. $\text{MTF}_{ij}$ is the within-window
  probability that day $i$'s bin is followed by day $j$'s.
- **Unthresholded recurrence plot (RP)** (Eckmann et al. 1987): $\text{RP}_{ij} = 1 - |x_i - x_j|$.

`cnn_mtf` and `cnn_rp` use 14 channels (one per series); `cnn_gaf3` stacks GASF, GADF and MTF for 42 channels
(figure: `architectures/figures/stacked_gaf_mtf.png`). `cnn_gaf3_vm` and `lr_vm` use only VIX and the Mag 7
index. Same CNN, training and walk-forward folds as above. Only the fracdiff runs are complete; the returns runs
were stopped early.

| Model | `up` | `up_deadzone` | `triple_barrier` | `vol_high` |
|---|---|---|---|---|
| GAF CNN (`cnn`, merged GAF) | 58.7% (−1.3) | 59.2% (−2.2) | 56.1% (−1.0) | 54.8% (+3.4) |
| `cnn_mtf` | 54.5% (−5.5) | 55.5% (−6.0) | 53.5% (−3.6) | 50.4% (−1.0) |
| `cnn_rp` | 57.5% (−2.5) | 56.9% (−4.6) | 54.3% (−2.7) | 55.6% (+4.2) |
| `cnn_gaf3` (GASF + GADF + MTF) | 55.7% (−4.3) | 55.3% (−6.2) | 51.6% (−5.4) | **58.7% (+7.3 [+0.9, +14.1])** |
| `cnn_gaf3_vm` (VIX + MAG7 only) | 57.1% (−2.9) | not run | not run | not run |
| `lr_vm` (logistic, VIX + MAG7 only) | 57.5% (−2.5) | 57.4% (−4.0) | 50.0% (−7.1) | **69.9% (+18.5 [+12.5, +24.4])** |

Fracdiff inputs; accuracy with the gain over the best constant in brackets.

- **No encoding helps with direction.** MTF and RP are worse than the GAF on every direction label.
- **Stacking MTF with the GAF helps on volatility** (+3.9 points over the GAF CNN on the same input), the best image
  result so far, but still far behind the linear models.
- **Logistic regression on VIX and the Mag 7 index alone** ties HAR (68.9%) and beats logistic regression on all
  14 series (64.6%). The other 12 series add noise for this target.
- **MTF saturates on trending stretches.** The tanh squash pushes long trends towards ±1, so whole stretches fall
  into one bin and the MTF becomes a flat block. Per-window bins would keep more detail, at the cost of bins that
  mean different magnitudes in different windows.

### Effect of the v2 processing

| Comparison | v1 | v2 |
|---|---|---|
| Logistic on the volatility-aware window, `vol_high` | 64.0% (std scaling) | **66.4%** (robust scaling, winsorised) |
| Logistic on the returns window, `vol_high` | 57.6% | 56.7% |
| Logistic on the returns window, `up` | 58.1% | 58.4% |
| HAR, `vol_high` | 70.3% | 68.9% walk-forward, 70.3% CPCV |

v1 and v2 test sets cover the same dates but differ slightly in size (v2 starts later, because fractional
differencing and robust scaling need more history), so differences under about 1.5 points are within noise.

- **Robust scaling helped the volatility-aware inputs most** (+2.4 points). Volatility series have the heaviest
  tails, and the median/MAD z-score is least distorted by them.
- **Uniqueness weights changed nothing measurable.** With a fixed 5-day horizon and daily windows, every sample's
  uniqueness is close to 0.2, so the weights are nearly uniform. They matter only for variable-length labels such as
  the triple barrier, and there they made no consistent difference either.
- **CPCV and walk-forward agree** on every ranking. CPCV's path spread is small for the stable models (sd 0.3–0.4
  points), which suggests the volatility results do not hinge on one lucky period.

## 11. Limitations

- **Selection bias.** The seven stocks were chosen with hindsight as the period's largest winners. Results describe
  these stocks, not the market, and any backtested return would be inflated.
- **Revised history.** Yahoo back-adjusts prices for dividends and splits, and Finnhub may revise MSPR. Returns are
  unaffected by back-adjustment, but levels (used by `fracdiff`) are rescaled after the fact. The raw-file hashes
  pin the snapshot used.
- **Non-simultaneous closes.** VIX closes at 4:15 pm ET and the dollar index trades almost around the clock.
- **Closes only.** The index has no intraday high and low, so the triple barrier can miss intraday touches.
- **Short fit period for $d$.** Choosing $d$ on 2017–2019 left the stock series non-stationary afterwards (§4). A
  rolling choice of $d$ refit at each fold would fix this, at the cost of inputs that change meaning over time.
- **One regime family.** 2017–2026 is a single, mostly bullish period for these stocks.
- **Multiple comparisons.** About 50 model × label × input combinations were scored on the same test periods. Only
  results with wide margins (the volatility models) should be read as real.

## References

- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial
  Econometrics*, 7(2), 174–196.
- Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit
  root. *Journal of the American Statistical Association*, 74(366), 427–431.
- Eckmann, J.-P., Kamphorst, S. O., & Ruelle, D. (1987). Recurrence plots of dynamical systems. *Europhysics
  Letters*, 4(9), 973–977.
- Hosking, J. R. M. (1981). Fractional differencing. *Biometrika*, 68(1), 165–176.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*,
  17(3), 1217–1241.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Wang, Z., & Oates, T. (2015). Imaging time-series to improve classification and imputation. *Proceedings of IJCAI*,
  3939–3945.

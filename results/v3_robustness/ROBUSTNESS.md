# v3 robustness check

All numbers come from `experiments/v3/robustness.py`. It uses only predictions already saved in `results/v2/` and `results/v3/`, with no retraining. Re-run with:

```
.venv/bin/python experiments/v3/robustness.py
```

The run takes about 3 minutes on CPU, and all seeds are fixed.

**Setup.** The test period runs from Jul 2019 to Oct 2026 in 366 non-overlapping weekly (5-trading-day) steps, starting from the first test day. Every model's prediction for a week is out of sample, from the 15 walk-forward folds.

**Gate passed.** Recomputing the original backtest reproduces `results/v3/extras.json` to within 1e-6. That covers Sharpe 1.1154 → 1.2707, max drawdown −48.4% → −33.8% and mean exposure 0.776. No holding periods overlap: the minimum gap between decision days is 5 trading days, and there are no gaps at fold boundaries.

---

## Claim 1: "Volatility timing raises Sharpe from 1.12 to 1.27 and cuts max drawdown from −48% to −34%"

**Verdict: holds partly.** The Sharpe gain is real in direction and stable across settings, but it is not statistically significant. Most of the drawdown cut comes from holding less on average, not from timing.

### A1. Compare against holding less, not against buy and hold

The timed strategy holds 77.6% of the index on average. A fair benchmark is a constant 77.6% position in the index.

| Strategy (2 bp per unit change) | Return / yr | Volatility / yr | Sharpe | Max drawdown |
|---|---|---|---|---|
| Buy and hold | 39.5% | 29.8% | 1.12 | −48.4% |
| Constant 77.6% exposure | 29.5% | 23.2% | 1.12 | −40.2% |
| Vol-timed (ens_all) | 30.5% | 21.0% | **1.27** | **−33.8%** |

- Of the 14.6-point drawdown improvement, **8.2 points come from holding less** (−48.4% → −40.2%). **6.4 points come from timing** (−40.2% → −33.8%).
- Holding a constant fraction leaves Sharpe unchanged at 1.12. So the full +0.16 Sharpe gain is attributable to timing.

### A2. Could random timing do as well?

The test keeps the same 164 half-exposure weeks (45% of all weeks), the same number as the real strategy, and places them at random. Two random versions were used: every circular shift (366 placements), and 2,000 shuffles of 8-week blocks.

| | Circular-shift null | Block-shuffle null |
|---|---|---|
| Median Sharpe under random timing | 1.05 | 1.05 |
| P(random Sharpe ≥ 1.27) | **0.063** | **0.047** |
| Median max drawdown under random timing | −40.3% | −40.6% |
| P(random drawdown ≥ −33.8%, i.e. shallower) | **0.12** | **0.12** |

The timing beats about 94–95% of random placements on Sharpe. That is borderline at the 5% level. On drawdown, about 1 random placement in 8 does as well.

### A3. Uncertainty

A paired moving-block bootstrap (8-week blocks, 2,000 draws) of the Sharpe difference gives:

- **Timed minus buy and hold: +0.16, 95% CI −0.08 to +0.37** (P(diff ≤ 0) = 0.10).
- Timed minus constant 77.6%: the same, +0.16 (−0.08 to +0.37).

The interval includes zero.

### A4. Does the result depend on which weekday the weeks start?

The test re-runs the backtest with the weekly steps starting 0–4 days later.

| | Buy and hold | Constant | Timed |
|---|---|---|---|
| Sharpe (mean of 5 offsets) | 1.14 | 1.14 | **1.29** |
| Sharpe (min to max) | 1.09–1.18 | 1.09–1.18 | 1.20–1.35 |
| Max drawdown (mean of 5) | −47.8% | −39.7% | −34.2% |

Timing beats both benchmarks at every offset. The headline offset (0) is not a lucky alignment.

### A5. Sensitivity

The grid covers 288 cells, all out of sample with nothing chosen on test:

- 3 thresholds on P(vol_high): 0.4, 0.5 and 0.6
- 4 risk-off exposures: 0, 0.25, 0.5 and 0.75
- 3 costs: 2, 5 and 10 bp
- 8 signals

**The headline cell is ens_all, threshold 0.5, half exposure, 2 bp (Sharpe 1.27).** We do not report a "best" cell.

- For ens_all, the timed Sharpe beats its matched constant in 35 of 36 cells (97%). The cell values range from 1.10 to 1.43 (see `vol_timing_sensitivity.png`).
- Costs barely matter: ens_all goes 1.27 → 1.26 → 1.25 at 2 / 5 / 10 bp.
- With other signals at the headline settings, the Sharpe values are:
  - lr_vm 1.32
  - ens_lin 1.31
  - ens_lin + image ensemble 1.28
  - ens_all 1.27
  - img_vm 1.26
  - img_vm_resid 1.24
  - lr_vf_last 1.23
  - HAR 1.21

  All of them beat 1.12. **Adding the image ensemble to the linear ensemble does not improve the backtest** (1.31 → 1.28).

### A6. Year by year (Sharpe)

| Year | Buy and hold | Constant | Timed |
|---|---|---|---|
| 2019 (Jul–Dec) | 3.06 | 3.06 | 2.82 |
| 2020 | 1.84 | 1.84 | 1.84 |
| 2021 | 1.52 | 1.52 | 1.32 |
| 2022 | −1.61 | −1.61 | −1.60 |
| 2023 | 2.69 | 2.69 | 2.39 |
| 2024 | 2.30 | 2.30 | 2.84 |
| 2025 | 0.81 | 0.81 | 1.08 |
| 2026 (Jan–Oct) | 0.74 | 0.74 | 0.52 |

- Timing lowers Sharpe in 4 of 8 years. It earns its keep in the stressed years.
- Within-year max drawdown: 2020 −22.6% vs −26.5% (constant); 2022 −31.0% vs −38.4%; 2025 −16.4% vs −20.7%.
- The overall result rests on a few volatile periods.

---

## Claim 2: "Image + linear ensembles significantly beat linear models"

**Verdict: holds partly.** The claim survives a strict multiple-testing correction for one combination: raw-window logistic + img_vm average, +0.064 AUC. Against the stronger linear models, images add nothing significant.

**Method.** The bootstrap p-values in the CSVs come from 1,000 resamples. We converted them with the (k+1)/(n+1) rule, so a stored 0 becomes 1/1001. We then adjusted them within each family with Holm (controls the chance of any false positive) and Benjamini-Hochberg (controls the false-discovery rate).

Because 1,000 resamples cannot give a p below 1/1001, we also re-ran each cited claim with 10,000 resamples. The re-runs use the same bootstrap as the original. At 1,000 resamples they reproduce every stored p exactly. The Bonferroni bound (p × m) on the 10,000-resample p is an upper bound on Holm.

| Family | Tests (m) | Survive Holm | Survive BH |
|---|---|---|---|
| F1: all vol_high combinations + joint models | 110 | 0 at 1k (1 at 10k) | 7 |
| F2a: image_results, each model vs raw-window logistic | 16 | 4 (all linear/tree models) | 5 |
| F2b: image_results, each model vs lr_vm | 16 | 0 | 0 |
| F3: index_results vs HAR / lr_vm / raw-window logistic | 13 each | 0 / 0 / 7 | 0 / 0 / 8 |

### Claims in FINDINGS_FOR_SLIDES.txt that cite a p-value

| Claim | Cited | p (10k) | Holm | BH | Verdict |
|---|---|---|---|---|---|
| Raw-window logistic + img_vm, avg (+0.064 AUC) | p < 0.001 | 0.0001 | 0.11 at 1k; bound 0.011 at 10k | 0.028 | **survives Holm (10k)** |
| img_vm_resid vs raw-window logistic | p = 0.01 | 0.008 | 0.13 | 0.035 | survives BH only |
| Feature logistic + img_vm_auc, avg | p = 0.002 | 0.004 | 0.31 | 0.047 | survives BH only |
| Feature logistic + img_vm_auc, stack | p = 0.005 | 0.009 | 0.61 | 0.066 | does not survive |
| Feature logistic + img_vm, avg | p = 0.004 | 0.008 | 0.51 | 0.066 | does not survive |
| Raw-window logistic + image ensemble, stack | p = 0.02 | 0.019 | 1.00 | 0.19 | does not survive |
| img_vm vs raw-window logistic | p = 0.045 | 0.055 | 0.41 | 0.092 | does not survive |
| VIX + index logistic + image ensemble, avg | p = 0.05 | 0.054 | 1.00 | 0.33 | does not survive |
| Linear ensemble + image ensemble, avg (0.773) | p = 0.28 | 0.27 | 1.00 | 1.00 | does not survive (already n.s.) |
| ens_all vs HAR (not an image claim) | p = 0.006 | 0.009 | 0.09 | 0.058 | does not survive |

Every claim was matched to exactly one CSV row. Full details are in `findings_claims_check.csv` and `multiple_testing.csv`.

---

## B. Long-or-cash direction backtest (promised in the proposal)

**Rule:** hold the index when P(up) ≥ 0.5, otherwise hold cash. The cost is 5 bp per unit of change, on the same weekly steps.

| Signal | Share of weeks long | Sharpe | Max drawdown | P(random timing Sharpe ≥ actual) |
|---|---|---|---|---|
| Always long (buy and hold) | 100% | 1.12 | −48.4% | – |
| lr (raw-window logistic) | 83% | 1.13 | −36.7% | 0.26 |
| cnn_gaf3 (v2 image model) | 82% | 1.08 | −46.4% | 0.30 |
| ens_up | 81% | 0.90 | −39.3% | 0.66 |
| img_vm | 93% | 0.89 | −54.0% | 0.98 |
| lr_feat | 83% | 0.85 | −50.2% | 0.83 |
| hgb_feat | 73% | 0.78 | −35.1% | 0.75 |

**Verdict: no edge.** No direction signal beats always-long by more than noise, and the best p-value is 0.26. This matches the direction AUCs, which are about 0.5.

---

## Limitations

- **Narrow sample.** The results cover one market (an equal-weight Mag 7 index built after the fact, which carries survivorship bias) and one period of about 7 years (366 weekly steps).
- **Not a true hold-out.** The same test period was used while developing the models and choosing which ones to report. These results are out of sample per fold, but they are not an untouched hold-out.
- **Simplified costs and returns.** Costs are 2 bp per unit of exposure change (5 bp for direction), with no taxes, slippage or borrowing. Returns are 5-day log returns, the log-return approximation the original backtest uses. Sharpe is computed without a risk-free rate.
- **Low resolution in the stored p-values.** The p-values in the CSVs come from 1,000 resamples. Only the cited claims were re-run at 10,000.

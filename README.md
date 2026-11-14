# Market Vision

CSC490 project: predict whether the Magnificent 7 stocks go up or down over the next 5 trading days by turning 48-day windows of returns, VIX, macro series (rates, yield curve, dollar, credit), and insider sentiment into Gramian Angular Field (GAF) images, then classifying them with ResNet-34 and Vision-LSTM. See the [proposal](CSC490_Proposal.pdf).

## Notebooks

1. [`01_data_extraction`](notebooks/01_data_extraction.ipynb): download prices and macro series (Yahoo Finance) and insider sentiment (Finnhub)
2. [`02_polar_gaf_encoding`](notebooks/02_polar_gaf_encoding.ipynb): z-score each window, map it to polar coordinates and encode it as separate GASF and GADF images

   ![Polar mapping, GASF, and GADF for one window](assets/gaf_preview.png)
3. [`03_resnet34`](notebooks/03_resnet34.ipynb): train and evaluate a ResNet-34 on the GAF images
- [`resnet34_gaf_synthetic`](notebooks/resnet34_gaf_synthetic.ipynb): sanity check that the ResNet-34 builds, trains and tests on synthetic data shaped like the encoder output

## Ablation study

[`experiments/ablation_study.py`](experiments/ablation_study.py) runs a one-factor ablation on the 5-day direction of the equal-weight Mag 7 index. It reuses notebook 03's split, purge gap and training loop and varies encoding (GASF / GADF / both), channel set (micro / macro), class weighting and model (ResNet-34, small CNN, Vision-LSTM), with a logistic-regression baseline. Vision-LSTM is vendored from [NX-AI/vision-lstm](https://github.com/NX-AI/vision-lstm) in `experiments/third_party/vision_lstm/`.

```bash
.venv/bin/python experiments/ablation_study.py                              # full study
.venv/bin/python experiments/ablation_study.py --configs baseline --seeds 490  # quick run
```

Each run writes to `results/ablation/<timestamp>/` (git-ignored). The shared results are in [`results/ablation/latest_share/SUMMARY.md`](results/ablation/latest_share/SUMMARY.md). Headline: on the 70-window test split, logistic regression (test AUC 0.620) beats every image-model config (best 0.570), and the test split is 64% up, so read balanced accuracy and AUC rather than raw accuracy.

## Setup

```bash
uv venv .venv
uv pip install -r requirements.txt
export FINNHUB_API_KEY=your_key_here   # needed for notebook 01
```

Select the `.venv` kernel and run the notebooks in order. The ablation study needs the GAF output from notebook 02 in `data/processed/gaf/`.

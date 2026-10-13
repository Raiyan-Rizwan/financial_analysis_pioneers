# Market Vision

CSC490 project: predict whether the Magnificent 7 stocks go up or down over the next 5 trading days by turning 48-day windows of returns, VIX, macro series (rates, yield curve, dollar, credit), and insider sentiment into Gramian Angular Field (GAF) images, then classifying them with ResNet-34 and Vision-LSTM. See the [proposal](CSC490_Proposal.pdf).

1. [`01_data_extraction`](notebooks/01_data_extraction.ipynb): download prices and macro series (Yahoo Finance) and insider sentiment (Finnhub)
2. [`02_polar_gaf_encoding`](notebooks/02_polar_gaf_encoding.ipynb): map each window to polar coordinates and encode it as GASF/GADF images

   ![Polar mapping, GASF, and GADF for one window](assets/gaf_preview.png)
3. [`03_resnet34`](notebooks/03_resnet34.ipynb): train and evaluate a ResNet-34 on the GAF images

## Setup

```bash
uv venv .venv
uv pip install -r requirements.txt
export FINNHUB_API_KEY=your_key_here   # needed for notebook 01
```

Select the `.venv` kernel and run the notebooks in order.

"""Null test for the volatility targets: how accurate are the same rules and model on i.i.d. returns with constant
volatility, where nothing about future volatility is predictable? Anything they score above 50% is an artifact of
how the label is built.

    .venv/bin/python experiments/accuracy/null_test.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
r = pd.Series(rng.standard_normal(60_000) * 0.015)
rv = r.rolling(5).std()
df = pd.DataFrame(dict(rv=rv, fut=rv.shift(-5), med=rv.rolling(252, min_periods=126).median(),
                       v20=r.rolling(20).std(), abs1=r.abs())).dropna()
labels = {"vol_up": (df.fut > df.rv).astype(int), "vol_high": (df.fut > df.med).astype(int)}
revert = (df.rv < df.v20).astype(int)
x = np.column_stack([df.rv, np.log(df.rv / df.med), np.log(df.rv / df.v20), df.abs1, df.v20])
h = len(df) // 2

print("| Simulated i.i.d. returns | Base rate | vol_revert rule | Logistic regression |")
print("|---|---|---|---|")
for name, y in labels.items():
    acc = (LogisticRegression(max_iter=2000).fit(x[:h], y[:h]).predict(x[h:]) == y[h:]).mean()
    print(f"| {name} | {y.mean():.1%} | {(revert == y).mean():.1%} | {acc:.1%} |")

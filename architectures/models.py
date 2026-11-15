"""Architecture ideas for Market Vision (see index.html for diagrams).

Sketches only: each builds, runs a forward pass on dummy tensors shaped like our data, and reports its
trainable parameter count. None are wired into experiments/ablation_study.py yet.

    .venv/bin/python architectures/models.py               # param counts + shape check
    .venv/bin/python architectures/models.py --figure      # also redraw figures/merged_gaf.png from real data

Data reminder (data/processed/gaf/MAG7_gaf_48d_stride5.npz): 444 windows x 14 series x 48 days,
polar_angles phi in [0, pi]; about 282 training windows after the split and purge gap.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

N_SERIES = 14  # 8 Mag 7 / index returns + 6 macro
N_STOCKS = 7
WIN = 48


# ---------------------------------------------------------------- shared encoding

def merged_gaf(phi):
    """M = (GASF + GADF) / 2 = cos(phi_i - pi/4) * cos(phi_j + pi/4). phi: (..., 48) -> (..., 48, 48), values in [-1, 1].

    Lossless: GASF = M + M^T, GADF = M - M^T (with this /2 scaling).
    """
    u = torch.cos(phi - torch.pi / 4)
    v = torch.cos(phi + torch.pi / 4)
    return u.unsqueeze(-1) * v.unsqueeze(-2)


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


# ---------------------------------------------------------------- 1. merged-image small CNN

class MergedSmallCNN(nn.Module):
    """Idea 1: one merged image per series (14 channels instead of 28) into the existing small CNN."""

    def __init__(self, n_series=N_SERIES):
        super().__init__()
        self.net = nn.Sequential(conv_block(n_series, 32), conv_block(32, 64), conv_block(64, 128),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, m):  # m: (B, 14, 48, 48)
        return self.net(m)


# ---------------------------------------------------------------- 2. shared per-series encoder

class TinyEncoder(nn.Module):
    """One 48x48 single-channel image -> d-dim vector. Shared across all series."""

    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(conv_block(1, 16), conv_block(16, 32), conv_block(32, d),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class SeriesTokenNet(nn.Module):
    """Idea 2: encode each series' image separately with the SAME tiny CNN, add a learned series embedding,
    then attention-pool the 14 tokens. The model never sees 14 series mixed into one frame."""

    def __init__(self, n_series=N_SERIES, d=64):
        super().__init__()
        self.encoder = TinyEncoder(d)
        self.series_emb = nn.Parameter(torch.zeros(n_series, d))
        self.attn = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, 2))

    def forward(self, m):  # m: (B, S, 48, 48)
        b, s = m.shape[:2]
        tokens = self.encoder(m.reshape(b * s, 1, WIN, WIN)).reshape(b, s, -1) + self.series_emb
        return self.head(self.attn(tokens).mean(1))


# ---------------------------------------------------------------- 3. pooled-stock model

class PooledStockNet(nn.Module):
    """Idea 3: one sample per (window, stock). Input = [own stock, MAG7 index, 6 macro] merged images
    + a stock embedding; label = that stock's 5-day direction. 7x the training samples.
    Backbone is the Idea 2 token net over 8 series."""

    def __init__(self, n_stocks=N_STOCKS, d=64):
        super().__init__()
        self.backbone = SeriesTokenNet(n_series=8, d=d)
        self.stock_emb = nn.Embedding(n_stocks, d)

    def forward(self, m, stock_id):  # m: (B, 8, 48, 48), stock_id: (B,)
        bb = self.backbone
        b, s = m.shape[:2]
        tokens = bb.encoder(m.reshape(b * s, 1, WIN, WIN)).reshape(b, s, -1) + bb.series_emb
        tokens = tokens + self.stock_emb(stock_id).unsqueeze(1)
        return bb.head(bb.attn(tokens).mean(1))


def pooled_stock_view(phi, stock):
    """phi: (B, 14, 48) all series; stock: index 0..6. Returns the 8-series view for that stock."""
    keep = [stock, 7, 8, 9, 10, 11, 12, 13]  # own stock, MAG7, VIX, TNX, CURVE, DXY, HYG, insider
    return merged_gaf(phi[:, keep])


# ---------------------------------------------------------------- 4. frozen pretrained probe

class FrozenProbe(nn.Module):
    """Idea 4: ImageNet ResNet-18, frozen, as a fixed feature extractor per series (grayscale -> 3 channels),
    upsampled 48 -> 112. Only a linear head on the mean-pooled 512-d features is trained (or fit sklearn
    LogisticRegression on cached features)."""

    def __init__(self, pretrained=False):
        super().__init__()
        net = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        net.fc = nn.Identity()
        for p in net.parameters():
            p.requires_grad = False
        self.features = net.eval()
        self.head = nn.Linear(512 * N_SERIES, 2)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()  # keep BatchNorm statistics frozen
        return self

    def forward(self, m):  # m: (B, 14, 48, 48)
        b, s = m.shape[:2]
        x = nn.functional.interpolate(m.reshape(b * s, 1, WIN, WIN), size=112, mode="bilinear")
        with torch.no_grad():
            f = self.features(x.expand(-1, 3, -1, -1))
        return self.head(f.reshape(b, -1))


# ---------------------------------------------------------------- 5. 1D + image two-branch

class TwoBranchNet(nn.Module):
    """Idea 5: M = u v^T is built from two 1-D series, so give the model the 1-D series directly
    (temporal conv) next to a small image branch, fused late."""

    def __init__(self, n_series=N_SERIES):
        super().__init__()
        self.seq = nn.Sequential(nn.Conv1d(n_series, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                                 nn.Conv1d(32, 64, 5, padding=2, dilation=1), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.img = nn.Sequential(conv_block(n_series, 32), conv_block(32, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, series, m):  # series: (B, 14, 48) z-scored returns; m: (B, 14, 48, 48)
        return self.head(torch.cat([self.seq(series), self.img(m)], 1))


# ---------------------------------------------------------------- 6. logistic regression + image residual

class LogRegPlusResidual(nn.Module):
    """Idea 6: start from the model that already wins (logistic regression on the flattened series) and let
    a small image CNN learn only a correction. The CNN's last layer starts at zero, so at init the model IS
    logistic regression; heavy weight decay on the CNN keeps the correction small unless the images help."""

    def __init__(self, n_series=N_SERIES):
        super().__init__()
        self.linear = nn.Linear(n_series * WIN, 1)
        self.cnn = nn.Sequential(conv_block(n_series, 16), conv_block(16, 32),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))
        nn.init.zeros_(self.cnn[-1].weight)
        nn.init.zeros_(self.cnn[-1].bias)

    def forward(self, series, m):  # returns a single logit for BCEWithLogitsLoss
        return self.linear(series.flatten(1)) + self.cnn(m)


# ---------------------------------------------------------------- checks

def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check():
    torch.manual_seed(0)
    b = 4
    phi = torch.rand(b, N_SERIES, WIN) * torch.pi
    series = torch.randn(b, N_SERIES, WIN)
    m = merged_gaf(phi)

    # Identity check: M + M^T and M - M^T recover GASF and GADF
    pi, pj = phi.unsqueeze(-1), phi.unsqueeze(-2)
    gasf, gadf = torch.cos(pi + pj), torch.sin(pi - pj)
    assert torch.allclose(m + m.transpose(-1, -2), gasf, atol=1e-5)
    assert torch.allclose(m - m.transpose(-1, -2), gadf, atol=1e-5)
    print("merged image: GASF = M + M^T and GADF = M - M^T hold (max err "
          f"{max((m + m.mT - gasf).abs().max(), (m - m.mT - gadf).abs().max()):.1e})\n")

    rows = [
        ("baseline ResNet-34 (28 ch)", None, None),
        ("1 MergedSmallCNN", MergedSmallCNN(), lambda net: net(m)),
        ("2 SeriesTokenNet", SeriesTokenNet(), lambda net: net(m)),
        ("3 PooledStockNet", PooledStockNet(),
         lambda net: net(pooled_stock_view(phi, 0), torch.zeros(b, dtype=torch.long))),
        ("4 FrozenProbe (ResNet-18)", FrozenProbe(), lambda net: net(m)),
        ("5 TwoBranchNet", TwoBranchNet(), lambda net: net(series, m)),
        ("6 LogRegPlusResidual", LogRegPlusResidual(), lambda net: net(series, m)),
    ]
    from torchvision.models import resnet34
    base = resnet34(weights=None, num_classes=2)
    base.conv1 = nn.Conv2d(2 * N_SERIES, 64, 3, 1, 1, bias=False)
    print(f"{'model':32s} {'trainable params':>16s}  output")
    print(f"{rows[0][0]:32s} {trainable(base):>16,d}  (B, 2)")
    for name, net, fwd in rows[1:]:
        net.eval()
        out = fwd(net)
        print(f"{name:32s} {trainable(net):>16,d}  {tuple(out.shape)}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).resolve().parent.parent
    d = np.load(root / "data" / "processed" / "gaf" / "MAG7_gaf_48d_stride5.npz")
    names = list(d["feature_names"])
    c = names.index("MAG7_return")
    phi = torch.from_numpy(d["polar_angles"][-1, c]).double()
    pi, pj = phi.unsqueeze(-1), phi.unsqueeze(-2)
    panels = [("GASF  cos(φi+φj)", torch.cos(pi + pj)), ("GADF  sin(φi−φj)", torch.sin(pi - pj)),
              ("Merged M = (GASF+GADF)/2", merged_gaf(phi))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (title, img) in zip(axes, panels):
        im = ax.imshow(img.numpy(), cmap="RdBu_r", vmin=-1, vmax=1, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("MAG7_return, last window in the dataset", fontsize=10)
    out = Path(__file__).resolve().parent / "figures" / "merged_gaf.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    check()
    if args.figure:
        figure()

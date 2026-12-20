#!/usr/bin/env python3
"""Trains the network attack classifier and exports it to ONNX (on the PC; uses a GPU if present).

Input: output of dataset.py (raw features X[N,T,F]). Preprocessing runs on the CPU: z = (log1p(x) - mean) / std.
Model input is NCHW = [1, F, 1, T]: features are channels, time is the width axis. Only layers TIDL runs on the
accelerator are used: Conv(1x3, dilated) + BatchNorm (folded into Conv) + ReLU blocks, GlobalAveragePool, Gemm.

The split is per file (recording session): sequences from one recording never land in both train and validation.

    python train.py data.npz --output ../model [--epochs 40]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score


class IdsCNN(nn.Module):
    def __init__(self, F: int, C: int, width: int = 96, dilations=(1, 1, 2, 4, 1)):
        super().__init__()

        def block(i, o, d):
            return nn.Sequential(nn.Conv2d(i, o, (1, 3), padding=(0, d), dilation=(1, d), bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU())
        channels = [F] + [width] * len(dilations)
        self.body = nn.Sequential(*[block(channels[i], channels[i + 1], d) for i, d in enumerate(dilations)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(width, C)

    def forward(self, x):                     # x: [B, F, 1, T]
        return self.head(torch.flatten(self.pool(self.body(x)), 1))


def file_split(y, g, ratio, seed):
    """Class-balanced, per-recording split: ~25 % of each class's recordings go to validation (at least 1).
    Sequences from the same recording never end up on both sides."""
    rng = np.random.default_rng(seed)
    val = set()
    # class of a recording = the attack class it contains (victim sequences in attack recordings are labelled
    # "normal"; class 0 is normal, so the largest label in a recording is its class)
    groups = np.unique(g)
    rec_class = np.array([y[g == k].max() for k in groups])
    for c in np.unique(rec_class):
        files = groups[rec_class == c].copy()
        rng.shuffle(files)
        k = max(1, int(round(len(files) * ratio))) if len(files) > 1 else 0
        val.update(files[:k].tolist())
    m = np.isin(g, list(val))
    return np.where(~m)[0], np.where(m)[0]


def preprocess(X, mean=None, std=None):
    z = np.log1p(np.maximum(X, 0))
    if mean is None:
        mean = z.reshape(-1, z.shape[-1]).mean(0)
        std = z.reshape(-1, z.shape[-1]).std(0) + 1e-3
    z = (z - mean) / std
    return np.ascontiguousarray(z.transpose(0, 2, 1)[:, :, None, :]).astype(np.float32), mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--width", type=int, default=96, help="convolution channel count")
    ap.add_argument("--dilations", default="1,1,2,4,1", help="time-axis dilation per block")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    d = np.load(a.data, allow_pickle=False)
    X, y, g, classes, feats = d["X"], d["y"], d["group"], list(d["classes"]), list(d["features"])
    C, F = len(classes), X.shape[2]

    tr, va = file_split(y, g, 0.25, a.seed)
    Xtr, mean, std = preprocess(X[tr]); Xva, _, _ = preprocess(X[va], mean, std)
    ytr, yva = y[tr], y[va]
    print("train", Xtr.shape, "validation", Xva.shape)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dilations = tuple(int(v) for v in a.dilations.split(","))
    m = IdsCNN(F, C, a.width, dilations).to(device)
    print("parameters:", sum(p.numel() for p in m.parameters()))
    counts = np.bincount(ytr, minlength=C).astype(np.float32)
    weight = torch.tensor(counts.sum() / (C * np.maximum(counts, 1)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    Xv = torch.tensor(Xva).to(device)
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        m.train()
        order = torch.randperm(len(Xt))
        for i in range(0, len(order), 256):
            b = order[i:i + 256]
            xb = Xt[b].to(device)
            xb = xb + 0.05 * torch.randn_like(xb)              # light noise augmentation
            opt.zero_grad(); loss_fn(m(xb), yt[b].to(device)).backward(); opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            p = m(Xv).argmax(1).cpu().numpy()
        f1 = f1_score(yva, p, average="macro")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        print(f"epoch {ep + 1:2d}  validation macro-F1 {f1:.4f}", flush=True)

    m.load_state_dict(best_state); m.eval().cpu()
    with torch.no_grad():
        p = m(torch.tensor(Xva)).argmax(1).numpy()
    print(classification_report(yva, p, labels=list(range(C)), target_names=classes, digits=4, zero_division=0))

    os.makedirs(a.output, exist_ok=True)
    T = X.shape[1]
    onnx_path = os.path.join(a.output, "ids_cnn.onnx")
    torch.onnx.export(m, torch.zeros(1, F, 1, T), onnx_path,
                      input_names=["input"], output_names=["logits"], opset_version=13, dynamo=False)
    import onnx                       # the TIDL importer needs intermediate tensor shapes
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(onnx_path)), onnx_path)
    with open(os.path.join(a.output, "preprocessing.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "features": feats, "T": T, "mean": mean.tolist(), "std": std.tolist(),
                   "input_format": "NCHW [1, F, 1, T], z = (log1p(x) - mean) / std",
                   "val_macro_f1": round(best, 4),
                   "arch": {"width": a.width, "dilations": list(dilations)}}, f, indent=1)
    print("saved:", a.output, "best validation macro-F1:", round(best, 4))


if __name__ == "__main__":
    main()

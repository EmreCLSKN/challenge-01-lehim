#!/usr/bin/env python3
"""Builds model input from labelled pcaps (runs on the PC).

Each pcap is split into 1 s windows (the SAME features.WindowAggregator as the live system), a feature time
series is extracted per source IP and sliding sequences of T windows are built: X[N, T, F].

Labelling (file name: <name>__<class>.pcap):
  - Lab recordings (containing 10.99.0.x): only the attacker 10.99.0.2 gets the file's class; the victim side
    (10.99.0.1 and .10-40), including its replies to the attack (SYN-ACK/RST, echo reply, "unreachable"),
    is labelled "normal": a device under attack is not an attacker.
  - Other recordings (e.g. real devices on the AP): the class from the file name applies to every IP.
A sequence is produced only if the IP has packets in its last window.

    python dataset.py <pcap dirs...> --output data.npz [--T 10] [--stride 2]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEATURE_NAMES, WindowAggregator  # noqa: E402
from pcapstream import PcapReader  # noqa: E402

CLASSES = ["normal", "port_scan", "syn_flood", "udp_flood", "icmp_flood", "brute_force"]
ATTACKER, VICTIM = "10.99.0.2", "10.99.0.1"


def ip_series(path: str):
    """{ip: {window_index: feature_vector}} and the total number of windows."""
    windows = []
    agg = WindowAggregator(1.0, windows.append)
    with open(path, "rb") as f:
        for ts, _orig, _data, p in PcapReader(f):
            if p is not None:
                agg.add(p)
    agg.flush()
    series = defaultdict(dict)
    for i, w in enumerate(windows):
        for r in w["ips"]:
            series[r["ip"]][i] = np.array([r[k] for k in FEATURE_NAMES], dtype=np.float32)
    return series, len(windows)


def sequences(ip_windows: dict, n_windows: int, T: int, stride: int):
    F = len(FEATURE_NAMES)
    full = np.zeros((n_windows, F), np.float32)
    for i, v in ip_windows.items():
        full[i] = v
    out = []
    for last in range(0, n_windows, stride):
        if last not in ip_windows:        # IP silent in the last window: no sample
            continue
        start = last - T + 1
        x = np.zeros((T, F), np.float32)
        x[max(0, -start):] = full[max(0, start):last + 1]
        out.append(x)
    return out


def process_file(path: str, T: int, stride: int):
    cls = os.path.basename(path).rsplit("__", 1)[-1].removesuffix(".pcap")
    if cls not in CLASSES:
        raise SystemExit(f"unknown class '{cls}': {path}")
    series, n = ip_series(path)
    lab = any(i.startswith("10.99.0.") for i in series)
    X, y = [], []
    for ip, s in series.items():
        label = cls if (not lab or ip == ATTACKER or cls == "normal") else "normal"
        for x in sequences(s, n, T, stride):
            X.append(x); y.append(CLASSES.index(label))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--output", required=True)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    X, y, g, names = [], [], [], []
    for d in a.dirs:
        for path in sorted(glob.glob(os.path.join(d, "**", "*.pcap"), recursive=True)):
            xs, ys = process_file(path, a.T, a.stride)
            X += xs; y += ys; g += [len(names)] * len(xs); names.append(os.path.basename(path))
            print(f"{os.path.basename(path):50s} {len(xs):6d} sequences", flush=True)
    X = np.stack(X); y = np.array(y, np.int64); g = np.array(g, np.int64)
    np.savez_compressed(a.output, X=X, y=y, group=g, files=np.array(names), classes=np.array(CLASSES),
                        features=np.array(FEATURE_NAMES))
    print("total", X.shape, "class counts:", {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))})


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

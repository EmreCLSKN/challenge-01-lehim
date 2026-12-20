#!/usr/bin/env python3
"""Runs the model on test-set/ and writes results.json (invoked by evaluate.sh).

Test set layout:
  test-set/classes.txt             class ids, one per line
  test-set/samples/<name>.pcap     each sample is a ~10 s header-only network capture
  test-set/labels.csv              file,label

Every sample goes through the same path as the live system: pcap -> 1 s windows -> per-source-IP features ->
sequence of the last 10 windows -> model. Sample prediction (IDS-level decision): among the attack classes that
raised an alert in at least `--min-windows` windows, the most frequent one; otherwise "normal".

Main metric: sample-level macro-F1 (classes may be imbalanced; every attack type matters equally).
Extra metrics: accuracy, false alarm rate on normal samples, per-class recall, IP-level false alarms (in attack
samples, any IP other than the attacker getting an alert, e.g. the responding victim), inference latency
(single inference, on the accelerator) and a CPU comparison on the same inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import Detector  # noqa: E402
from features import WindowAggregator  # noqa: E402
from pcapstream import PcapReader  # noqa: E402


def predict_sample(det: Detector, path: str, min_windows: int) -> tuple[str, int, int]:
    """-> (prediction, number of windows, number of distinct IPs alerted in at least min_windows windows)"""
    det.reset()
    votes = Counter()
    ip_alerts = Counter()
    n_windows = 0

    def on_window(w):
        nonlocal n_windows
        n_windows += 1
        for r in det.classify(w):
            votes[r["label"]] += 1
            ip_alerts[r["ip"]] += 1

    agg = WindowAggregator(1.0, on_window)
    with open(path, "rb") as f:
        for _ts, _o, _d, p in PcapReader(f):
            if p is not None:
                agg.add(p)
    agg.flush()
    alerted_ips = sum(n >= min_windows for n in ip_alerts.values())
    if votes:
        label, n = votes.most_common(1)[0]
        if n >= min_windows:
            return label, n_windows, alerted_ips
    return "normal", n_windows, alerted_ips


def macro_f1(y, p, classes):
    f1, recall = [], {}
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        if tp + fn:
            recall[c] = tp / (tp + fn)
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)), recall


def main():
    ap = argparse.ArgumentParser()
    # If SIGTERM (e.g. on a timeout) kills the process in the middle of a TIDL call, the TIOVX lock is never
    # released; the signal is turned into KeyboardInterrupt so the running inference finishes and the process
    # exits cleanly.
    def _sigterm(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)
    ap.add_argument("--test-set", required=True)
    ap.add_argument("--result", required=True, help="path of results.json")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--min-windows", type=int, default=2)
    ap.add_argument("--cpu-compare", type=int, default=1, help="1: also run the same test on the CPU")
    a = ap.parse_args()

    classes = [s.strip() for s in open(os.path.join(a.test_set, "classes.txt"), encoding="utf-8") if s.strip()]
    labels = {}
    with open(os.path.join(a.test_set, "labels.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            labels[r["file"]] = r["label"]
    sample_dir = os.path.join(a.test_set, "samples")
    names = sorted(n for n in os.listdir(sample_dir) if n in labels)

    def run(cpu: bool):
        det = Detector(a.model, a.threshold, force_cpu=cpu)
        y, p, windows, ips = [], [], 0, []
        t0 = time.perf_counter()
        for n in names:
            pred, k, nip = predict_sample(det, os.path.join(sample_dir, n), a.min_windows)
            y.append(labels[n]); p.append(pred); windows += k; ips.append(nip)
        duration = time.perf_counter() - t0
        return det, y, p, windows, duration, ips

    det, y, p, windows, duration, ips = run(cpu=False)
    attack_ips = [k for a_, k in zip(y, ips) if a_ != "normal"]
    f1, recall = macro_f1(y, p, classes)
    g = np.array(det.latency)
    normal = [b for a_, b in zip(y, p) if a_ == "normal"]
    extra = {
        "accuracy": round(float(np.mean([a_ == b for a_, b in zip(y, p)])), 4),
        "normal_false_alarm_rate": round(sum(b != "normal" for b in normal) / max(len(normal), 1), 4),
        # attack samples contain a single attacker: if more than one IP is alerted, the responding victim was
        # also taken for an attacker (on a real network: the device under attack raises an alarm)
        "victim_false_alarm_rate": round(sum(k > 1 for k in attack_ips) / max(len(attack_ips), 1), 4),
        "alerted_ips_per_normal_sample": round(float(np.mean([k for a_, k in zip(y, ips) if a_ == "normal"]
                                                             or [0])), 4),
        **{f"recall_{c}": round(v, 4) for c, v in recall.items()},
        "inferences": int(det.inferences),
        "windows": int(windows),
        "end_to_end_window_rate_hz": round(windows / duration, 1),
    }
    print(f"[{det.backend}] macro-F1 {f1:.4f}  accuracy {extra['accuracy']}  inferences {det.inferences}"
          f"  mean latency {g.mean():.3f} ms")
    if a.cpu_compare and det.backend.startswith("TIDL"):
        dc, yc, pc, _, _, _ = run(cpu=True)
        gc = np.array(dc.latency)
        f1c, _ = macro_f1(yc, pc, classes)
        extra.update({"cpu_macro_f1": round(f1c, 4), "cpu_latency_mean_ms": round(float(gc.mean()), 4),
                      "cpu_tidl_agreement": round(float(np.mean([x == z for x, z in zip(p, pc)])), 4)})
        print(f"[CPU] macro-F1 {f1c:.4f}  mean latency {gc.mean():.3f} ms")

    out_dir = os.path.dirname(os.path.abspath(a.result))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.csv"), "w", encoding="utf-8") as f:
        f.write("file,label,prediction\n")
        for n, a_, b in zip(names, y, p):
            f.write(f"{n},{a_},{b}\n")
    result = {
        "metric_name": "macro_f1",
        "metric_value": round(f1, 4),
        "fps": round(1000.0 / float(g.mean()), 1) if len(g) else None,
        "latency_mean_ms": round(float(g.mean()), 4) if len(g) else None,
        "latency_p95_ms": round(float(np.percentile(g, 95)), 4) if len(g) else None,
        "sample_count": len(names),
        "extra_metrics": extra,
    }
    result = {k: v for k, v in result.items() if v is not None}
    with open(a.result, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Jury evaluation: run the model on ``test-seti/`` and write ``sonuc.json``.

Main metric: keyword macro F1 over every clip under ``test-seti/sesler``. Clips of the
``diger`` (other speech) and ``gurultu`` (noise) classes count as false positives when a
keyword is reported for them.

Extra metrics: F1 per channel and C/N level, F1 on real recordings, false alarms per hour
on the long negative stream (with the same sliding window and smoothing as the live
pipeline), the miss rate at one false alarm per hour, and the latency split (log-mel on
the CPU, CNN on TIDL).

The output file names and the keys inside ``sonuc.json`` follow the competition format
(``olcum/README.md``) and are kept in Turkish.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
from model import SCORE_METHODS, KeywordModel  # noqa: E402

HOP_S = 0.25  # window hop of the live pipeline
SMOOTHING_WINDOWS = 2  # average the probabilities of the last 2 windows
REFRACTORY_S = 1.0  # wait after an alarm before the same keyword can fire again
METRIC_NAME = "anahtar_kelime_makro_F1"
NOT_KEYWORD = "kelime_degil"


def macro_f1(truth: np.ndarray, pred: np.ndarray, n_classes: int) -> tuple[float, list[float]]:
    """Return the macro F1 over classes ``0..n_classes-1`` and the per-class F1 list."""
    scores = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (truth == c))
        fp = np.sum((pred == c) & (truth != c))
        fn = np.sum((pred != c) & (truth == c))
        scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(scores)), scores


def alarm_score(p: np.ndarray, n_keywords: int, method: str = "max") -> float:
    """Alarm score of one probability vector.

    ``sum``: total probability of the keyword classes, i.e. ``1 - p_diger - p_gurultu``.
    ``max``: probability of the most likely keyword.
    """
    if method == "sum":
        return float(np.sum(p[:n_keywords]))
    if method == "max":
        return float(np.max(p[:n_keywords]))
    raise ValueError("method max veya sum olmalı")


def keyword_confidence(p: np.ndarray, n_keywords: int) -> float:
    """Conditional probability of the best keyword among the keywords (softmax models)."""
    total = float(np.sum(p[:n_keywords]))
    return float(np.max(p[:n_keywords])) / total if total > 0 else 0.0


def decide(p: np.ndarray, n_keywords: int, threshold: float, method: str = "max") -> int:
    """Return the most likely keyword if the alarm score passes the threshold, else K."""
    k = int(np.argmax(p[:n_keywords]))
    return k if alarm_score(p, n_keywords, method) >= threshold else n_keywords


class StreamSmoother:
    """Sliding-window decision with smoothing and a per-keyword refractory period.

    With ``consecutive > 1`` the same keyword has to pass the threshold in that many
    (smoothed) windows in a row before an alarm is raised (``meta.json`` "consecutive";
    1 keeps the original behaviour).
    """

    def __init__(
        self, n_keywords: int, threshold: float, consecutive: int = 1, method: str = "max"
    ) -> None:
        self.n_keywords = n_keywords
        self.threshold = threshold
        self.method = method
        self.history: list[np.ndarray] = []
        self.last_alarm: dict[int, float] = {}
        self.score = 0.0
        self.confidence = 0.0
        self.consecutive = max(1, int(consecutive))
        self.run_class: int | None = None
        self.run_length = 0

    def smoothed(self) -> np.ndarray:
        """Average probability vector of the windows in the history."""
        return np.mean(self.history, axis=0)

    def update(self, p: np.ndarray, t: float) -> tuple[int, float] | None:
        """Add the window that ends at ``t`` seconds; return ``(keyword, score)`` on an alarm."""
        self.history = (self.history + [p])[-SMOOTHING_WINDOWS:]
        mean = self.smoothed()
        k = decide(mean, self.n_keywords, self.threshold, self.method)
        self.score = alarm_score(mean, self.n_keywords, self.method)
        self.confidence = keyword_confidence(mean, self.n_keywords)
        if k < self.n_keywords and k == self.run_class:
            self.run_length += 1
        elif k < self.n_keywords:
            self.run_class, self.run_length = k, 1
        else:
            self.run_class, self.run_length = None, 0
        if (
            k < self.n_keywords
            and self.run_length >= self.consecutive
            and t - self.last_alarm.get(k, -1e9) >= REFRACTORY_S
        ):
            self.last_alarm[k] = t
            return k, self.score
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Modeli test setinde çalıştırır ve sonuc.json yazar."
    )
    parser.add_argument("--test-set", required=True, type=Path, help="test-seti/ klasörü")
    parser.add_argument("--output-dir", required=True, type=Path, help="çıktı klasörü")
    parser.add_argument("--model-dir", required=True, type=Path, help="model/ klasörü")
    parser.add_argument(
        "--score", choices=SCORE_METHODS, default=None, help="skor yöntemi (vars: meta.json)"
    )
    parser.add_argument(
        "--sensitive", action="store_true", help="sum yönteminde hassas eşiği kullan"
    )
    parser.add_argument(
        "--threshold", type=float, default=None, help="meta.json eşiğini geçersiz kılar"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="TIDL'i kullanma, yalnız CPU ile çalıştır"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the evaluation and write ``sonuc.json``, ``det.csv`` and ``ornekler.csv``."""
    args = parse_args(argv)
    test_root, out_dir = args.test_set, args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model = KeywordModel(
        args.model_dir, args.threshold, method=args.score, sensitive=args.sensitive, cpu=args.cpu
    )
    classes = (test_root / "siniflar.txt").read_text(encoding="utf-8").split()
    if classes != model.classes:
        sys.exit(f"test-seti sınıfları modelle uyuşmuyor: {classes} / {model.classes}")
    n_kw, threshold, method = model.n_keywords, model.threshold, model.method

    mel_ms: list[float] = []
    model_ms: list[float] = []

    def infer(audio: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        mel = dsp.log_mel(audio)
        t1 = time.perf_counter()
        scores = model.scores(mel)
        t2 = time.perf_counter()
        mel_ms.append((t1 - t0) * 1e3)
        model_ms.append((t2 - t1) * 1e3)
        return scores

    # Clips: (file, group, true class, predicted class, scores)
    rows: list[tuple[str, str, int, int, np.ndarray]] = []
    for class_idx, name in enumerate(classes):
        for path in sorted((test_root / "sesler" / name).glob("*.wav")):
            x, rate = dsp.read_wav(path)
            p = infer(dsp.resample(x, rate, dsp.AUDIO_RATE))
            match = re.match(r"(nfm|wfm)_snr(\d+)_", path.name)
            if match:
                group = f"{match.group(1)}_snr{match.group(2)}"
            else:
                group = "gercek" if path.name.startswith("gercek") else "diger"
            truth = min(class_idx, n_kw)
            rows.append(
                (f"{name}/{path.name}", group, truth, decide(p, n_kw, threshold, method), p)
            )
    if not rows:
        sys.exit("test-setinde ses bulunamadı")

    truth_arr = np.array([r[2] for r in rows])
    pred_arr = np.array([r[3] for r in rows])
    f1, class_f1 = macro_f1(truth_arr, pred_arr, n_kw)
    extra: dict[str, float | int] = {
        f"F1_{classes[c]}": round(v, 4) for c, v in enumerate(class_f1)
    }
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[1]].append(i)
    for group, idx in sorted(groups.items()):
        extra[f"F1_{group}"] = round(macro_f1(truth_arr[idx], pred_arr[idx], n_kw)[0], 4)
    negative = truth_arr == n_kw
    extra["klip_yanlis_kelime_orani"] = (
        round(float(np.mean(pred_arr[negative] < n_kw)), 4) if negative.any() else 0.0
    )
    extra["kelime_kacirma_orani"] = round(float(np.mean(pred_arr[~negative] == n_kw)), 4)

    # Stream: false alarms per hour at the model threshold, window scores for the DET sweep.
    stream_s, n_alarms, stream_scores = 0.0, 0, []
    for path in sorted((test_root / "akis").glob("*.wav")):
        x, rate = dsp.read_wav(path)
        x = dsp.resample(x, rate, dsp.AUDIO_RATE)
        smoother = StreamSmoother(n_kw, threshold, model.consecutive, method=method)
        n_window = int(dsp.AUDIO_RATE * dsp.WINDOW_S)
        hop = int(dsp.AUDIO_RATE * HOP_S)
        for start in range(0, len(x) - n_window + 1, hop):
            p = infer(x[start : start + n_window])
            if smoother.update(p, (start + n_window) / dsp.AUDIO_RATE):
                n_alarms += 1
            stream_scores.append(alarm_score(smoother.smoothed(), n_kw, method))
        stream_s += len(x) / dsp.AUDIO_RATE
    if stream_s:
        extra["yanlis_alarm_saat"] = round(n_alarms / (stream_s / 3600), 2)
        extra["akis_suresi_s"] = round(stream_s, 1)

    # DET: threshold sweep; miss rate (keyword clips) vs. false alarms per hour (stream).
    keyword_scores = np.array(
        [
            alarm_score(r[4], n_kw, "sum") if method == "sum" else r[4][r[2]]
            for r in rows
            if r[2] < n_kw
        ]
    )
    stream_arr = np.array(stream_scores)
    det = []
    first = 0.10 if model.model_type == "embedding" else 0.30
    for e in np.round(np.arange(first, 1.0, 0.02), 2):
        miss = float(np.mean(keyword_scores < e)) if len(keyword_scores) else 0.0
        if stream_s:
            crossings = float(np.sum((stream_arr[1:] >= e) & (stream_arr[:-1] < e)))
            crossings += float(stream_arr[:1].sum() >= e)
            fa = crossings / (stream_s / 3600)
        else:
            fa = 0.0
        det.append((e, miss, fa))
    with open(out_dir / "det.csv", "w") as f:
        f.write(
            "esik,kacirma_orani,yanlis_alarm_saat\n"
            + "".join(f"{e},{k:.4f},{fa:.2f}\n" for e, k, fa in det)
        )
    within = [d for d in det if d[2] <= 1.0]
    if within and stream_s:
        extra["kacirma_1FA_saat"] = round(min(d[1] for d in within), 4)
        # If the stream is shorter than an hour, "1 per hour" means zero alarms.
        extra["not_akis_kisa"] = int(stream_s < 3600)

    total_ms = np.array(mel_ms) + np.array(model_ms)
    extra.update(
        {
            "mel_cpu_ms": round(float(np.mean(mel_ms)), 3),
            "model_ms": round(float(np.mean(model_ms)), 3),
            "tidl": model.tidl,
            "esik": threshold,
            "skor_yontemi": int(method == "sum"),
            "ardisik": model.consecutive,
            "gomme_modeli": int(model.model_type == "embedding"),
        }
    )
    result = {
        "metrik_adi": METRIC_NAME,
        "metrik_degeri": round(f1, 4),
        "fps": round(1000.0 / float(np.mean(total_ms)), 2),
        "gecikme_ort_ms": round(float(np.mean(total_ms)), 3),
        "gecikme_p95_ms": round(float(np.percentile(total_ms, 95)), 3),
        "ornek_sayisi": len(rows),
        "ek_metrikler": extra,
    }
    (out_dir / "sonuc.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    def label(c: int) -> str:
        return classes[c] if c < n_kw else NOT_KEYWORD

    with open(out_dir / "ornekler.csv", "w", encoding="utf-8") as f:
        f.write("dosya,grup,gercek,tahmin," + ",".join(f"p_{c}" for c in classes) + "\n")
        for file, group, truth, pred, p in rows:
            probs = ",".join(f"{v:.4f}" for v in p)
            f.write(f"{file},{group},{label(truth)},{label(pred)},{probs}\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

"""Binary posture classification and offline evaluation."""

import time

import numpy as np
from gray_png import read_gray
from preprocessing import CLASSES, SIZE, tensor


POSTURE = "9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37"


class Posture:
    def __init__(self, model, artifacts=None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.profile = None
        if artifacts is None:
            self.session = ort.InferenceSession(
                str(model), opts, providers=["CPUExecutionProvider"]
            )
        else:
            from tidl_runtime import Profile, session

            self.session = session(ort, opts, model, artifacts)
            self.profile = Profile()
        self.providers = self.session.get_providers()
        if self.session.get_inputs()[0].shape != [1, 1, SIZE, SIZE] or self.session.get_outputs()[
            0
        ].shape != [1, len(CLASSES)]:
            raise ValueError("Unexpected ONNX signature")

    def predict(self, gray):
        z = self.session.run(["logits"], {"gray": tensor([gray])})[0][0]
        if self.profile is not None:
            self.profile.read(self.session)
        if not np.all(np.isfinite(z)):
            raise ValueError("Invalid logits")
        exp = np.exp(z - np.max(z))
        return exp / exp.sum()


def evaluate(folder, model, artifacts=None):
    labels = tuple((folder / "siniflar.txt").read_text().strip().splitlines())
    if labels != CLASSES:
        raise ValueError("Unexpected class order")
    runtime = Posture(model, artifacts)
    truth, pred, latency = [], [], []
    start = time.perf_counter()
    for c, name in enumerate(labels):
        files = sorted((folder / "goruntuler" / name).glob("*.png"))
        if not files:
            raise ValueError("Missing class or test image")
        for f in files:
            tic = time.perf_counter_ns()
            img = read_gray(f, SIZE)
            p = runtime.predict(img)
            truth.append(c)
            pred.append(int(p.argmax()))
            latency.append((time.perf_counter_ns() - tic) / 1e6)
    seconds = time.perf_counter() - start
    m = scores(truth, pred)
    if runtime.profile is not None:
        times = runtime.profile.times
        if len(times) != len(pred):
            raise RuntimeError("Incomplete hardware trace")
        m["tidl"] = dict(calls=len(times), p50_ms=float(np.median(times)),
                         p95_ms=float(np.percentile(times, 95)))
    return (
        dict(
            metrik_adi="Kırpılmış sığır duruşu dengeli doğruluk",
            metrik_degeri=m["balanced"],
            fps=round(len(pred) / seconds, 3),
            gecikme_ort_ms=round(float(np.mean(latency)), 6),
            gecikme_p95_ms=round(float(np.percentile(latency, 95)), 6),
            ornek_sayisi=len(pred),
            ek_metrikler=dict(makro_f1=m["macro_f1"], dogruluk=m["accuracy"]),
        ),
        m,
        runtime.providers,
    )


def scores(y, p):
    c = np.bincount(2 * np.asarray(y, dtype=int) + np.asarray(p, dtype=int), minlength=4).reshape(
        2, 2
    )
    rec = c.diagonal() / np.maximum(1, c.sum(1))
    f1 = 2 * c.diagonal() / np.maximum(1, c.sum(1) + c.sum(0))
    return dict(
        n=int(c.sum()),
        confusion=c.tolist(),
        accuracy=round(float(c.trace() / max(1, c.sum())), 5),
        balanced=round(float(rec.mean()), 5),
        macro_f1=round(float(f1.mean()), 5),
    )

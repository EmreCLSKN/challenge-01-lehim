"""Offline benchmark. Each sample is a new reference + inspection pair, not a cached id."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import cv2
import numpy as np

from core import Engine, ROOT, STATES, classify, prepare, read_bgr, THRESHOLD


def dataset_digest(folder):
    """Görüntü baytlarını ve etiketleri satır sonlarından bağımsız olarak özetle."""
    digest = hashlib.sha256()
    roots = (folder/"goruntuler", folder/"etiketler")
    files = [folder/"siniflar.txt"]
    for directory in roots:
        files.extend(sorted(p for p in directory.iterdir()
                            if p.suffix.lower() in {".jpg", ".png", ".txt"}))
    for file in files:
        raw = file.read_bytes()
        if file.suffix.lower() == ".txt":
            raw = b" ".join(raw.split())
        digest.update(file.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def samples(folder):
    if (folder/"siniflar.txt").read_text(encoding="utf-8").split() != list(STATES):
        raise ValueError("Sınıf sırası eşleşmiyor.")
    paths = sorted(p for p in (folder/"goruntuler").iterdir() if p.suffix.lower() in {".jpg", ".png"})
    if not paths:
        raise ValueError("Test çifti bulunamadı.")
    keys = {path.stem for path in paths}
    if len(keys) != len(paths) or keys != {p.stem for p in (folder/"etiketler").glob("*.txt")}:
        raise ValueError("Görüntüler ve etiketler bire bir eşleşmeli.")
    for path in paths:
        pair = read_bgr(path)
        if pair is None or pair.shape[1] * 3 != pair.shape[0] * 8:
            raise ValueError(f"Yan yana iki 4:3 görüntü gerekli. {path.name}")
        left, right = np.hsplit(pair, 2)
        truth = np.loadtxt(folder/"etiketler"/(path.stem+".txt"), dtype=float)
        if truth.shape != (12,) or not np.isin(truth, np.arange(4)).all():
            raise ValueError(f"Her çift için 12 geçerli etiket gerekli. {path.name}")
        yield path.stem, left, right, truth.astype(int)


def stats(true, pred):
    true, pred = np.array(true), np.array(pred)
    cm = np.bincount((4*true + pred).ravel(), minlength=16).reshape(4, 4)
    f1 = 2*cm.diagonal()/np.maximum(1, cm.sum(0) + cm.sum(1))
    bad, alarm = true.any(axis=1), pred.any(axis=1)
    return {
        "hata_makro_f1": float(f1[1:].mean()),
        **{f"f1_{k}": float(v) for k, v in zip(STATES, f1)},
        "tam_eslesme": float((true == pred).all(axis=1).mean()),
        "hatali_kit": int(bad.sum()), "kacan_kit": int((bad & ~alarm).sum()),
        "dogru_kit": int((~bad).sum()), "yanlis_alarm": int((~bad & alarm).sum()),
        "goz_dogruluk": float((pred == true).mean()),
    }, cm.tolist()


def pixels(grid):
    return prepare(grid).reshape(3, 3, 64, 4, 64).transpose(1, 3, 0, 2, 4).reshape(12, -1)


def baseline(ref, now, change=.115, occupied=.030):
    a, b = pixels(ref), pixels(now)
    delta = np.abs(a-b).mean(1)
    p, q = (1-a).mean(1) >= occupied, (1-b).mean(1) >= occupied
    return np.select([p & ~q, ~p & q, p & q & (delta >= change)], [1, 2, 3], default=0)


def evaluate(folder, target, backend="auto", model=None):
    engine = Engine(backend, model=model)
    for _ in range(5):
        engine.encode(np.full((288, 384, 3), 230, np.uint8))
    truth, output, timings, names, naive = [], [], [], [], []
    for key, ref, now, y in samples(folder):
        start = time.perf_counter_ns()
        reference = engine.encode(ref)
        encoded = engine.encode(now)
        labels, _ = classify(reference, encoded)
        timings.append((time.perf_counter_ns()-start)/1e6)
        truth.append(y)
        output.append(labels)
        names.append(key)
        naive.append(baseline(ref, now))
    meta, cm = stats(truth, output)
    base, _ = stats(truth, naive)
    secondary = dict(meta)
    secondary["piksel_makro_f1"] = base["hata_makro_f1"]
    for prefix, title in (("k", "cizim"), ("p", "fotograf")):
        mask = np.array([name.startswith(prefix) for name in names])
        if mask.any():
            subset, _ = stats(np.array(truth)[mask], np.array(output)[mask])
            secondary[title+"_makro_f1"] = subset["hata_makro_f1"]
            secondary[title+"_tam_eslesme"] = subset["tam_eslesme"]
    result = dict(metrik_adi="Hata makro F1", metrik_degeri=secondary.pop("hata_makro_f1"),
                  fps=1000./float(np.mean(timings)), gecikme_ort_ms=float(np.mean(timings)),
                  gecikme_p95_ms=float(np.percentile(timings, 95)), ornek_sayisi=len(names),
                  ek_metrikler=secondary)
    path = model or ROOT/"model"/"yerli-yerinde.onnx"
    details = {"motor": engine.name, "esik": THRESHOLD,
               "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "test_sha256": dataset_digest(folder),
               "sistem": platform.system(), "mimari": platform.machine(),
               "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
               "siniflar": STATES, "matris": cm,
               "tahminler": dict(zip(names, np.array(output).tolist()))}
    target.parent.mkdir(parents=True, exist_ok=True)
    for path, obj in [(target.with_name("ayrinti.json"), details), (target, result)]:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(engine.name, json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-seti", type=Path, default=ROOT/"test-seti")
    parser.add_argument("--sonuc", type=Path, default=Path("sonuc.json"))
    parser.add_argument("--backend", choices=["auto", "opencv", "tidl"], default="auto")
    parser.add_argument("--model", type=Path, help="Yeniden eğitilen ağı --backend opencv ile sınayın.")
    args = parser.parse_args()
    evaluate(args.test_seti, args.sonuc, args.backend, args.model)

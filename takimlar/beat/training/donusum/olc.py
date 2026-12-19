# dosya: olc.py — v1: küçültülmüş SAM3'ün orijinal SAM3'e göre ne kaybettiğini ölçer
#
# Referans = tam boy SAM3'ün etiketleri (1008x1008, 5 istem + ters istemler). Yani buradaki AP "gerçek doğruluk" değil,
# ORİJİNAL SAM3 İLE UYUM. Referansta 0.30-0.50 arası kararsız nesneler ne ödüllendirilir ne cezalandırılır.
# Görüntüler ikiye ayrılır: "secim" katman seçiminde kullanılır, "test" yalnız sonuç bildirmek için (farklı çekimler).
import json
import os
import random

import cv2
import numpy as np

DATA_DIR = r"D:\sam3-gemstone-veri"
REF_SCORE = 0.50
PER_SCENE = 30


def split_lists():
    names = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(DATA_DIR, "kareler")))
    groups = {("secim", "bahce"): lambda n: n.startswith("bahce_1374"), ("test", "bahce"): lambda n: n.startswith("bahce_1414"),
              ("secim", "koy"): lambda n: n.startswith("koy_0614"), ("test", "koy"): lambda n: n.startswith("koy_0634"),
              ("secim", "park"): lambda n: n.startswith("park_1544"),
              ("test", "park"): lambda n: n.startswith(("park_1534", "park_1584")),
              ("secim", "otoyol"): lambda n: n.startswith("otoyol") and int(n[-6:]) < 4500,
              ("test", "otoyol"): lambda n: n.startswith("otoyol") and int(n[-6:]) >= 4800,
              ("test", "yol"): lambda n: n.startswith("yol_"),
              ("secim", "karisik"): lambda n: n.startswith("karisik_tek") and sum(map(ord, n)) % 2 == 0,
              ("test", "karisik"): lambda n: n.startswith("karisik_tek") and sum(map(ord, n)) % 2 == 1}
    lists = {"secim": [], "test": []}
    for (part, scene), rule in groups.items():
        pool = [n for n in names if rule(n)]
        random.seed(5)
        lists[part] += sorted(random.sample(pool, min(PER_SCENE, len(pool))))
    return lists


def load_reference(name):
    with open(os.path.join(DATA_DIR, "sam3", name + ".json"), encoding="utf-8") as file:
        record = json.load(file)
    scale = np.array([record["genislik"], record["yukseklik"]] * 2, np.float64)
    rows = [(o["sinif"], o["skor"], *(np.array(o["kutu"]) / scale)) for o in record["nesneler"]]
    return np.array(rows, np.float64).reshape(-1, 6)


def iou_matrix(first, second):
    left_top = np.maximum(first[:, None, :2], second[None, :, :2])
    right_bottom = np.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = np.prod(np.clip(right_bottom - left_top, 0, None), -1)
    area = lambda b: np.prod(b[:, 2:] - b[:, :2], -1)
    return inter / (area(first)[:, None] + area(second)[None] - inter + 1e-12)


def average_precision(per_image, label, iou_threshold=0.5):
    """per_image: [(tahminler, referans)]; satırlar [sinif, skor, x1, y1, x2, y2]. AP@0.5 ile 0.5 skorda kesinlik/anma."""
    records, total = [], 0
    for predictions, reference in per_image:
        predictions = predictions[predictions[:, 0] == label]
        predictions = predictions[np.argsort(-predictions[:, 1])]
        reference = reference[reference[:, 0] == label]
        sure, unsure = reference[reference[:, 1] >= REF_SCORE], reference[reference[:, 1] < REF_SCORE]
        total += len(sure)
        used = np.zeros(len(sure), bool)
        overlap = iou_matrix(predictions[:, 2:], sure[:, 2:]) if len(sure) and len(predictions) else np.zeros((len(predictions), 0))
        ignored = iou_matrix(predictions[:, 2:], unsure[:, 2:]) if len(unsure) and len(predictions) else np.zeros((len(predictions), 0))
        for row in range(len(predictions)):
            candidates = np.where(used, 0, overlap[row]) if len(sure) else np.zeros(0)
            if len(candidates) and candidates.max() >= iou_threshold:
                used[candidates.argmax()] = True
                records.append((predictions[row, 1], 1))
            elif ignored.shape[1] and ignored[row].max() >= iou_threshold:
                continue
            else:
                records.append((predictions[row, 1], 0))
    if not total or not records:
        return 0.0, 0.0, 0.0, total
    records = np.array(sorted(records, key=lambda item: -item[0]))
    hits = np.cumsum(records[:, 1])
    recall, precision = hits / total, hits / np.arange(1, len(records) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.mean([envelope[recall >= level].max() if (recall >= level).any() else 0 for level in np.linspace(0, 1, 101)]))
    at_half = int((records[:, 0] >= 0.5).sum())
    return ap, float(precision[at_half - 1]) if at_half else 0.0, float(recall[at_half - 1]) if at_half else 0.0, total


def simple_nms(rows, threshold=0.6):
    rows = rows[np.argsort(-rows[:, 1])]
    keep = []
    for index in range(len(rows)):
        if not keep or iou_matrix(rows[index:index + 1, 2:], rows[keep][:, 2:]).max() <= threshold:
            keep.append(index)
    return rows[keep]


def to_rows(scores, boxes, floor=0.05):
    """Model çıktısı -> [sinif, skor, x1, y1, x2, y2] satırları (0-1 aralığı)."""
    rows = []
    for label in range(scores.shape[0]):
        chosen = scores[label] > floor
        part = np.column_stack([np.full(chosen.sum(), label), scores[label][chosen], boxes[label][chosen]])
        rows.append(simple_nms(part) if len(part) else part)
    return np.concatenate(rows).reshape(-1, 6)


def evaluate(predict, names, images=None):
    """predict(bgr) -> satırlar. Sonuç: sınıf başına (AP50, kesinlik, anma, adet)."""
    per_image = [(predict(images[n] if images else cv2.imread(os.path.join(DATA_DIR, "kareler", n + ".jpg"))), load_reference(n))
                 for n in names]
    return average_precision(per_image, 0), average_precision(per_image, 1)

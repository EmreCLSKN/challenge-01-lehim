# dosya: 4_katman_at.py — v1: hangi SAM3 kodlayıcı katmanları çıkarılabilir? (eğitim yok, yalnız ölçüm)
#
# Her adımda kalan katmanların her biri tek tek çıkarılıp denenir; orijinal SAM3 ile uyumu en az düşüren kalıcı çıkarılır.
# Ölçüt: insan ve araç AP50 ortalaması. Yalnız "secim" listesi kullanılır; sonuç ayrıca "test" listesinde bildirilir.
import argparse
import importlib
import json
import os
import time

import cv2

import olc
from sam3_hafif import LightSam3

trial = importlib.import_module("3_cozunurluk_dene")


def mean_ap(result):
    return (result[0][0] + result[1][0]) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--izgara", default="48x48", help="dikey x yatay parça")
    parser.add_argument("--en-cok", type=int, default=12)
    parser.add_argument("--adim", type=int, default=2, help="arama için her n görüntüden biri")
    args = parser.parse_args()
    grid = tuple(int(v) for v in args.izgara.split("x"))
    lists = olc.split_lists()
    images = {n: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", n + ".jpg")) for n in lists["secim"] + lists["test"]}
    search = lists["secim"][::args.adim]
    model = LightSam3(*grid)
    predict = trial.make_predict(model)

    def measure(title, names, dropped):
        model.drop(dropped)
        started = time.time()
        result = olc.evaluate(predict, names, images)
        trial.report(title, result, time.time() - started, len(names))
        return result

    measure("SECIM tam 32 katman", lists["secim"], []), measure("TEST  tam 32 katman", lists["test"], [])
    dropped, path = [], []
    candidates = list(range(32))
    while len(dropped) < args.en_cok:
        scores = {}
        for layer in candidates:
            model.drop(dropped + [layer])
            scores[layer] = mean_ap(olc.evaluate(predict, search, images))
        ranking = sorted(scores, key=scores.get, reverse=True)
        print("  sıralama:", [(l, round(scores[l] * 100, 1)) for l in ranking[:8]], "...", [(l, round(scores[l] * 100, 1)) for l in ranking[-4:]], flush=True)
        dropped.append(ranking[0])
        # İlk turda çok zarar veren katmanlar sonraki turlarda denenmez (süre)
        if len(dropped) == 1:
            candidates = ranking[:20]
        candidates = [l for l in candidates if l not in dropped]
        result = measure(f"TEST  -{len(dropped)} katman {dropped[-1]}", lists["test"], dropped)
        path.append({"atilan": list(dropped), "test_ap": [result[0][0], result[1][0]]})
        with open(os.path.join(olc.DATA_DIR, f"katman_{args.izgara}.json"), "w") as file:
            json.dump(path, file)

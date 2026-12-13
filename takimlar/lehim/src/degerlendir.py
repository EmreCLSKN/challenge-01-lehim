#!/usr/bin/env python3
"""IDRAK - test-seti/ uzerinde nesne tespiti degerlendirmesi.

Model T3 Gemstone O1'in C7x/MMA yapay zeka hizlandiricisinda (TIDL, ONNX Runtime
TIDLExecutionProvider) calisir. Basarim metrigi COCO yontemiyle (101 noktali
interpolasyon) hesaplanan mAP@0.5'tir; mAP@0.5:0.95, kesinlik ve duyarlilik ek metriktir.

Kullanim (root, /opt/t3-edgeai-env yuklu):
  python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parent.parent
TIDL = "TIDLExecutionProvider"
SAAT = time.perf_counter


# ---------------------------------------------------------------- model
class Model:
    def __init__(self, model_dizini: Path, cekirdek: int = 1):
        ayar = json.loads((model_dizini / "model.json").read_text(encoding="utf-8"))
        self.boyut = int(ayar["girdi_boyutu"])
        self.dolgu = int(ayar.get("dolgu_rengi", 114))
        self.siniflar = ayar["siniflar"]
        if TIDL not in ort.get_available_providers():
            raise SystemExit("TIDLExecutionProvider yok: betigi root olarak ve "
                             "/opt/t3-edgeai-env yuklu calistirin.")
        secenek = {"artifacts_folder": str(model_dizini / ayar["artifacts"]),
                   "tidl_tools_path": "null", "core_number": str(cekirdek)}
        so = ort.SessionOptions()
        self.oturum = ort.InferenceSession(str(model_dizini / ayar["onnx"]), sess_options=so,
                                           providers=[(TIDL, secenek)])
        if self.oturum.get_providers()[0] != TIDL:
            raise SystemExit("Model TIDL hizlandiricisinda acilamadi")
        self.girdi = self.oturum.get_inputs()[0].name
        self.ciktilar = [o.name for o in self.oturum.get_outputs()]

    def on_isle(self, goruntu):
        # Oran korunarak kucultulur, sag/alt gri dolgu (YOLOX egitimiyle ayni). BGR, NCHW, uint8.
        h, w = goruntu.shape[:2]
        oran = self.boyut / max(h, w)
        k = cv2.resize(goruntu, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_LINEAR)
        t = np.full((1, 3, self.boyut, self.boyut), self.dolgu, np.uint8)
        t[0, :, :k.shape[0], :k.shape[1]] = k.transpose(2, 0, 1)
        return t, oran

    def cikar(self, tensor):
        return self.oturum.run(self.ciktilar, {self.girdi: tensor})

    @staticmethod
    def son_isle(sonuc, oran, w, h):
        kutular, etiketler = sonuc[0], sonuc[1]
        kutular = np.asarray(kutular).reshape(-1, 5).astype(np.float64)
        etiketler = np.asarray(etiketler).reshape(-1).astype(np.int64)
        tut = (kutular[:, 4] > 0) & (etiketler >= 0)
        kutular, etiketler = kutular[tut], etiketler[tut]
        kutular[:, :4] /= oran
        kutular[:, [0, 2]] = kutular[:, [0, 2]].clip(0, w)
        kutular[:, [1, 3]] = kutular[:, [1, 3]].clip(0, h)
        tut = (kutular[:, 2] > kutular[:, 0]) & (kutular[:, 3] > kutular[:, 1])
        return kutular[tut], etiketler[tut]


# ---------------------------------------------------------------- test seti
def test_setini_oku(dizin: Path):
    siniflar = [s.strip() for s in (dizin / "siniflar.txt").read_text(encoding="utf-8").splitlines()
                if s.strip()]
    ornekler = []
    for g in sorted((dizin / "goruntuler").iterdir()):
        if g.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        e = dizin / "etiketler" / (g.stem + ".txt")
        satirlar = e.read_text(encoding="utf-8").split("\n") if e.exists() else []
        kutular = []
        for s in satirlar:
            p = s.split()
            if len(p) == 5:
                kutular.append([int(p[0])] + [float(x) for x in p[1:]])
        ornekler.append((g, np.array(kutular, np.float64).reshape(-1, 5)))
    return siniflar, ornekler


def yolo_to_xyxy(etiket, w, h):
    c, xm, ym, gw, gh = etiket.T
    return c.astype(np.int64), np.stack([(xm - gw / 2) * w, (ym - gh / 2) * h,
                                         (xm + gw / 2) * w, (ym + gh / 2) * h], 1)


# ---------------------------------------------------------------- metrik
def iou(kutu, kutular):
    x1 = np.maximum(kutu[0], kutular[:, 0]); y1 = np.maximum(kutu[1], kutular[:, 1])
    x2 = np.minimum(kutu[2], kutular[:, 2]); y2 = np.minimum(kutu[3], kutular[:, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])
    b = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    return kes / np.maximum(a + b - kes, 1e-12)


def ap_101(dogru, puan, gt_sayisi):
    """COCO (pycocotools) yontemi: 101 esit aralikli duyarlilik noktasinda kesinlik zarfi."""
    if gt_sayisi == 0:
        return None
    if len(puan) == 0:
        return 0.0
    sira = np.argsort(-np.asarray(puan), kind="mergesort")
    d = np.asarray(dogru, np.float64)[sira]
    tp, fp = np.cumsum(d), np.cumsum(1 - d)
    duyarlilik = tp / gt_sayisi
    kesinlik = tp / np.maximum(tp + fp, np.spacing(1))
    for i in range(len(kesinlik) - 1, 0, -1):
        kesinlik[i - 1] = max(kesinlik[i - 1], kesinlik[i])
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(duyarlilik, noktalar, side="left")
    q = np.zeros(101)
    gecerli = idx < len(kesinlik)
    q[gecerli] = kesinlik[idx[gecerli]]
    return float(q.mean())


def eslestir(tahmin_kutu, tahmin_puan, gt_kutu, esik):
    """Bir goruntu ve bir sinif icin: puana gore sirali her tahmin, eslesmemis en iyi GT'ye."""
    dogru = np.zeros(len(tahmin_puan))
    kullanildi = np.zeros(len(gt_kutu), bool)
    for i in np.argsort(-tahmin_puan, kind="mergesort"):
        if len(gt_kutu) == 0:
            break
        o = iou(tahmin_kutu[i], gt_kutu)
        o[kullanildi] = -1
        j = int(np.argmax(o))
        if o[j] >= esik:
            kullanildi[j] = True
            dogru[i] = 1
    return dogru


def map_hesapla(kayitlar, sinif_sayisi, esikler):
    """kayitlar: (gt_sinif, gt_kutu, tahmin_sinif, tahmin_kutu, tahmin_puan) listesi."""
    sonuc = {}
    for esik in esikler:
        aplar = []
        for c in range(sinif_sayisi):
            dogru, puan, gt_n = [], [], 0
            for gs, gk, ts, tk, tp in kayitlar:
                g = gk[gs == c]; m = ts == c
                gt_n += len(g)
                dogru.extend(eslestir(tk[m], tp[m], g, esik)); puan.extend(tp[m])
            ap = ap_101(dogru, puan, gt_n)
            if ap is not None:
                aplar.append((c, ap))
        sonuc[esik] = aplar
    return sonuc


# ---------------------------------------------------------------- ana akis
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--test-seti", type=Path, default=KOK / "test-seti")
    a.add_argument("--model", type=Path, default=KOK / "model")
    a.add_argument("--sonuc", type=Path, required=True)
    a.add_argument("--tahminler", type=Path)
    a.add_argument("--isinma", type=int, default=5)
    a.add_argument("--cekirdek", type=int, default=1, help="C7x cekirdegi (AM67A: 1 veya 2)")
    arg = a.parse_args()

    test_siniflari, ornekler = test_setini_oku(arg.test_seti)
    if not ornekler:
        raise SystemExit("test-seti/goruntuler bos")
    model = Model(arg.model, arg.cekirdek)
    # Model sinifi -> test seti sinifi (ada gore). Test setinde olmayan siniflar yok sayilir.
    eslem = {i: test_siniflari.index(ad) for i, ad in enumerate(model.siniflar) if ad in test_siniflari}
    eksik = [s for s in test_siniflari if s not in model.siniflar]
    if eksik:
        raise SystemExit(f"Modelde olmayan test sinifi: {eksik}")

    ilk = cv2.imread(str(ornekler[0][0]))
    t, _ = model.on_isle(ilk)
    for _ in range(arg.isinma):
        model.cikar(t)

    kayitlar, tahmin_json, ucdan_uca, cikarim = [], {}, [], []
    t_bas = SAAT()
    for yol, etiket in ornekler:
        t0 = SAAT()
        g = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if g is None:
            raise SystemExit(f"Goruntu okunamadi: {yol}")
        h, w = g.shape[:2]
        tensor, oran = model.on_isle(g)
        t1 = SAAT()
        sonuc = model.cikar(tensor)
        t2 = SAAT()
        kutu, etk = model.son_isle(sonuc, oran, w, h)
        secili = np.array([e in eslem for e in etk], bool)
        kutu, etk = kutu[secili], np.array([eslem[e] for e in etk[secili]], np.int64)
        t3 = SAAT()
        ucdan_uca.append((t3 - t0) * 1e3)
        cikarim.append((t2 - t1) * 1e3)
        gs, gk = yolo_to_xyxy(etiket, w, h)
        kayitlar.append((gs, gk, etk, kutu[:, :4], kutu[:, 4]))
        tahmin_json[yol.name] = [[int(c), *[round(float(v), 2) for v in b[:4]], round(float(b[4]), 4)]
                                 for c, b in zip(etk, kutu)]
    toplam = SAAT() - t_bas

    esikler = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    aplar = map_hesapla(kayitlar, len(test_siniflari), esikler)
    map50 = float(np.mean([ap for _, ap in aplar[0.5]])) if aplar[0.5] else 0.0
    map5095 = float(np.mean([np.mean([ap for _, ap in aplar[e]]) for e in esikler if aplar[e]]))

    # Model ciktisindaki guven esiginde kesinlik/duyarlilik (IoU 0.5)
    tp = fp = gt_top = 0
    for gs, gk, ts, tk, tpuan in kayitlar:
        gt_top += len(gk)
        for c in np.unique(np.concatenate([gs, ts])):
            d = eslestir(tk[ts == c], tpuan[ts == c], gk[gs == c], 0.5)
            tp += d.sum(); fp += len(d) - d.sum()
    sinif_ap = {test_siniflari[c]: round(ap, 4) for c, ap in aplar[0.5]}

    u = np.array(ucdan_uca); c = np.array(cikarim)
    rapor = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(len(ornekler) / toplam, 2),
        "gecikme_ort_ms": round(float(u.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(u, 95)), 2),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(map5095, 4),
            "kesinlik@0.5": round(tp / max(tp + fp, 1), 4),
            "duyarlilik@0.5": round(tp / max(gt_top, 1), 4),
            "hizlandirici_cikarim_ort_ms": round(float(c.mean()), 2),
            "hizlandirici_cikarim_p95_ms": round(float(np.percentile(c, 95)), 2),
            **{f"AP@0.5/{k}": v for k, v in sinif_ap.items() if len(sinif_ap) <= 10},
        },
    }
    arg.sonuc.parent.mkdir(parents=True, exist_ok=True)
    arg.sonuc.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    if arg.tahminler:
        arg.tahminler.write_text(json.dumps({"siniflar": test_siniflari, "kutular_xyxy_puan": tahmin_json},
                                            ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

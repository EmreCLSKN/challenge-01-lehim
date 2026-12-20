"""Jüri değerlendirmesi.

Ana metrik: anahtar kelime makro F1 (test-seti/sesler altındaki bütün klipler; 'diger' ve
'gurultu' klipleri, yanlışlıkla kelime denirse yanlış pozitif sayılır).
Ek metrikler: kanal ve C/N seviyesine göre F1, gerçek kayıtlarda F1, uzun negatif akışta
saatlik yanlış alarm (canlı hattaki kayan pencere ve yumuşatma ile aynı mantık), gecikme
ayrımı (log-mel CPU'da, CNN TIDL'de).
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
from model import KelimeModeli  # noqa: E402

ADIM_S = 0.25          # canlı hatta pencere kaydırma
YUMUSAT = 2            # son 2 pencerenin olasılık ortalaması
SUSKU_S = 1.0          # bir alarmdan sonra aynı kelime için bekleme


def f1_makro(gercek, tahmin, K):
    f = []
    for c in range(K):
        tp = np.sum((tahmin == c) & (gercek == c))
        fp = np.sum((tahmin == c) & (gercek != c))
        fn = np.sum((tahmin != c) & (gercek == c))
        f.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f)), f


def alarm_skoru(p, K, yontem="max"):
    if yontem == "toplam":
        return float(np.sum(p[:K]))
    if yontem == "max":
        return float(np.max(p[:K]))
    raise ValueError("yontem max veya toplam olmalı")


def kelime_guveni(p, K):
    """Hedef kelimeler içindeki koşullu olasılık (softmax modelleri)."""
    toplam = float(np.sum(p[:K]))
    return float(np.max(p[:K])) / toplam if toplam > 0 else 0.0


def karar(p, K, esik, yontem="max"):
    """Alarm skoru eşiği geçerse en olası kelime, aksi halde K."""
    k = int(np.argmax(p[:K]))
    return k if alarm_skoru(p, K, yontem) >= esik else K


class Yumusatici:
    """Kayan pencere kararı. ardisik > 1: aynı kelime art arda o kadar (yumuşatılmış) pencerede
    eşiği geçmeden alarm verilmez (meta.json 'ardisik'; yoksa 1 = eski davranış)."""

    def __init__(self, K, esik, ardisik=1, yontem="max"):
        self.K, self.esik, self.gecmis, self.son = K, esik, [], {}
        self.yontem, self.skor, self.guven = yontem, 0.0, 0.0
        self.ardisik, self.seri_k, self.seri_n = max(1, int(ardisik)), None, 0

    def ekle(self, p, t):
        self.gecmis = (self.gecmis + [p])[-YUMUSAT:]
        ort = np.mean(self.gecmis, axis=0)
        k = karar(ort, self.K, self.esik, self.yontem)
        self.skor = alarm_skoru(ort, self.K, self.yontem)
        self.guven = kelime_guveni(ort, self.K)
        if k < self.K and k == self.seri_k:
            self.seri_n += 1
        else:
            self.seri_k, self.seri_n = (k, 1) if k < self.K else (None, 0)
        if k < self.K and self.seri_n >= self.ardisik and t - self.son.get(k, -1e9) >= SUSKU_S:
            self.son[k] = t
            return k, self.skor
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--model-dizini", required=True)
    ap.add_argument("--skor", choices=["max", "toplam"], default=None)
    ap.add_argument("--hassas", action="store_true", help="toplam yönteminde hassas eşik")
    ap.add_argument("--esik", type=float, default=None, help="meta eşiğini geçersiz kılar")
    a = ap.parse_args()

    kok, cikti = Path(a.test_seti), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    km = KelimeModeli(a.model_dizini, a.esik, yontem=a.skor, hassas=a.hassas)
    siniflar = (kok / "siniflar.txt").read_text(encoding="utf-8").split()
    if siniflar != km.siniflar:
        sys.exit(f"test-seti sınıfları modelle uyuşmuyor: {siniflar} / {km.siniflar}")
    K, esik, tidl = km.K, km.esik, km.tidl

    def cikar(ses):
        t0 = time.perf_counter()
        m = dsp.log_mel(ses)
        t1 = time.perf_counter()
        sk = km.skor(m)
        t2 = time.perf_counter()
        return sk, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    satirlar, t_mel, t_mod = [], [], []
    for ci, s in enumerate(siniflar):
        for p in sorted((kok / "sesler" / s).glob("*.wav")):
            x, fs = dsp.wav_oku(p)
            pr, tm, tn = cikar(dsp.yeniden_ornekle(x, fs, dsp.FS_SES))
            t_mel.append(tm); t_mod.append(tn)
            m = re.match(r"(nfm|wfm)_snr(\d+)_", p.name)
            grup = f"{m.group(1)}_snr{m.group(2)}" if m else ("gercek" if p.name.startswith("gercek") else "diger")
            satirlar.append((f"{s}/{p.name}", grup, min(ci, K), karar(pr, K, esik, km.yontem), pr))
    if not satirlar:
        sys.exit("test-setinde ses bulunamadı")

    g = np.array([r[2] for r in satirlar]); t = np.array([r[3] for r in satirlar])
    f1, sinif_f1 = f1_makro(g, t, K)
    ek = {f"F1_{siniflar[c]}": round(v, 4) for c, v in enumerate(sinif_f1)}
    gruplar = defaultdict(list)
    for i, r in enumerate(satirlar):
        gruplar[r[1]].append(i)
    for grup, idx in sorted(gruplar.items()):
        ek[f"F1_{grup}"] = round(f1_makro(g[idx], t[idx], K)[0], 4)
    neg = g == K
    ek["klip_yanlis_kelime_orani"] = round(float(np.mean(t[neg] < K)), 4) if neg.any() else 0.0
    ek["kelime_kacirma_orani"] = round(float(np.mean(t[~neg] == K)), 4)

    # akış: saatlik yanlış alarm (model eşiğinde) ve DET için pencere skorları
    toplam_s, alarm, akis_skor = 0.0, 0, []
    for p in sorted((kok / "akis").glob("*.wav")):
        x, fs = dsp.wav_oku(p)
        x = dsp.yeniden_ornekle(x, fs, dsp.FS_SES)
        y = Yumusatici(K, esik, km.meta.get("ardisik", 1), yontem=km.yontem)
        n1, adim = int(dsp.FS_SES * dsp.SURE_S), int(dsp.FS_SES * ADIM_S)
        for b in range(0, len(x) - n1 + 1, adim):
            pr, tm, tn = cikar(x[b:b + n1])
            t_mel.append(tm); t_mod.append(tn)
            if y.ekle(pr, (b + n1) / dsp.FS_SES):
                alarm += 1
            akis_skor.append(alarm_skoru(np.mean(y.gecmis, axis=0), K, km.yontem))
        toplam_s += len(x) / dsp.FS_SES
    if toplam_s:
        ek["yanlis_alarm_saat"] = round(alarm / (toplam_s / 3600), 2)
        ek["akis_suresi_s"] = round(toplam_s, 1)

    # DET: eşik taraması; kaçırma oranı (kelime klipleri) - saatlik yanlış alarm (akış)
    kel_skor = np.array([alarm_skoru(r[4], K, "toplam") if km.yontem == "toplam"
                         else r[4][r[2]] for r in satirlar if r[2] < K])
    akis_skor = np.array(akis_skor)
    det = []
    for e in np.round(np.arange(0.10 if km.tur == "gomme" else 0.30, 1.0, 0.02), 2):
        kac = float(np.mean(kel_skor < e)) if len(kel_skor) else 0.0
        fa = (float(np.sum((akis_skor[1:] >= e) & (akis_skor[:-1] < e))) + float(akis_skor[:1].sum() >= e)) / (toplam_s / 3600) if toplam_s else 0.0
        det.append((e, kac, fa))
    with open(cikti / "det.csv", "w") as f:
        f.write("esik,kacirma_orani,yanlis_alarm_saat\n" + "".join(f"{e},{k:.4f},{fa:.2f}\n" for e, k, fa in det))
    uygun = [d for d in det if d[2] <= 1.0]
    if uygun and toplam_s:
        ek["kacirma_1FA_saat"] = round(min(d[1] for d in uygun), 4)
        ek["not_akis_kisa"] = int(toplam_s < 3600)   # akış 1 saatten kısaysa '1/saat' = sıfır alarm

    toplam = np.array(t_mel) + np.array(t_mod)
    ek.update({"mel_cpu_ms": round(float(np.mean(t_mel)), 3), "model_ms": round(float(np.mean(t_mod)), 3),
               "tidl": tidl, "esik": esik, "skor_yontemi": int(km.yontem == "toplam"),
               "ardisik": int(km.meta.get("ardisik", 1)),
               "gomme_modeli": int(km.tur == "gomme")})
    sonuc = {"metrik_adi": "anahtar_kelime_makro_F1", "metrik_degeri": round(f1, 4),
             "fps": round(1000.0 / float(np.mean(toplam)), 2),
             "gecikme_ort_ms": round(float(np.mean(toplam)), 3),
             "gecikme_p95_ms": round(float(np.percentile(toplam, 95)), 3),
             "ornek_sayisi": len(satirlar), "ek_metrikler": ek}
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(cikti / "ornekler.csv", "w", encoding="utf-8") as f:
        f.write("dosya,grup,gercek,tahmin," + ",".join(f"p_{s}" for s in siniflar) + "\n")
        for d, gr, gg, tt, pr in satirlar:
            f.write(f"{d},{gr},{siniflar[gg] if gg < K else 'kelime_degil'},{siniflar[tt] if tt < K else 'kelime_degil'},"
                    + ",".join(f"{v:.4f}" for v in pr) + "\n")
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

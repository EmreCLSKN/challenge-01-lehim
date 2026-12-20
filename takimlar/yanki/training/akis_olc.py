"""Uzun akışta saatlik yanlış alarm, C/N'e göre dağılımı, (kelime eklenmiş akışta) yakalama oranı; eşik ayarı.

Karar kuralı canlı hatla aynıdır (training/degerlendir.py Yumusatici: 0.25 s adım, 2 pencere ortalaması,
'ardisik' pencere şartı, 1 s susku).

  python3 training/akis_olc.py --model model --akis akislar/test_60dk.wav
  python3 training/akis_olc.py --model model --akis akislar/ayar_120dk.wav --ayarla --hedef-fa 1 --ardisik 2
      # --ayarla: seçili yöntemin eşiğini ('esik' / 'esik_toplam') ve 'ardisik' alanını yazar
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
from degerlendir import ADIM_S, Yumusatici  # noqa: E402
from model import KelimeModeli  # noqa: E402


def pencere_skorlari(km: KelimeModeli, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n1, adim = int(dsp.FS_SES * dsp.SURE_S), int(dsp.FS_SES * ADIM_S)
    bas = np.arange(0, max(1, len(x) - n1 + 1), adim)
    P = np.stack([km.skor(dsp.log_mel(x[b:b + n1])) for b in bas])
    return bas / dsp.FS_SES, P


def alarmlar(t, P, K, esik, ardisik, yontem="max"):
    y = Yumusatici(K, esik, ardisik, yontem=yontem)
    out = []
    for ti, p in zip(t, P):
        r = y.ekle(p, ti)
        if r:
            out.append((ti, r[0]))
    return out


def olc(t, P, K, esik, ardisik, bolutler, siniflar, yontem="max"):
    """FA/saat (kelime bölütleri dışı), C/N ve kanala göre FA, kelime yakalama oranı."""
    al = alarmlar(t, P, K, esik, ardisik, yontem=yontem)
    kel = {i: b[3] for i, b in enumerate(bolutler) if b[2] == "kelime"} if bolutler else {}
    yakalanan, fa = set(), []
    for ti, k in al:
        merkez = int((ti + 0.5) // 1)
        yakin = [i for i in (merkez - 1, merkez, merkez + 1) if i in kel and abs(ti - i) <= 0.75]
        if yakin:
            for i in yakin:
                if kel[i] == siniflar[k]:
                    yakalanan.add(i)
            continue
        fa.append((ti, k))
    neg_s = (len(bolutler) - len(kel)) if bolutler else (t[-1] + 1.0 if len(t) else 0.0)
    sonuc = {"fa_saat": len(fa) / (neg_s / 3600) if neg_s else 0.0, "fa_sayi": len(fa), "neg_dk": neg_s / 60,
             "fa_sinif": {siniflar[k]: sum(1 for _, kk in fa if kk == k) for k in range(K)}}
    if kel:
        sonuc["yakalama"] = len(yakalanan) / len(kel)
        sonuc["kelime_bolut"] = len(kel)
    if bolutler:
        sure, sayi = defaultdict(float), defaultdict(int)
        for b in bolutler:
            if b[2] != "kelime":
                sure[f"{b[0]}_{int(b[1])}dB"] += 1.0
        for ti, _ in fa:
            i = min(len(bolutler) - 1, int((ti + 0.5) // 1))
            sayi[f"{bolutler[i][0]}_{int(bolutler[i][1])}dB"] += 1
        sonuc["fa_saat_kosul"] = {g: round(sayi[g] / (s / 3600), 1) for g, s in sorted(sure.items()) if s >= 60}
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--akis", required=True, help="virgülle birden çok wav olabilir")
    ap.add_argument("--esik", type=float, default=None)
    ap.add_argument("--ardisik", type=int, default=None)
    ap.add_argument("--ayarla", action="store_true")
    ap.add_argument("--hedef-fa", type=float, default=1.0)
    ap.add_argument("--json", default=None, help="sonucu bu dosyaya yaz")
    a = ap.parse_args()
    km = KelimeModeli(a.model)
    K, siniflar = km.K, km.siniflar
    esik = km.esik if a.esik is None else a.esik
    ardisik = km.meta.get("ardisik", 1) if a.ardisik is None else a.ardisik

    T, PP, BB, kayma = [], [], [], 0.0
    for yol in a.akis.split(","):
        x, fs = dsp.wav_oku(yol)
        x = dsp.yeniden_ornekle(x, fs, dsp.FS_SES)
        js = Path(yol).with_suffix(".json")
        bol = json.loads(js.read_text())["bolutler"] if js.exists() else []
        t, P = pencere_skorlari(km, x)
        T.append(t + kayma); PP.append(P); BB += bol
        kayma += len(x) / dsp.FS_SES
    t, P = np.concatenate(T), np.concatenate(PP)
    print(f"akış {kayma / 60:.1f} dk, {len(t)} pencere, model {a.model} (tidl={km.tidl})")

    if a.ayarla:
        tablo = {}
        izgara = np.round(np.arange(0.30, 0.9995, 0.0025), 4)
        for n in sorted({1, 2, 3, ardisik}):
            # FA eşikle (neredeyse) tekdüze azalır: ızgarada ikili arama
            f = lambda i: olc(t, P, K, float(izgara[i]), n, BB, siniflar, yontem=km.yontem)  # noqa: E731
            secilen = None
            if f(len(izgara) - 1)["fa_saat"] <= a.hedef_fa:
                lo, hi = 0, len(izgara) - 1
                if f(lo)["fa_saat"] <= a.hedef_fa:
                    hi = lo
                while hi - lo > 1:
                    m = (lo + hi) // 2
                    lo, hi = (lo, m) if f(m)["fa_saat"] <= a.hedef_fa else (m, hi)
                secilen = (float(izgara[hi]), f(hi))
            tablo[n] = secilen
            print(f"ardisik {n}: FA/saat <= {a.hedef_fa} için en küçük eşik "
                  + (f"{secilen[0]:.4f} (FA/saat {secilen[1]['fa_saat']:.2f})" if secilen else "YOK (0.9995'te bile aşıyor)"))
        if tablo.get(ardisik) is None:
            sys.exit("hedef sağlanamadı; meta.json değişmedi")
        e, s = tablo[ardisik]
        meta_yol = Path(a.model) / "meta.json"
        meta = json.loads(meta_yol.read_text(encoding="utf-8"))
        alan = "esik_toplam" if km.yontem == "toplam" else "esik"
        meta[alan + "_eski"] = meta.get(alan + "_eski", km.esik)
        meta.update({alan: e, "ardisik": int(ardisik),
                     "esik_ayar": {"akis": [Path(p).name for p in a.akis.split(",")], "akis_dk": round(kayma / 60, 1),
                                   "skor_yontemi": km.yontem,
                                   "hedef_fa_saat": a.hedef_fa, "fa_saat": round(s["fa_saat"], 3)}})
        meta_yol.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"meta.json güncellendi: esik {e:.4f}, ardisik {ardisik}")
        esik = e

    s = olc(t, P, K, esik, ardisik, BB, siniflar, yontem=km.yontem)
    s.update({"esik": esik, "skor_yontemi": km.yontem, "ardisik": ardisik, "akis_dk": round(kayma / 60, 1)})
    print(json.dumps(s, ensure_ascii=False, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

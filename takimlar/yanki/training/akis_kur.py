"""Uzun yanlış alarm akışı kurar: MSWC kelime klipleri + gürültü, telsiz (NFM) ya da yayın (WFM) kanalından.

Konuşmacılar veri_hazirla.py ile aynı crc32 ayrımıyla üç gruba bölünür (çakışma yok):
  test   : crc % 100 <  test_yuzde                       -> yalnız ölçüm (veri_hazirla'nın test konuşmacıları)
  ayar   : test_yuzde <= crc % 100 < test_yuzde+ayar_yuzde -> eşik ayarı akışı
  egitim : kalan                                          -> zor negatif toplama
Hedef kelimeyle BAŞLAYAN bütün kelimeler ("yardımcı", "polise") akışa girmez: oradaki alarm yanlış sayılmaz.
--haric: bu klasördeki (ör. kaynak/) wav'ların kaynak klipleri akışa girmez (eğitimde görülen içerik).
--kelime-orani > 0: aynı gruptan hedef kelime klipleri de eklenir (yakalama oranını ölçmek için).

  python3 training/akis_kur.py --mswc data/mswc/tr/tr --splits data/mswc/tr/tr_splits.csv \
      --kelimeler yardım,türkiye,hükümet,polis,seçim --grup test --dk 60 --cikti akislar/test_60dk.wav

Çıktı: <cikti> (16 kHz wav) ve aynı adla .json (saniye başına bölüt: kanal, C/N, tür, kelime).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
import veri_hazirla as vh  # noqa: E402
from mswc_hazirla import ascii_ad, norm_ad  # noqa: E402


def grup(spk: str, test_yuzde: int = 15, ayar_yuzde: int = 10, sadece_egitim_onek: str = "") -> str:
    if vh.sadece_egitim_mi(spk, sadece_egitim_onek):
        return "egitim"
    c = zlib.crc32(spk.encode()) % 100
    return "test" if c < test_yuzde else ("ayar" if c < test_yuzde + ayar_yuzde else "egitim")


def mswc_listesi(mswc: str, splits: str) -> list[tuple[str, str, str]]:
    """[(klip yolu, normalize kelime, konuşmacı 16 karakter)]"""
    konusmaci = {}
    with open(splits, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            konusmaci[Path(r["LINK"]).stem] = (r.get("SPEAKER") or "x")[:16]
    out = []
    for d in sorted((Path(mswc) / "clips").iterdir()):
        if d.is_dir():
            w = norm_ad(d.name)
            out += [(str(p), w, konusmaci.get(p.stem, p.stem)) for p in sorted(d.glob("*.opus"))]
    return out


def hedef_mi(w: str, hedefler: list[str]) -> bool:
    return any(w.startswith(h) for h in hedefler)


def haric_kumesi(kok: str | None) -> set[str]:
    if not kok:
        return set()
    return {p.stem.split("_nohash_", 1)[-1] for p in Path(kok).rglob("*.wav")}


def cn_cek(rng, cn_tanim: str) -> float:
    if cn_tanim.startswith("aralik:"):
        _, a, b = cn_tanim.split(":")
        return float(rng.uniform(float(a), float(b)))
    return float(rng.choice([float(v) for v in cn_tanim.split(",")]))


def _bolut(arg):
    yol, kanal, cn, tip, tohum = arg
    rng = np.random.default_rng(tohum)
    ses = vh.oku16(Path(yol)) if yol else None
    x = vh.kanaldan_gecir(ses, rng, kanal, cn, tip)
    return (0.5 * x / (np.abs(x).max() + 1e-6)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mswc", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kelimeler", required=True)
    ap.add_argument("--grup", required=True, choices=["test", "ayar", "egitim"])
    ap.add_argument("--test-yuzde", type=int, default=15)
    ap.add_argument("--ayar-yuzde", type=int, default=10)
    ap.add_argument("--sadece-egitim-onek", default="",
                    help="bu önekli konuşmacılar test/ayar akışlarına alınmaz (ör. tts)")
    ap.add_argument("--dk", type=float, default=60)
    ap.add_argument("--cn", default="6,9,12,18,30", help="liste ya da aralik:3:35")
    ap.add_argument("--konusma-orani", type=float, default=0.7, help="kalan bölütler gürültü")
    ap.add_argument("--kelime-orani", type=float, default=0.0)
    ap.add_argument("--haric", default=None)
    ap.add_argument("--kelime-kaynak", default=None,
                    help="hedef kelime kliplerini bu klasörden al (<kaynak>/<ascii kök>/<konusmaci>_nohash_*.wav)")
    ap.add_argument("--tohum", type=int, default=11)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--is-sayisi", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)

    hedefler = [norm_ad(k) for k in a.kelimeler.split(",") if k]
    haric = haric_kumesi(a.haric)
    tum = [r for r in mswc_listesi(a.mswc, a.splits)
           if grup(r[2], a.test_yuzde, a.ayar_yuzde, a.sadece_egitim_onek) == a.grup]
    diger = [r for r in tum if not hedef_mi(r[1], hedefler) and Path(r[0]).stem not in haric]
    kelime = [r for r in tum if r[1] in hedefler]
    if a.kelime_kaynak:     # hedef kelime klipleri MSWC yerine kaynak klasöründen (çekimli biçimler, CV kesimleri)
        kelime = []
        for h in hedefler:
            for p in sorted((Path(a.kelime_kaynak) / ascii_ad(h)).glob("*.wav")):
                s = p.stem.split("_nohash_")[0]
                if grup(s, a.test_yuzde, a.ayar_yuzde, a.sadece_egitim_onek) == a.grup:
                    kelime.append((str(p), h, s))
    print(f"grup {a.grup}: {len(tum)} klip, kelimesiz {len(diger)}, hedef kelime {len(kelime)}, "
          f"konuşmacı {len({r[2] for r in diger})}, hariç tutulan (eğitimde görülen) {len(haric)}")

    n = int(round(a.dk * 60 / dsp.SURE_S))
    sira = rng.permutation(len(diger))
    isler, bolutler, j = [], [], 0
    for i in range(n):
        kanal = str(rng.choice(["nfm", "wfm"]))
        cn = cn_cek(rng, a.cn)
        u = rng.random()
        if kelime and u < a.kelime_orani:
            r = kelime[rng.integers(len(kelime))]
            isler.append((r[0], kanal, cn, None, int(rng.integers(2**31))))
            bolutler.append([kanal, cn, "kelime", ascii_ad(r[1])])
        elif diger and u < a.kelime_orani + a.konusma_orani:
            r = diger[sira[j % len(sira)]]
            j += 1
            isler.append((r[0], kanal, cn, None, int(rng.integers(2**31))))
            bolutler.append([kanal, cn, "konusma", None])
        else:
            tip = str(rng.choice(["tasiyicisiz", "bos", "kuyruk", "arka"])) if kanal == "nfm" else "arka"
            isler.append((None, kanal, cn, tip, int(rng.integers(2**31))))
            bolutler.append([kanal, cn, "gurultu_" + tip, None])
    if j > len(diger):
        print(f"uyarı: {len(diger)} klip {j} konuşma bölütüne yetmedi, klipler farklı kanal benzetimiyle tekrarlandı")
    with Pool(a.is_sayisi) as havuz:
        parcalar = havuz.map(_bolut, isler, chunksize=32)
    x = np.concatenate(parcalar)
    cikti = Path(a.cikti)
    dsp.wav_yaz(cikti, x)
    cikti.with_suffix(".json").write_text(json.dumps(
        {"fs": dsp.FS_SES, "bolut_s": dsp.SURE_S, "grup": a.grup, "kelimeler": [ascii_ad(h) for h in hedefler],
         "bolutler": bolutler}, ensure_ascii=False))
    turler = {}
    for b in bolutler:
        turler[b[2].split("_")[0]] = turler.get(b[2].split("_")[0], 0) + 1
    print(f"yazıldı {cikti}: {len(x) / dsp.FS_SES / 60:.1f} dk, bölütler {turler}, farklı klip {min(j, len(diger))}")


if __name__ == "__main__":
    main()

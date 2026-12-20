"""MSWC'nin hedef dışı bütün kelimelerini gömme eğitimi için WAV'a çevirir.

Çıktı: <cikti>/<ascii kelime>/<SPEAKER[:16]>_nohash_<stem>.wav.
ASCII adları çakışan kelimeler _2, _3 ekiyle ayrılır; kelimeler.json eşlemeyi tutar.
Eski kliplerin sınıf/kök filtrelerini delmemesi için boş bir çıktı klasörü gerekir.
"""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mswc_hazirla import ascii_ad, norm_ad, wav16


def _donustur(is_):
    """Üst düzey işçi işlevi, spawn kullanan sistemlerde de çağrılabilir."""
    kaynak, hedef = is_
    return wav16(kaynak, hedef)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mswc", required=True, help="clips/<kelime>/ içeren MSWC tr klasörü")
    ap.add_argument("--splits", required=True, help="LINK ve SPEAKER sütunlu tr_splits.csv")
    ap.add_argument("--cikti", default="kaynak_gomme")
    ap.add_argument("--en-az", type=int, default=30, help="kaynakta kelime başına en az klip")
    ap.add_argument("--en-cok", type=int, default=120, help="kelime başına en çok dışa aktarılan klip")
    ap.add_argument("--is-sayisi", type=int, default=6)
    ap.add_argument("--haric-kokler", default="yardım,acil,kaza,düştü,tehlike,kurtar,yangın",
                    help="bu köklerle başlayan kelimeleri dışla (virgülle; boş: dışlama yok)")
    a = ap.parse_args()
    if min(a.en_az, a.en_cok, a.is_sayisi) < 1:
        ap.error("--en-az, --en-cok ve --is-sayisi pozitif olmalı")
    clips, out = Path(a.mswc) / "clips", Path(a.cikti)
    if not clips.is_dir():
        ap.error(f"MSWC clips klasörü bulunamadı: {clips}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(f"--cikti boş bir klasör olmalı (eski klipler karışmasın): {out}")

    konusmacilar = {}
    with open(a.splits, encoding="utf-8-sig", newline="") as f:
        okuyucu = csv.DictReader(f)
        if not {"LINK", "SPEAKER"}.issubset(okuyucu.fieldnames or []):
            ap.error("--splits dosyasında LINK ve SPEAKER sütunları gerekli")
        for r in okuyucu:
            if r.get("LINK") and r.get("SPEAKER"):
                stem, kid = Path(r["LINK"]).stem, r["SPEAKER"][:16]
                if stem in konusmacilar and konusmacilar[stem] != kid:
                    ap.error(f"CSV'de aynı klip için farklı konuşmacılar var: {stem}")
                konusmacilar[stem] = kid

    kokler = tuple(norm_ad(k.strip()) for k in a.haric_kokler.split(",") if k.strip())
    kelimeler = defaultdict(list)
    for d in sorted(clips.iterdir()):
        if d.is_dir() and not norm_ad(d.name).startswith(kokler):
            kelimeler[norm_ad(d.name)].extend(
                p for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in {".opus", ".wav"})

    rng = np.random.default_rng(0)
    isler, klasorler, hedefler = [], {}, set()
    for kelime, dosyalar in sorted(kelimeler.items()):
        if len(dosyalar) < a.en_az:
            continue
        # Türkçe harflerin ardından â/î/û gibi kalan aksanları da ASCII'ye indir.
        ad = "".join(c for c in unicodedata.normalize("NFKD", ascii_ad(kelime))
                     if not unicodedata.combining(c))
        if (not ad.isascii() or ad in {"", ".", ".."}
                or ad.startswith("_") or any(c in ad for c in '/\\:*?"<>|')):
            ap.error(f"Speech Commands için uygun ASCII klasör adı üretilemedi: {kelime!r}")
        # Ayrı kelimeleri birleştirme; veri hazırlamanın gurultu sınıfını da ayır.
        taban, sonek = ad, 2
        while ad in klasorler or ad == "gurultu":
            ad = f"{taban}_{sonek}"
            sonek += 1
        if ad != taban:
            print(f"ayrı sınıf adı: {kelime!r} -> {ad!r}")
        klasorler[ad] = kelime
        rng.shuffle(dosyalar)
        for p in dosyalar[:a.en_cok]:
            kid = konusmacilar.get(p.stem)
            if not kid:
                ap.error(f"CSV'de klibin SPEAKER bilgisi eksik: {p}")
            if any(c in kid for c in '/\\:*?"<>|') or "_nohash_" in kid:
                ap.error(f"Dosya adı için geçersiz SPEAKER: {kid!r}")
            hedef = out / ad / f"{kid}_nohash_{p.stem}.wav"
            if hedef in hedefler:
                ap.error(f"Aynı çıktı dosyasına karşılık gelen birden fazla klip var: {hedef}")
            hedefler.add(hedef)
            isler.append((p, hedef))
    if not isler:
        ap.error("Kök ve klip sayısı filtrelerinden sonra uygun kelime kalmadı")

    print(f"{len(klasorler)} kelime, {len(isler)} klip; {a.is_sayisi} işçi -> {out}", flush=True)
    with Pool(a.is_sayisi) as havuz:
        basarili = sum(havuz.imap_unordered(_donustur, isler, chunksize=16))
    print(f"yazıldı: {basarili}, okunamadı: {len(isler) - basarili} -> {out}")
    if not basarili:
        ap.error("Hiçbir klip dönüştürülemedi; ses okuma bağımlılıklarını ve kayıtları kontrol edin")
    (out / "kelimeler.json").write_text(
        json.dumps(klasorler, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

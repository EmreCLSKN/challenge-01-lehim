"""Multilingual Spoken Words Corpus (MSWC, MLCommons, CC-BY 4.0) Türkçe kısmından eğitim kaynağı kurar.

MSWC, Common Voice gönüllü kayıtlarından kesilmiş 1 saniyelik kelime klipleridir (Türkçe ~29 saat).
İndirme: mswc.mlcommons-storage.org/audio/tr.tar.gz ve /splits/tr.tar.gz (opus 48 kHz, 75 bin klip,
2950 kelime). Opus'u okumak için: pip install soundfile

  python3 training/mswc_hazirla.py --mswc data/mswc/tr/tr --splits data/mswc/tr/tr_splits.csv \
      --kelimeler acil,yardım,imdat,yangın,deprem,yaralı,ambulans,kaza --cikti kaynak

Çıktı: kaynak/<kelime>/<konusmaci>_nohash_<i>.wav (Speech Commands düzeni, veri_hazirla.py okur),
anahtar kelime olmayan rastgele kelimeler kaynak/_<kelime>/ değil kaynak/x_<kelime>/ altına
('diger' sınıfı için). Kelime başına bulunan klip sayısını yazar: az olan kelimeyi listeden çıkar
ya da TTS / kendi sesinle tamamla.
"""
from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402

TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def norm_ad(k: str) -> str:
    """MSWC klasör adları: 'İ' bazı klasörlerde 'i' + U+0307 olarak ayrı; birleştir."""
    return unicodedata.normalize("NFC", k).replace("\u0307", "").replace("İ", "i").replace("I", "ı").lower()


def ascii_ad(k: str) -> str:
    return k.replace("İ", "i").replace("I", "ı").lower().translate(TR)


def kid_bul(p: Path, konusmaci: dict) -> str:
    if p.stem in konusmaci:
        return konusmaci[p.stem]
    return p.stem.split("_nohash_")[0] if "_nohash_" in p.stem else p.stem.split("_")[-1]


def wav16(src: Path, hedef: Path) -> bool:
    """opus (48 kHz) / wav -> 16 kHz 1 s wav."""
    hedef.parent.mkdir(parents=True, exist_ok=True)
    try:
        x, fs = dsp.ses_oku(src)
    except Exception as e:  # bozuk klip
        print(f"atlandı {src.name}: {e}", file=sys.stderr)
        return False
    dsp.wav_yaz(hedef, dsp.sabit_uzunluk(dsp.yeniden_ornekle(x, fs, dsp.FS_SES)))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mswc", required=True, help="tr klasörü (içinde clips/<kelime>/...)")
    ap.add_argument("--splits", default=None)
    ap.add_argument("--kelimeler", required=True)
    ap.add_argument("--cikti", default="kaynak")
    ap.add_argument("--diger-kelime", type=int, default=300, help="kaç farklı başka kelime alınsın")
    ap.add_argument("--diger-klip", type=int, default=15, help="başka kelime başına en çok klip")
    ap.add_argument("--en-cok", type=int, default=3000, help="anahtar kelime başına en çok klip")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    clips = Path(a.mswc) / "clips"
    konusmaci = {}
    if a.splits:
        with open(a.splits, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                konusmaci[Path(r["LINK"]).stem] = (r.get("SPEAKER") or "x")[:16]
    kelimeler = [norm_ad(k.strip()) for k in a.kelimeler.split(",")]
    klasor = defaultdict(list)                      # normalize ad -> klipler (birleşik)
    for d in clips.iterdir():
        if d.is_dir():
            klasor[norm_ad(d.name)] += sorted(d.glob("*"))
    tum = sorted(klasor)
    print(f"MSWC: {len(tum)} kelime, {sum(map(len, klasor.values()))} klip")
    print("anahtar kelime klip sayıları:")
    for k in kelimeler:
        dosyalar = list(klasor.get(k, []))
        print(f"  {k:<10} {len(dosyalar)}")
        rng.shuffle(dosyalar)
        for i, p in enumerate(dosyalar[: a.en_cok]):
            kid = kid_bul(p, konusmaci)
            wav16(p, Path(a.cikti) / ascii_ad(k) / f"{kid}_nohash_{p.stem}.wav")
    adaylar = sorted((w for w in tum if w not in kelimeler and len(w) >= 3), key=lambda w: -len(klasor[w]))
    adaylar = adaylar[: max(a.diger_kelime * 2, a.diger_kelime)]   # en çok klibi olanlar arasından
    secili = rng.choice(adaylar, min(a.diger_kelime, len(adaylar)), replace=False)
    for w in secili:
        dosyalar = list(klasor[w])
        rng.shuffle(dosyalar)
        for i, p in enumerate(dosyalar[: a.diger_klip]):
            kid = kid_bul(p, konusmaci)
            wav16(p, Path(a.cikti) / f"x_{ascii_ad(w)}" / f"{kid}_nohash_{p.stem}.wav")
    print(f"{len(secili)} başka kelime 'diger' için alındı -> {a.cikti}")
    print("Arka plan sesi için kaynak/_background_noise_/ altına birkaç uzun WAV koy "
          "(Speech Commands'ın _background_noise_ klasörü ya da kendi ortam kayıtların).")


if __name__ == "__main__":
    main()

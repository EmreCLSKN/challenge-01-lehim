"""FLEURS (google/fleurs, CC BY 4.0) Türkçe bölümünü cv_kes.py'nin okuduğu Common Voice düzenine çevirir.

  <cikti>/train.tsv, dev.tsv, test.tsv  (path, sentence, client_id, gender)
  <cikti>/clips/<dosya>.wav -> FLEURS wav'ına sembolik bağ

FLEURS'te konuşmacı kimliği yok. veri_hazirla.py eğitim/test ayrımını konuşmacı kimliğinin crc32'siyle
yaptığı için her kayda sahte bir kimlik verilir: FLEURS test bölümü -> bizim test grubuna (crc % 100 < 15),
train/dev -> eğitim grubuna (crc % 100 >= 25; akis_kur.py'deki ayar grubu 15-24 boş kalır).
Kimlik alt çizgi içermez (veri_hazirla.konusmaci '_' ile böler) ve 16 karakteri geçmez.

  python3 training/fleurs_duzen.py --fleurs data/fleurs/tr_tr --cikti data/fleurs/tr_tr/cv_duzen
  python3 training/cv_kes.py --cv data/fleurs/tr_tr/cv_duzen --tsv train.tsv,dev.tsv,test.tsv --cikti ...
"""
from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path


def sahte_kimlik(bolum: str, cumle_id: str, test_yuzde: int = 15, ayar_yuzde: int = 10) -> str:
    for n in range(10000):
        k = f"fl{bolum[:2]}{cumle_id}x{n}"[:16]
        c = zlib.crc32(k.encode()) % 100
        if (bolum == "test" and c < test_yuzde) or (bolum != "test" and c >= test_yuzde + ayar_yuzde):
            return k
    raise RuntimeError("kimlik bulunamadı")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleurs", required=True, help="indirilen/{train,dev,test}.tsv ve ses/<bolum>/ içeren klasör")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    kok, cikti = Path(a.fleurs), Path(a.cikti)
    (cikti / "clips").mkdir(parents=True, exist_ok=True)
    wavlar = {p.name: p for p in (kok / "ses").rglob("*.wav")}
    for bolum in ("train", "dev", "test"):
        n = eksik = 0
        with open(kok / "indirilen" / f"{bolum}.tsv", encoding="utf-8") as f, \
             open(cikti / f"{bolum}.tsv", "w", encoding="utf-8", newline="") as g:
            yaz = csv.writer(g, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
            yaz.writerow(["path", "sentence", "client_id", "gender"])
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                cid, dosya, metin, cinsiyet = r[0], r[1], r[2], (r[6] if len(r) > 6 else "")
                p = wavlar.get(dosya)
                if p is None:
                    eksik += 1
                    continue
                hedef = cikti / "clips" / dosya
                if not hedef.exists():
                    hedef.symlink_to(p)
                yaz.writerow([dosya, metin.replace("\t", " "), sahte_kimlik(bolum, cid), cinsiyet])
                n += 1
        print(f"{bolum}: {n} kayıt, eksik ses {eksik}")


if __name__ == "__main__":
    main()

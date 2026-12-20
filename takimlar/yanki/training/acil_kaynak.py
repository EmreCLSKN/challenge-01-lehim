"""Acil durum kelimeleri için eğitim kaynağı kurar: cv_kes.py kesimleri (Common Voice, FLEURS) + MSWC.

Kelime kökü başına çekimli biçimler de aynı sınıftır ("yardıma", "kazada", "düştüm"). Anlamı farklı olan
türetmeler (DISLA) ne pozitif ne negatiftir: akis_kur.py ve zor_negatif.py köke göre başlayan her kelimeyi
zaten dışarıda bırakır, burada da 'diger'e girmezler.

  python3 training/acil_kaynak.py --kesim data/commonvoice/kelime,data/fleurs/tr_tr/kelime \
      --mswc data/mswc/tr/tr --splits data/mswc/tr/tr_splits.csv \
      --kokler yardım,acil,kaza,düştü,tehlike,kurtar,yangın --arka data/musan/acik/musan/noise \
      --cikti kaynak_acil

Çıktı (Speech Commands düzeni, veri_hazirla.py okur):
  <cikti>/<ascii kök>/<konusmaci>_nohash_<kaynak klip>.wav   pozitifler
  <cikti>/x_<kelime>/<konusmaci>_nohash_<mswc klip>.wav       'diger' (MSWC, köklerle başlamayan kelimeler)
  <cikti>/_background_noise_/*.wav                            arka plan (--arka, ör. MUSAN noise)
  <cikti>/KAYNAKLAR.csv                                       her klibin kaynağı ve lisansı
Konuşmacı kimliği Common Voice istemci kimliğinin ilk 16 karakteri (MSWC SPEAKER ile aynı), FLEURS için
fleurs_duzen.py'nin kimliği; böylece veri_hazirla/akis_kur crc32 ayrımı kişiyi her kaynakta aynı kümeye koyar.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mswc_hazirla import ascii_ad, kid_bul, norm_ad, wav16  # noqa: E402

# kök -> anlamı farklı türetmeler (ne pozitif ne negatif)
DISLA = {
    "yardım": r"^yardımc",                 # yardımcı, yardımcısı
    "kaza": r"^kaza[nkrçm]",               # kazan-, kazak, kazara, kazma
    "acil": r"^aciliyet",
}

KAYNAK_ALANLARI = ["dosya", "sinif", "bicim", "konusmaci", "kaynak", "kayit", "lisans"]


def ek_kaynak_oku(klasor: str, kokler: list[str]):
    """Yalnız seçili köklerin WAV'larını ve onlara ait kaynak satırlarını al."""
    kok = Path(klasor).resolve()
    satirlar = {}
    with open(kok / "KAYNAKLAR.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if not set(KAYNAK_ALANLARI).issubset(rd.fieldnames or []):
            raise ValueError(f"{kok}/KAYNAKLAR.csv: kaynak sütunları eksik")
        for r in rd:
            ad = r["dosya"].replace("\\", "/")
            if ad in satirlar:
                raise ValueError(f"ek kaynakta yinelenen CSV satırı: {ad}")
            satirlar[ad] = r
    sonuc, hedefler = [], set()
    for k in kokler:
        for dizin in sorted({ascii_ad(k), k}):
            for p in sorted((kok / dizin).glob("*.wav")):
                ad = p.relative_to(kok).as_posix()
                r = satirlar.get(ad)
                if r is None:
                    raise ValueError(f"ek kaynak CSV'sinde klip yok: {ad}")
                s, ayirac, _ = p.stem.partition("_nohash_")
                if not ayirac or not s or len(s) > 16 or r["konusmaci"] != s:
                    raise ValueError(f"ek kaynak konuşmacısı/adı uyuşmuyor: {ad}")
                if norm_ad(r["sinif"]) not in (k, ascii_ad(k)) or not r["lisans"].strip():
                    raise ValueError(f"ek kaynak sınıfı/lisansı geçersiz: {ad}")
                if not norm_ad(r["bicim"]).startswith(k) or not gecerli(norm_ad(r["bicim"]), k):
                    raise ValueError(f"ek kaynak biçimi kökle uyuşmuyor: {ad}")
                hedef = Path(ascii_ad(k)) / p.name
                if hedef in hedefler:
                    raise ValueError(f"ek kaynakta çakışan klip adı: {hedef}")
                hedefler.add(hedef)
                sonuc.append((p, hedef, k, r))
    if not sonuc:
        raise ValueError(f"{kok}: seçili kökler için WAV bulunamadı")
    return sonuc


def kok_bul(w: str, kokler: list[str]) -> str | None:
    for k in kokler:
        if w.startswith(k):
            return k
    return None


def gecerli(w: str, kok: str) -> bool:
    d = DISLA.get(kok)
    return not (d and re.match(d, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kesim", required=True, help="cv_kes.py çıktı klasörleri, virgülle")
    ap.add_argument("--mswc", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kokler", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--ek-kaynak", default=None,
                    help="ek <kök>/*.wav ve KAYNAKLAR.csv kaynağı; WAV'lar aynı adla bağlanır")
    ap.add_argument("--en-az-guven", type=float, default=0.3, help="hizalama güveni bunun altındaki kesimler atılır")
    ap.add_argument("--diger-kelime", type=int, default=300)
    ap.add_argument("--diger-klip", type=int, default=15)
    ap.add_argument("--arka", default=None, help="arka plan wav klasörü (özyinelemeli)")
    ap.add_argument("--arka-sayi", type=int, default=120)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--disla-negatif", action="store_true",
                    help="DISLA türetmelerini (kazandı, yardımcı...) atlamak yerine diger (zor negatif) yap")
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    kokler = [norm_ad(k) for k in a.kokler.split(",") if k]
    out = Path(a.cikti)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} boş değil; önce taşı ya da sil")
    ekler = ek_kaynak_oku(a.ek_kaynak, kokler) if a.ek_kaynak else []
    out.mkdir(parents=True, exist_ok=True)
    kayit = []                                  # KAYNAKLAR.csv satırları
    poz = defaultdict(int)
    spk = defaultdict(set)
    bicim = defaultdict(Counter)
    atilan = Counter()
    n_disla = 0                                 # --disla-negatif ile 'diger'e giden türetmeler
    gorulen = set()                             # (kayıt kökü, kök): aynı kayıttan aynı kelime bir kez

    # 1) cv_kes.py kesimleri
    for kd in [Path(p) for p in a.kesim.split(",") if p]:
        fl = "fleurs" in str(kd).lower()
        kad, lisans = ("fleurs", "CC BY 4.0 (FLEURS)") if fl else ("commonvoice", "CC0 (Common Voice)")
        with open(kd / "cv_splits.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                w = norm_ad(r["BICIM"])
                k = kok_bul(norm_ad(r["WORD"]), kokler)
                if k is None:
                    continue
                if not gecerli(w, k):
                    atilan[f"{k}:{w}"] += 1
                    if a.disla_negatif:            # ör. "kazandı": 'kaza' değil, zor negatif olarak 'diger'e
                        s = (r["SPEAKER"] or "x")[:16]
                        hedef = out / f"x_{ascii_ad(w)}" / f"{s}_nohash_{Path(r['LINK']).stem}.wav"
                        if wav16(kd / "clips" / r["LINK"], hedef):
                            n_disla += 1
                            kayit.append([str(hedef.relative_to(out)), "diger", w, s, kad, Path(r["KAYNAK"]).stem, lisans])
                    continue
                if float(r.get("GUVEN") or 1) < a.en_az_guven:
                    atilan[f"{k}:dusuk_guven"] += 1
                    continue
                kay = Path(r["KAYNAK"]).stem
                if (kay, k) in gorulen:
                    atilan[f"{k}:ayni_kayit"] += 1
                    continue
                gorulen.add((kay, k))
                s = (r["SPEAKER"] or "x")[:16]
                src = kd / "clips" / r["LINK"]
                hedef = out / ascii_ad(k) / f"{s}_nohash_{Path(r['LINK']).stem}.wav"
                if wav16(src, hedef):
                    poz[k] += 1; spk[k].add(s); bicim[k][w] += 1
                    kayit.append([str(hedef.relative_to(out)), k, w, s, kad, kay, lisans])

    # 2) MSWC: köklerle başlayan klasörler pozitif (aynı kayıt kesimde varsa atlanır), gerisi 'diger' adayı
    konusmaci = {}
    with open(a.splits, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            konusmaci[Path(r["LINK"]).stem] = (r.get("SPEAKER") or "x")[:16]
    klasor = defaultdict(list)
    for d in (Path(a.mswc) / "clips").iterdir():
        if d.is_dir():
            klasor[norm_ad(d.name)] += sorted(d.glob("*"))
    adaylar = []
    for w, dosyalar in sorted(klasor.items()):
        k = kok_bul(w, kokler)
        if k is None:
            if len(w) >= 3:
                adaylar.append(w)
            continue
        if not gecerli(w, k):
            atilan[f"{k}:{w}(mswc)"] += len(dosyalar)
            if a.disla_negatif:
                for p in dosyalar[: a.diger_klip]:
                    s = kid_bul(p, konusmaci)
                    hedef = out / f"x_{ascii_ad(w)}" / f"{s}_nohash_{p.stem}.wav"
                    if wav16(p, hedef):
                        n_disla += 1
                        kayit.append([str(hedef.relative_to(out)), "diger", w, s, "mswc", p.stem, "CC BY 4.0 (MSWC)"])
            continue
        for p in dosyalar:
            kay = p.stem
            if (kay, k) in gorulen:
                atilan[f"{k}:ayni_kayit(mswc)"] += 1
                continue
            gorulen.add((kay, k))
            s = kid_bul(p, konusmaci)
            hedef = out / ascii_ad(k) / f"{s}_nohash_{p.stem}.wav"
            if wav16(p, hedef):
                poz[k] += 1; spk[k].add(s); bicim[k][w] += 1
                kayit.append([str(hedef.relative_to(out)), k, w, s, "mswc", kay, "CC BY 4.0 (MSWC)"])
    adaylar = sorted(adaylar, key=lambda w: -len(klasor[w]))[: a.diger_kelime * 2]
    secili = rng.choice(adaylar, min(a.diger_kelime, len(adaylar)), replace=False)
    n_diger = 0
    for w in secili:
        dosyalar = list(klasor[w])
        rng.shuffle(dosyalar)
        for p in dosyalar[: a.diger_klip]:
            s = kid_bul(p, konusmaci)
            hedef = out / f"x_{ascii_ad(w)}" / f"{s}_nohash_{p.stem}.wav"
            if wav16(p, hedef):
                n_diger += 1
                kayit.append([str(hedef.relative_to(out)), "diger", w, s, "mswc", p.stem, "CC BY 4.0 (MSWC)"])

    # 3) arka plan
    n_arka = 0
    if a.arka:
        yollar = sorted(Path(a.arka).rglob("*.wav"))
        for i in rng.permutation(len(yollar))[: a.arka_sayi]:
            p = yollar[i]
            hedef = out / "_background_noise_" / f"{p.parent.name}_{p.stem}.wav"
            hedef.parent.mkdir(parents=True, exist_ok=True)
            hedef.symlink_to(p.resolve())
            n_arka += 1
            kayit.append([str(hedef.relative_to(out)), "_arka", "", "", "musan", p.stem, "CC BY 4.0 (MUSAN)"])

    # 4) Ek kaynak: dosyayı dönüştürmeden, konuşmacı kimliği ve lisansıyla birleştir.
    for p, goreli, k, r in ekler:
        hedef = out / goreli
        if hedef.exists() or hedef.is_symlink():
            raise FileExistsError(f"ek kaynak mevcut klibi ezemez: {hedef}")
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.symlink_to(p.resolve(strict=True))
        poz[k] += 1; spk[k].add(r["konusmaci"]); bicim[k][r["bicim"]] += 1
        kayit.append([str(goreli), k, r["bicim"], r["konusmaci"], r["kaynak"], r["kayit"], r["lisans"]])

    with open(out / "KAYNAKLAR.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(KAYNAK_ALANLARI)
        wr.writerows(kayit)
    print("pozitifler (klip / konuşmacı):")
    for k in kokler:
        print(f"  {k:<8} {ascii_ad(k):<8} {poz[k]:>5} / {len(spk[k]):>4}   {bicim[k].most_common(6)}")
    print(f"diger: {n_diger} klip, {len(secili)} kelime; arka plan: {n_arka} dosya")
    print("atılanlar:", dict(atilan.most_common(20)))
    if a.disla_negatif:
        print(f"dışlanan türetmelerden diger: {n_disla} klip")


if __name__ == "__main__":
    main()

"""Etiketlenmiş görüntüleri test-seti/ biçimine (Test Seti Biçimleri, nesne tespiti) çevirir.

Kaynak, YOLO biçiminde etiketlenmiş bir klasördür; ör. Roboflow'dan "YOLOv8" biçiminde indirilen
dışa aktarmanın test/ bölümü:

    kaynak/
    ├── data.yaml          names: [person, vehicle]  (ya da bir üst klasörde)
    ├── images/*.jpg
    └── labels/*.txt

    python3 src/test_seti_hazirla.py --kaynak ~/Downloads/roboflow-export/test

Yaptıkları:
  - Dosyaları ornek_0001.jpg / ornek_0001.txt diye yeniden adlandırır (yalnızca küçük harf, rakam, alt çizgi).
  - Sınıf numaralarını ada göre test-seti/siniflar.txt sırasına çevirir (person=0, vehicle=1).
  - Etiket dosyası olmayan görüntüye boş etiket yazmaz, atlar: boş dosya "nesne yok" demektir.
  - En fazla --en-fazla örnek alır (önerilen sınır 500); fazlası varsa eşit aralıkla seçer.

Test setine eğitimde kullanılan görüntü koymayın (şartname md. 5).
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

KOK = Path(__file__).resolve().parent.parent
UZANTILAR = (".jpg", ".jpeg", ".png")


def sinif_adlari(kaynak):
    for yol in (kaynak / "data.yaml", kaynak.parent / "data.yaml"):
        if yol.is_file():
            adlar = yaml.safe_load(yol.read_text(encoding="utf-8")).get("names")
            if isinstance(adlar, dict):
                adlar = [adlar[k] for k in sorted(adlar, key=int)]
            return [str(a).strip().lower() for a in adlar]
    sys.exit("data.yaml bulunamadı (kaynak klasörde ya da bir üstünde olmalı); sınıf adları okunamıyor.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", type=Path, required=True, help="images/ ve labels/ içeren klasör")
    p.add_argument("--hedef", type=Path, default=KOK / "test-seti")
    p.add_argument("--en-fazla", type=int, default=500)
    p.add_argument("--onek", default="ornek")
    a = p.parse_args()

    hedef_siniflar = [s.strip() for s in (a.hedef / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    kaynak_siniflar = sinif_adlari(a.kaynak)
    eslesme = {}
    for i, ad in enumerate(kaynak_siniflar):
        if ad not in hedef_siniflar:
            sys.exit(f"Kaynaktaki '{ad}' sınıfı siniflar.txt'de yok ({hedef_siniflar}).")
        eslesme[i] = hedef_siniflar.index(ad)

    goruntuler = sorted(y for y in (a.kaynak / "images").iterdir() if y.suffix.lower() in UZANTILAR)
    ciftler = [(g, a.kaynak / "labels" / f"{g.stem}.txt") for g in goruntuler]
    eksik = [g.name for g, e in ciftler if not e.is_file()]
    ciftler = [(g, e) for g, e in ciftler if e.is_file()]
    if eksik:
        print(f"Uyarı: {len(eksik)} görüntünün etiket dosyası yok, atlandı (ör. {eksik[0]}).")
    if len(ciftler) > a.en_fazla:
        adim = len(ciftler) / a.en_fazla
        ciftler = [ciftler[int(i * adim)] for i in range(a.en_fazla)]
    if not ciftler:
        sys.exit("Alınacak örnek yok.")

    for alt in ("goruntuler", "etiketler"):
        (a.hedef / alt).mkdir(parents=True, exist_ok=True)
        if any((a.hedef / alt).iterdir()):
            sys.exit(f"{a.hedef / alt} boş değil; önce eski test setini kaldırın.")

    nesne = [0] * len(hedef_siniflar)
    for no, (goruntu, etiket) in enumerate(ciftler, 1):
        ad = f"{a.onek}_{no:04d}"
        shutil.copyfile(goruntu, a.hedef / "goruntuler" / f"{ad}{goruntu.suffix.lower().replace('.jpeg', '.jpg')}")
        satirlar = []
        for satir in etiket.read_text(encoding="utf-8").splitlines():
            parca = satir.split()
            if len(parca) < 5:
                continue
            s = eslesme[int(float(parca[0]))]
            nesne[s] += 1
            satirlar.append(" ".join([str(s), *parca[1:5]]))
        (a.hedef / "etiketler" / f"{ad}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")

    print(f"{len(ciftler)} örnek yazıldı: {a.hedef}")
    print("Nesne sayısı: " + ", ".join(f"{s}={n}" for s, n in zip(hedef_siniflar, nesne)))


if __name__ == "__main__":
    main()

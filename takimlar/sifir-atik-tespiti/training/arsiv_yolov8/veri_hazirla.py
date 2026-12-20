"""TACO veri setini indirip 5 sınıfa eşler, YOLO biçiminde eğitim/doğrulama/test olarak böler.

Kullanım (Colab'da tek komut):
    !python veri_hazirla.py --cikti /content/veri --test-seti /content/test-seti

Çıktılar:
    <cikti>/images/{train,val}, <cikti>/labels/{train,val}, <cikti>/data.yaml
    <test-seti>/goruntuler, <test-seti>/etiketler, <test-seti>/siniflar.txt
Test görüntüleri eğitime/doğrulamaya girmez. Bölme görüntü bazındadır ve sabit tohumludur.

Veri seti: TACO (http://tacodataset.org), CC BY 4.0. Kullandığınızı README'de belirtin.
Not: TACO'da organik sınıfı çok az (yalnızca "Food waste"); kendi çektiğiniz organik atık
karelerini images/train altına ekleyin.
"""
import argparse
import json
import random
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANNOTASYON_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
SINIFLAR = ["plastik", "kagit", "cam", "metal", "organik"]

# TACO kategori kimliği -> 5 sınıf. Eşlenmeyenler (Unlabeled litter, Cigarette, Rope, Shoe) atılır.
ESLEME = {
    "plastik": [4, 5, 7, 21, 22, 24, 27, 29, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                48, 49, 54, 55, 57],
    "kagit": [13, 14, 15, 16, 17, 18, 19, 20, 30, 31, 32, 33, 34, 35, 56],
    "cam": [6, 9, 23, 26],
    "metal": [0, 1, 2, 3, 8, 10, 11, 12, 28, 50, 52],
    "organik": [25],
}
KIMLIK_SINIF = {k: SINIFLAR.index(ad) for ad, kl in ESLEME.items() for k in kl}


UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}


def indir(adresler, hedef):
    """Adresleri sırayla dener (tarayıcı User-Agent'ı ile; boş adresler atlanır). 640 px'e küçültür."""
    if hedef.exists():
        return True
    for url in [u for u in adresler if u]:
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as yanit:
                    veri = yanit.read()
                hedef.write_bytes(veri)
                kucult(hedef)
                return True
            except Exception as e:  # noqa: BLE001
                son = f"{url} ({e})"
                time.sleep(1)
    print(f"[UYARI] indirilemedi: {son if 'son' in dir() else adresler}")
    return False


def kucult(yol, en_buyuk=640):
    """Uzun kenarı 640 px'ten büyükse küçültür (etiketler oranlı olduğu için değişmez)."""
    try:
        from PIL import Image
        with Image.open(yol) as im:
            if max(im.size) > en_buyuk:
                oran = en_buyuk / max(im.size)
                im.convert("RGB").resize((round(im.width * oran), round(im.height * oran))).save(yol, quality=92)
    except Exception:  # noqa: BLE001
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", default="veri")
    p.add_argument("--test-seti", default="test-seti")
    p.add_argument("--test-sayisi", type=int, default=50)
    p.add_argument("--dogrulama-orani", type=float, default=0.2)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--annotations", default=None, help="yerel annotations.json (yoksa indirilir)")
    p.add_argument("--indirme-yok", action="store_true", help="görüntüleri indirme (yalnızca etiket mantığını dene)")
    a = p.parse_args()

    cikti, test = Path(a.cikti), Path(a.test_seti)
    ham = cikti / "_ham"
    ham.mkdir(parents=True, exist_ok=True)
    ann_yolu = Path(a.annotations) if a.annotations else ham / "annotations.json"
    if not ann_yolu.exists():
        urllib.request.urlretrieve(ANNOTASYON_URL, ann_yolu)
    veri = json.load(open(ann_yolu, encoding="utf-8"))

    kutular = {}
    for an in veri["annotations"]:
        if an["category_id"] in KIMLIK_SINIF:
            kutular.setdefault(an["image_id"], []).append((KIMLIK_SINIF[an["category_id"]], an["bbox"]))
    resimler = [r for r in veri["images"] if r["id"] in kutular]
    random.Random(a.tohum).shuffle(resimler)
    print(f"{len(resimler)} görüntü eşlenen etiket içeriyor")

    test_r = resimler[:a.test_sayisi]
    kalan = resimler[a.test_sayisi:]
    n_val = int(len(kalan) * a.dogrulama_orani)
    bolme = {"val": kalan[:n_val], "train": kalan[n_val:], "test": test_r}

    # 640 px'lik küçük sürüm indirilir; kutular oranlandığı için etiketler aynı kalır.
    isler = []
    for ad, liste in bolme.items():
        for r in liste:
            isler.append((ad, r))

    def isle(is_):
        ad, r = is_
        stem = f"taco_{r['id']:05d}"
        if ad == "test":
            img_d, lab_d = test / "goruntuler", test / "etiketler"
        else:
            img_d, lab_d = cikti / "images" / ad, cikti / "labels" / ad
        img_d.mkdir(parents=True, exist_ok=True)
        lab_d.mkdir(parents=True, exist_ok=True)
        if not a.indirme_yok and not indir([r.get("flickr_640_url"), r.get("flickr_url")], img_d / f"{stem}.jpg"):
            return None
        w, h = r["width"], r["height"]
        satirlar = []
        for sinif, (x, y, bw, bh) in kutular[r["id"]]:
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            satirlar.append(f"{sinif} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        (lab_d / f"{stem}.txt").write_text("\n".join(satirlar) + "\n")
        return ad

    with ThreadPoolExecutor(16) as ex:
        sonuc = list(ex.map(isle, isler))
    for ad in bolme:
        print(f"{ad}: {sum(s == ad for s in sonuc)} görüntü")
    if sum(s is not None for s in sonuc) < 0.5 * len(sonuc):
        raise SystemExit("Görüntülerin yarısından fazlası indirilemedi; ağ bağlantısını kontrol edip yeniden çalıştırın "
                         "(inenler atlanır).")

    sayim = [0] * 5
    for lst in kutular.values():
        for s, _ in lst:
            sayim[s] += 1
    print("sınıf başına kutu:", dict(zip(SINIFLAR, sayim)))
    if sayim[4] < 50:
        print("[UYARI] organik sınıfı çok az; kendi karelerinizi ekleyin.")

    (test / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n")
    (cikti / "data.yaml").write_text(
        f"path: {cikti.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(SINIFLAR)))
    shutil.rmtree(ham, ignore_errors=True) if not a.annotations else None
    print("Hazır:", cikti / "data.yaml")


if __name__ == "__main__":
    main()

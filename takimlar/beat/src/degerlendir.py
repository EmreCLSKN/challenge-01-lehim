"""test-seti/ üzerinde modeli çalıştırır, metrikleri hesaplar, sonuc.json yazar.

Kullanım (degerlendir.sh bunu çağırır):
    python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json

Test seti biçimi (Edge AI test seti biçimleri, nesne tespiti):
    test-seti/siniflar.txt            her satırda bir sınıf adı (sıra = sınıf numarası, 0'dan başlar)
    test-seti/goruntuler/<ad>.jpg|png
    test-seti/etiketler/<ad>.txt      YOLO biçimi; nesne yoksa boş dosya
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Protocol

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olcum import kesinlik_anma, tespit_metrikleri, yolo_etiketi_oku  # noqa: E402

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")
ISINMA_TEKRARI = 2
METRIK_GUVEN_ESIGI = 0.5   # precision/recall için: canlı uygulamanın kullandığı eşik. mAP bütün güven değerlerini kullanır
ALT_GUVEN = 0.05           # mAP eğrisi için saklanan en düşük güven


class Tespitci(Protocol):
    """yukle(yol) -> görüntü; tespit_et(görüntü) -> (M, 6) [sinif, guven, x1, y1, x2, y2], 0-1 arası"""

    def yukle(self, yol: Path): ...

    def tespit_et(self, girdi) -> np.ndarray: ...


class Sam3Tespitci:
    """SAM3'ün kartta çalışan hâli. Süreye ön işleme, C7x'teki ağ ve son işleme (skor + NMS) dahildir; görüntünün diskten okunması değildir."""

    def __init__(self, siniflar: list[str], yedek: bool):
        import cv2

        from model_yukle import load_model
        self.oku, self.model = cv2.imread, load_model(backup=yedek)
        if siniflar != self.model.info["siniflar"]:
            self.kapat()
            raise ValueError(f"siniflar.txt {siniflar}, modelin sınıfları {self.model.info['siniflar']}")

    def yukle(self, yol: Path):
        goruntu = self.oku(str(yol))
        if goruntu is None:
            raise ValueError(f"görüntü okunamadı: {yol}")
        return goruntu

    def tespit_et(self, girdi) -> np.ndarray:
        return np.array(self.model.detect(girdi, (1.0, 1.0), ALT_GUVEN), dtype=np.float64).reshape(-1, 6)

    def kapat(self) -> None:
        self.model.close()


def test_setini_oku(test_seti: Path) -> tuple[list[str], list[Path], list[np.ndarray]]:
    siniflar = [satir.strip() for satir in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines()
                if satir.strip()]
    goruntu_klasoru, etiket_klasoru = test_seti / "goruntuler", test_seti / "etiketler"
    goruntuler = sorted(yol for yol in goruntu_klasoru.iterdir() if yol.suffix.lower() in GORUNTU_UZANTILARI)
    if not goruntuler:
        raise FileNotFoundError(f"{goruntu_klasoru} içinde görüntü yok")
    etiketler = []
    for goruntu in goruntuler:
        etiket_yolu = etiket_klasoru / (goruntu.stem + ".txt")
        if not etiket_yolu.is_file():
            raise FileNotFoundError(f"{goruntu.name} için etiket yok: {etiket_yolu} (nesnesiz görüntünün etiketi boş dosya olmalı)")
        etiketler.append(yolo_etiketi_oku(etiket_yolu))
    kullanilan = {int(sinif) for etiket in etiketler for sinif in etiket[:, 0]}
    if kullanilan and max(kullanilan) >= len(siniflar):
        raise ValueError(f"etiketlerde sinif {max(kullanilan)} var ama siniflar.txt'de {len(siniflar)} sınıf yazılı")
    return siniflar, goruntuler, etiketler


def gecerli_kutu_mu(tespit: np.ndarray) -> np.ndarray:
    """Sonlu değerli ve pozitif alanlı kutuları işaretler (ters ya da sıfır alanlı kutu hiçbir nesneyle
    eşleşemez; mAP hesabını bozmasın diye elenir ve sayısı ek_metrikler'e yazılır)."""
    sonlu = np.isfinite(tespit).all(axis=1)
    return sonlu & (tespit[:, 4] > tespit[:, 2]) & (tespit[:, 5] > tespit[:, 3])


def degerlendir_et(test_seti: Path, tespitci: Tespitci) -> tuple[dict, list[np.ndarray], list[Path]]:
    """(sonuc, tahminler, goruntuler) döndürür. tahminler[i]: i. görüntünün geçerli tespitleri (M, 6)."""
    siniflar, goruntuler, etiketler = test_setini_oku(test_seti)
    # Isınma: ilk çağrılar (bellek ayırma, hızlandırıcı oturumunun ilk çalışması) yavaştır; ölçüme girmesin.
    isinma_girdisi = tespitci.yukle(goruntuler[0])
    for _ in range(ISINMA_TEKRARI):
        tespitci.tespit_et(isinma_girdisi)
    del isinma_girdisi
    tahminler, sureler_ms, gecersiz = [], [], 0
    for goruntu in goruntuler:
        # Görüntüler tek tek okunur: 500 tam çözünürlüklü görüntüyü baştan belleğe almak kartta
        # gigabaytlarca RAM ister. Diskten okuma süre ölçümü dışında kalır.
        girdi = tespitci.yukle(goruntu)
        baslangic = time.perf_counter()
        tespit = np.asarray(tespitci.tespit_et(girdi), dtype=np.float64).reshape(-1, 6)
        sureler_ms.append((time.perf_counter() - baslangic) * 1000.0)
        gecerli = gecerli_kutu_mu(tespit)
        gecersiz += int((~gecerli).sum())
        tahminler.append(tespit[gecerli])
    metrik = tespit_metrikleri(etiketler, tahminler, len(siniflar))
    esikte = kesinlik_anma(etiketler, tahminler, len(siniflar), METRIK_GUVEN_ESIGI)
    ortalama = float(np.mean(sureler_ms))
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(metrik["mAP@0.5"], 4),
        "fps": round(1000.0 / ortalama, 2),
        "gecikme_ort_ms": round(ortalama, 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler_ms, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(metrik["mAP@0.5:0.95"], 4),
            **{f"AP@0.5_{ad}": round(deger, 4) for ad, deger in zip(siniflar, metrik["sinif_ap50"]) if deger is not None},
            f"precision@conf{METRIK_GUVEN_ESIGI}": round(esikte["precision"], 4),
            f"recall@conf{METRIK_GUVEN_ESIGI}": round(esikte["recall"], 4),
            "elenen_gecersiz_kutu": gecersiz,
        },
    }
    return sonuc, tahminler, goruntuler


def tahminleri_yaz(tahminler: list[np.ndarray], goruntuler: list[Path], yol: Path) -> None:
    """Görüntü başına tespitleri JSON'a yazar. Jüri ya da başka bir kullanıcı aynı test setinde aynı
    kutuları alıp almadığını (tekrarlanabilirlik, şartname md. 5) sayıya bakmadan karşılaştırabilsin."""
    kayit = {goruntu.name: [[int(t[0]), round(float(t[1]), 4), *(round(float(v), 5) for v in t[2:6])]
                            for t in tespit]
             for goruntu, tespit in zip(goruntuler, tahminler)}
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps({"bicim": "sinif, guven, x1, y1, x2, y2 (0-1 normalize)", "tespitler": kayit},
                              ensure_ascii=False), encoding="utf-8")


def sonucu_yaz(sonuc: dict, yol: Path) -> None:
    def sonlu_mu(deger):
        if isinstance(deger, dict):
            return all(sonlu_mu(alt) for alt in deger.values())
        return not isinstance(deger, float) or math.isfinite(deger)

    if not sonlu_mu(sonuc):
        raise ValueError(f"sonuçta sonsuz ya da NaN değer var: {sonuc}")
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".json.tmp")
    gecici.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(gecici, yol)


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="BEAT: test-seti değerlendirmesi")
    ayristirici.add_argument("--test-seti", type=Path, required=True)
    ayristirici.add_argument("--sonuc", type=Path, required=True)
    ayristirici.add_argument("--tahminler", type=Path, default=None,
                             help="görüntü başına tespitlerin yazılacağı JSON (isteğe bağlı)")
    ayristirici.add_argument("--yedek", action="store_true", help="yedek (sıralı) motorla ölç")
    ayarlar = ayristirici.parse_args()
    siniflar, _, _ = test_setini_oku(ayarlar.test_seti)
    tespitci = Sam3Tespitci(siniflar, ayarlar.yedek)
    try:
        sonuc, tahminler, goruntuler = degerlendir_et(ayarlar.test_seti, tespitci)
    finally:                                                  # hangi yoldan çıkılırsa çıkılsın C7x düzgün bırakılır
        tespitci.kapat()
    # sonuc.json'dan hangi yolla ölçüldüğü anlaşılsın (ek_metrikler yalnız sayı kabul eder)
    sonuc["ek_metrikler"]["hizlandirici_tidl"], sonuc["ek_metrikler"]["yedek_motor"] = 1, int(tespitci.model.backup)
    if ayarlar.tahminler is not None:
        tahminleri_yaz(tahminler, goruntuler, ayarlar.tahminler)
    sonucu_yaz(sonuc, ayarlar.sonuc)
    print(json.dumps(sonuc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

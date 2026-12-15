#!/usr/bin/env python3
"""Kart günü sınaması: bir ya da birkaç derlenmiş model klasörünün (training/yolo_disa_aktar.py + tidl_derle.py çıktısı) kartın
hızlandırıcısında yüklenip yüklenmediğini ve ne kadar sürede çalıştığını ölçer.

Amaç: farklı TIDL araç sürümleriyle derlenmiş paketlerden hangisinin kartın Edge AI 11.0 ortamında çalıştığını
bulmak ve uçtan uca (ön işleme + hızlandırıcı + son işleme) ile yalnız hızlandırıcı süresini ayırmak.

Kartta (Edge AI ortamı yüklüyken):
    sudo su
    source /opt/t3-edgeai-env
    python3 src/paket_sina.py model_a model_b --goruntu ornek.jpg
Görüntü verilmezse 1280x720 sabit desenli bir görüntü kullanılır (yalnız hız ölçümü için).
Her paket ayrı bir süreçte denenir: biri çökerse (ör. sürüm uyuşmazlığı) diğerleri yine ölçülür.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ==== AYARLAR ====
ISINMA = 5
VARSAYILAN_TEKRAR = 50
ZAMAN_ASIMI_SN = 600   # tek paket için (ilk yükleme kartta birkaç saniye sürebilir)
YOGUN_ADAY = 3000      # kalabalık sahne sınaması: güven eşiğini geçen aday sayısı (gerçek kalabalık karelerde görülebilir)


def tek_paket_olc(model_dizini: Path, goruntu: Path | None, tekrar: int) -> dict:
    """Aynı süreç içinde bir paketi yükleyip ölçer; sonucu sözlük olarak döndürür."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cikarim import goruntu_oku, tespitci_olustur

    kare = goruntu_oku(goruntu) if goruntu else np.tile(
        np.linspace(0, 255, 1280, dtype=np.uint8)[None, :, None], (720, 1, 3))
    yukleme = time.perf_counter()
    tespitci = tespitci_olustur(model_dizini, None, "tidl")
    yukleme_ms = (time.perf_counter() - yukleme) * 1000
    tensor, _, _ = tespitci.on_isle(kare)
    for _ in range(ISINMA):
        tespitci.tespit_et(kare)
    uctan_uca, hizlandirici, on_isleme = [], [], []
    for _ in range(tekrar):
        baslangic = time.perf_counter()
        tespitler = tespitci.tespit_et(kare)
        uctan_uca.append((time.perf_counter() - baslangic) * 1000)
        baslangic = time.perf_counter()
        ciktilar = tespitci.oturum.run(tespitci.cikis_adlari, {tespitci.giris_adi: tensor})
        hizlandirici.append((time.perf_counter() - baslangic) * 1000)
        baslangic = time.perf_counter()
        tespitci.on_isle(kare)
        on_isleme.append((time.perf_counter() - baslangic) * 1000)
    son_isleme = yogun_son_isleme(tespitci, kare, ciktilar)
    return {
        "durum": "calisti",
        "derleme": tespitci.ayarlar.get("derleme", {}),
        "yukleme_ms": round(yukleme_ms, 1),
        "uctan_uca_ort_ms": round(float(np.mean(uctan_uca)), 2),
        "uctan_uca_p95_ms": round(float(np.percentile(uctan_uca, 95)), 2),
        "yalniz_oturum_ort_ms": round(float(np.mean(hizlandirici)), 2),
        "on_isleme_ort_ms": round(float(np.mean(on_isleme)), 2),
        "son_isleme_ort_ms": round(float(np.mean(uctan_uca) - np.mean(hizlandirici) - np.mean(on_isleme)), 2),
        "son_isleme_yogun_ms": son_isleme,
        "tespit_sayisi_guven_0_3": int((tespitler[:, 1] >= 0.3).sum()),
    }


def yogun_son_isleme(tespitci, kare, ciktilar) -> float:
    """Kalabalık sahnenin kötü durumu: YOGUN_ADAY hücrede güveni eşiğin üstüne çıkarılmış sahte çıktıyla kutu çözümü
    + NMS süresi (ms, ön işleme dahil değil). Gerçek görüntüde aday azdır; ölçümü bozan bu kötü durumdur."""
    rastgele = np.random.default_rng(0)
    sahte = [np.array(cikti, dtype=np.float32, copy=True) for cikti in ciktilar]
    sinif_kanali = 4 * tespitci.reg_max
    hucreler = [(seviye, satir, sutun) for seviye, cikti in enumerate(sahte)
                for satir in range(cikti.shape[2]) for sutun in range(cikti.shape[3])]
    for cikti in sahte:
        cikti[0, sinif_kanali:] = -20.0
    for indis in rastgele.choice(len(hucreler), min(YOGUN_ADAY, len(hucreler)), replace=False):
        seviye, satir, sutun = hucreler[indis]
        sahte[seviye][0, sinif_kanali, satir, sutun] = rastgele.uniform(-5, 3)

    class SabitOturum:
        def run(self, adlar, girisler):
            return sahte
    gercek_oturum, tespitci.oturum = tespitci.oturum, SabitOturum()
    try:
        tespitci.tespit_et(kare)
        sureler = []
        for _ in range(5):
            baslangic = time.perf_counter()
            tespitci.tespit_et(kare)
            sureler.append((time.perf_counter() - baslangic) * 1000)
        baslangic = time.perf_counter()
        tespitci.on_isle(kare)
        on_isleme = (time.perf_counter() - baslangic) * 1000
    finally:
        tespitci.oturum = gercek_oturum
    return round(float(np.median(sureler)) - on_isleme, 2)


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Derlenmiş paketleri kartın hızlandırıcısında sınar.")
    ayristirici.add_argument("model_dizinleri", type=Path, nargs="+")
    ayristirici.add_argument("--goruntu", type=Path, help="ölçümde kullanılacak görüntü (isteğe bağlı)")
    ayristirici.add_argument("--tekrar", type=int, default=VARSAYILAN_TEKRAR)
    ayristirici.add_argument("--json", type=Path, help="sonuçların yazılacağı dosya")
    ayristirici.add_argument("--tek", action="store_true", help=argparse.SUPPRESS)  # iç kullanım: alt süreç
    ayarlar = ayristirici.parse_args()

    if ayarlar.tek:  # alt süreç: tek paket, sonucu JSON olarak yaz
        print("SONUC " + json.dumps(tek_paket_olc(ayarlar.model_dizinleri[0], ayarlar.goruntu, ayarlar.tekrar)))
        return 0

    sonuclar = {}
    for model_dizini in ayarlar.model_dizinleri:
        komut = [sys.executable, __file__, str(model_dizini), "--tek", "--tekrar", str(ayarlar.tekrar)]
        if ayarlar.goruntu:
            komut += ["--goruntu", str(ayarlar.goruntu)]
        print(f"=== {model_dizini}", flush=True)
        try:
            surec = subprocess.run(komut, capture_output=True, text=True, timeout=ZAMAN_ASIMI_SN)
            satir = next((s for s in surec.stdout.splitlines() if s.startswith("SONUC ")), None)
            if surec.returncode == 0 and satir:
                sonuclar[str(model_dizini)] = json.loads(satir[6:])
            else:
                hata = (surec.stderr or surec.stdout).strip().splitlines()
                sonuclar[str(model_dizini)] = {"durum": "hata", "cikis_kodu": surec.returncode,
                                               "son_satirlar": hata[-5:]}
        except subprocess.TimeoutExpired:
            sonuclar[str(model_dizini)] = {"durum": "zaman_asimi"}
        sonuc = sonuclar[str(model_dizini)]
        if sonuc["durum"] == "calisti":
            derleme = sonuc["derleme"]
            print(f"  ÇALIŞTI | TIDL {derleme.get('tidl_araclari')} | {derleme.get('tensor_bit')} bit | "
                  f"uçtan uca {sonuc['uctan_uca_ort_ms']} ms (p95 {sonuc['uctan_uca_p95_ms']}) | "
                  f"yalnız oturum {sonuc['yalniz_oturum_ort_ms']} ms | yükleme {sonuc['yukleme_ms']} ms")
            print(f"  döküm: ön işleme {sonuc['on_isleme_ort_ms']} ms + hızlandırıcı {sonuc['yalniz_oturum_ort_ms']} ms + "
                  f"son işleme {sonuc['son_isleme_ort_ms']} ms | kalabalık sahnede ({YOGUN_ADAY} aday) son işleme "
                  f"{sonuc['son_isleme_yogun_ms']} ms")
        else:
            print(f"  ÇALIŞMADI ({sonuc['durum']}): " + " | ".join(sonuc.get("son_satirlar", [])))
    if ayarlar.json:
        ayarlar.json.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if any(s["durum"] == "calisti" for s in sonuclar.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

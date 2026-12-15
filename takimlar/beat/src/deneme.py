#!/usr/bin/env python3
"""Kart günü: kartın ortamını kaydeder, derlenmiş paketleri hızlandırıcıda dener, isteğe bağlı kamerayı sınar ve
bütün çıktıları tek klasörde toplar (bilgisayara geri getirilip incelenir). Hiçbir şeyi kurmaz, silmez, değiştirmez.

Kartta (Edge AI ortamı yüklüyken, repo kök dizininden):
    sudo su
    source /opt/t3-edgeai-env
    python3 takimlar/beat/src/deneme.py --paketler ~/kart-gunu/paketler
    python3 takimlar/beat/src/deneme.py --paketler ~/kart-gunu/paketler --kamera 0      # + 20 sn kamera kaydı

--paketler: her alt klasörü bir model paketi (model.onnx, model_bilgisi.json, artifacts/, derleme.json) olan klasör.
Aynı model farklı TIDL araç sürümleriyle (11_00_00_00, 11_00_08_00) derlenmiş olarak konur: hangisinin kartta
yüklendiği, model/ klasörüne hangi sürümün konacağını belirler.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# ==== AYARLAR ====
SRC = Path(__file__).resolve().parent
KAMERA_KARE = 300                # --kamera sınamasında işlenecek kare sayısı (kartın hızına göre ~20-60 sn)
KOMUT_ZAMAN_ASIMI = 900          # tek adım için (paket sınaması birkaç paketi sırayla yükler)
SISTEM_KOMUTLARI = {             # bilgi toplama; biri yoksa ya da hata verirse yalnız not düşülür
    "uname": ["uname", "-a"],
    "edgeai_paketi": ["apt-cache", "policy", "t3-gem-o1-edgeai"],
    "os_surumu": ["cat", "/etc/os-release"],
    "uenv": ["cat", "/boot/uEnv.txt"],
    "firmware": ["sh", "-c", "ls -la /lib/firmware | grep -i -E 'c7|dsp|j722s|am67|vision' || true"],
    "kameralar": ["sh", "-c", "ls -la /dev/video* 2>/dev/null || echo 'kamera aygıtı yok'"],
    "bellek": ["free", "-m"],
    "sicaklik": ["sh", "-c", "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null || true"],
}


def komut_calistir(komut: list[str], gunluk: Path, zaman_asimi: int = KOMUT_ZAMAN_ASIMI) -> int:
    """Komutu çalıştırır, çıktısını hem ekrana hem günlük dosyasına yazar; çıkış kodunu döndürür (-1 = başlamadı)."""
    print(f"\n$ {' '.join(komut)}", flush=True)
    try:
        surec = subprocess.run(komut, capture_output=True, text=True, timeout=zaman_asimi)
        cikti = (surec.stdout or "") + (surec.stderr or "")
        kod = surec.returncode
    except FileNotFoundError:
        cikti, kod = f"komut bulunamadı: {komut[0]}\n", -1
    except subprocess.TimeoutExpired:
        cikti, kod = f"zaman aşımı ({zaman_asimi} sn)\n", -1
    gunluk.write_text(f"$ {' '.join(komut)}\n{cikti}\n[çıkış kodu {kod}]\n", encoding="utf-8")
    print(cikti.rstrip()[-3000:], flush=True)
    return kod


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Kart günü: ortam kaydı, paket sınaması, kamera denemesi")
    ayristirici.add_argument("--paketler", type=Path, required=True, help="Model paketlerinin alt klasörler olarak durduğu klasör")
    ayristirici.add_argument("--goruntu", type=Path, help="paket sınamasında kullanılacak görüntü (isteğe bağlı)")
    ayristirici.add_argument("--kamera", help="kamera kaynağı (ör. 0); verilirse çalışan ilk paketle kayıt alınır")
    ayristirici.add_argument("--kamera-paketi", help="kamera sınamasında kullanılacak paketin klasör adı")
    ayristirici.add_argument("--tekrar", type=int, default=50, help="paket başına ölçüm turu (benzetimde düşük tutulur)")
    ayristirici.add_argument("--siniflar", type=Path, default=SRC.parent / "test-seti" / "siniflar.txt")
    ayristirici.add_argument("--cikti", type=Path, default=Path(f"deneme_{time.strftime('%Y%m%d_%H%M%S')}"))
    ayarlar = ayristirici.parse_args()

    paketler = sorted(klasor for klasor in ayarlar.paketler.iterdir() if (klasor / "model_bilgisi.json").is_file()) \
        if ayarlar.paketler.is_dir() else []
    if not paketler:
        print(f"HATA: {ayarlar.paketler} altında model_bilgisi.json içeren paket klasörü yok.", file=sys.stderr)
        return 2
    cikti = ayarlar.cikti.resolve()
    cikti.mkdir(parents=True, exist_ok=True)
    print(f"Çıktılar: {cikti}\nPaketler: {', '.join(paket.name for paket in paketler)}", flush=True)

    # 1) Sistem bilgisi
    for ad, komut in SISTEM_KOMUTLARI.items():
        komut_calistir(komut, cikti / f"sistem_{ad}.txt", zaman_asimi=30)
    # 2) Python ortamı (onnxruntime sağlayıcıları, numpy/OpenCV)
    komut_calistir([sys.executable, str(SRC / "ortam_raporu.py"), "--json", str(cikti / "ortam_raporu.json")],
                   cikti / "ortam_raporu.txt", zaman_asimi=120)
    # 3) Paketler hızlandırıcıda: her biri ayrı süreçte (sürüm uyuşmazlığı çökertse bile diğerleri ölçülür)
    sina = [sys.executable, str(SRC / "paket_sina.py"), *map(str, paketler), "--json", str(cikti / "paketler.json"),
            "--tekrar", str(ayarlar.tekrar)]
    if ayarlar.goruntu:
        sina += ["--goruntu", str(ayarlar.goruntu)]
    komut_calistir(sina, cikti / "paket_sina.txt")
    sonuclar = json.loads((cikti / "paketler.json").read_text(encoding="utf-8")) if (cikti / "paketler.json").is_file() else {}
    calisanlar = [Path(yol) for yol, sonuc in sonuclar.items() if sonuc.get("durum") == "calisti"]

    # 4) Kamera: çalışan bir paketle kısa kayıt (yayın kapalı; kayıt dosyası çıktıya)
    kamera_kodu = None
    if ayarlar.kamera is not None:
        secilen = next((paket for paket in calisanlar if paket.name == ayarlar.kamera_paketi), None) \
            if ayarlar.kamera_paketi else (calisanlar[0] if calisanlar else None)
        if secilen is None:
            print("\nKAMERA ATLANDI: hızlandırıcıda çalışan (istenen) paket yok.", flush=True)
        else:
            kamera_kodu = komut_calistir(
                [sys.executable, str(SRC / "kamera.py"), "--kaynak", ayarlar.kamera, "--model-dizini", str(secilen),
                 "--siniflar", str(ayarlar.siniflar), "--port", "0", "--kare-sayisi", str(KAMERA_KARE),
                 "--kayit", str(cikti / f"kamera_{secilen.name}.mp4")], cikti / "kamera.txt")

    # 5) Özet
    satirlar = [f"Kart günü özeti ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    for paket in paketler:
        sonuc = sonuclar.get(str(paket), {"durum": "sınanmadı"})
        if sonuc.get("durum") == "calisti":
            satirlar.append(f"ÇALIŞTI   {paket.name}: TIDL {sonuc['derleme'].get('tidl_araclari')}, uçtan uca "
                            f"{sonuc['uctan_uca_ort_ms']} ms (p95 {sonuc['uctan_uca_p95_ms']}), yalnız oturum "
                            f"{sonuc['yalniz_oturum_ort_ms']} ms")
            satirlar.append(f"          döküm: ön işleme {sonuc.get('on_isleme_ort_ms')} ms, son işleme "
                            f"{sonuc.get('son_isleme_ort_ms')} ms, kalabalık sahnede son işleme {sonuc.get('son_isleme_yogun_ms')} ms")
        else:
            satirlar.append(f"ÇALIŞMADI {paket.name}: {sonuc.get('durum')} {' | '.join(sonuc.get('son_satirlar', []))[-300:]}")
    surumler = sorted({sonuclar[str(paket)]["derleme"].get("tidl_araclari") for paket in calisanlar})
    satirlar += ["", f"Kartta çalışan TIDL araç sürümü: {', '.join(surumler) if surumler else 'YOK'}"]
    if kamera_kodu is not None:
        satirlar.append(f"Kamera sınaması: {'tamam' if kamera_kodu == 0 else 'HATA'} (kamera.txt)")
    satirlar += ["", "Bu klasörün tamamını bilgisayara getirin (scp -r ya da USB bellek)."]
    (cikti / "OZET.txt").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    print("\n" + "\n".join(satirlar), flush=True)
    return 0 if calisanlar else 1


if __name__ == "__main__":
    sys.exit(main())

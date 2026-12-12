#!/usr/bin/env python3
"""Kartın yazılım ortamını raporlar; hiçbir şeyi değiştirmez ve hiçbir şey kurmaz.

Amaç: requirements.txt ve çıkarım kodu yazılmadan ÖNCE referans ortamda (T3 Gemstone OS Minimal
v2026.1 + t3-gem-o1-edgeai 11.0) neyin hazır geldiğini kanıtla görmek. Örneğin numpy'ın sürümü
bilinmeden requirements.txt'ye farklı bir numpy sabitlemek, takımın sanal ortamında onnxruntime'ın
derlendiği numpy'ı gölgeleyebilir.

Kartta (Edge AI ortamı yüklüyken):
    sudo su
    source /opt/t3-edgeai-env
    python3 src/ortam_raporu.py --json /tmp/ortam_raporu.json   (root'un dosyası repoda kalmasın diye /tmp)

Yalnızca Python standart kütüphanesini kullanır; diğer paketler varsa sürümleri okunur.
Windows'ta da çalışır (karta özgü bölümler "yok" görünür).
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# ==== AYARLAR ====
# Sürümü sorulacak apt paketleri: ilk dördü olcum/calistir.py'nin de kaydettiği Edge AI paketleri.
APT_PAKETLERI = ("t3-gem-o1-edgeai", "t3-edgeai-dev", "arm-tidl-j722s", "t3-onnxruntime",
                 "python3-numpy", "python3-opencv", "python3-yaml", "python3-pil", "gstreamer1.0-tools")
# Varlığı ve sürümü denetlenecek Python modülleri (içe aktarma adı).
PYTHON_MODULLERI = ("numpy", "onnxruntime", "cv2", "PIL", "yaml", "tflite_runtime")
EDGEAI_ORTAM_DOSYASI = Path("/opt/t3-edgeai-env")
UENV_DOSYASI = Path("/boot/uEnv.txt")
OVERLAY_KLASORU = Path("/proc/device-tree/chosen/overlays")
EDGEAI_OVERLAY = "k3-am67a-t3-gem-o1-edgeai-apps.dtbo"


def komut_ciktisi(komut: list[str]) -> str | None:
    """Komut yoksa ya da hata verirse None; asılı kalmasın diye 20 sn sınırı var."""
    if shutil.which(komut[0]) is None:
        return None
    try:
        sonuc = subprocess.run(komut, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return sonuc.stdout.strip() if sonuc.returncode == 0 else None


def apt_surumleri() -> dict:
    surumler = {}
    for paket in APT_PAKETLERI:
        cikti = komut_ciktisi(["dpkg-query", "-W", "-f=${Status}|${Version}", paket])
        if cikti is None:
            surumler[paket] = None
            continue
        durum, _, surum = cikti.partition("|")
        surumler[paket] = surum if durum.split()[-1:] == ["installed"] else None
    return surumler


def modul_bilgisi(ad: str) -> dict:
    try:
        modul = importlib.import_module(ad)
    except Exception as hata:  # ImportError dışında paylaşımlı kütüphane hataları da olabilir
        return {"var": False, "hata": f"{type(hata).__name__}: {hata}"[:300]}
    bilgi = {"var": True, "surum": getattr(modul, "__version__", None), "yol": getattr(modul, "__file__", None)}
    if ad == "onnxruntime":
        # Listede TIDLExecutionProvider yoksa hızlandırıcı kullanılamaz (şartname md. 4, adım 4).
        bilgi["saglayicilar"] = modul.get_available_providers()
    if ad == "cv2":
        yapim = modul.getBuildInformation()
        # Kamera için GStreamer ve V4L desteği önemli: CSI kamera GStreamer hattıyla açılır.
        bilgi["gstreamer"] = next((satir.split(":", 1)[1].strip() for satir in yapim.splitlines()
                                   if satir.strip().startswith("GStreamer:")), None)
        bilgi["v4l"] = next((satir.split(":", 1)[1].strip() for satir in yapim.splitlines()
                             if satir.strip().startswith("v4l/v4l2:")), None)
    return bilgi


def isletim_sistemi() -> str:
    try:
        for satir in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if satir.startswith("PRETTY_NAME="):
                return satir.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()


def bellek_mb() -> int | None:
    try:
        for satir in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if satir.startswith("MemTotal:"):
                return int(satir.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def overlay_bilgisi() -> dict:
    uenv_satiri = None
    try:
        uenv_satiri = next((satir.strip() for satir in UENV_DOSYASI.read_text(encoding="utf-8").splitlines()
                            if satir.strip().startswith("overlays=")), None)
    except OSError:
        pass
    yuklu = sorted(yol.name for yol in OVERLAY_KLASORU.iterdir()) if OVERLAY_KLASORU.is_dir() else None
    return {
        "uenv_overlays_satiri": uenv_satiri,
        "yuklu_overlaylar": yuklu,
        "edgeai_overlay_uenvde": bool(uenv_satiri and EDGEAI_OVERLAY in uenv_satiri),
    }


def rapor_olustur() -> dict:
    root = os.geteuid() == 0 if hasattr(os, "geteuid") else None
    disk = shutil.disk_usage(Path.cwd())
    return {
        "python": {"surum": platform.python_version(), "yorumlayici": sys.executable,
                   "sanal_ortam": os.environ.get("VIRTUAL_ENV")},
        "sistem": {"isletim_sistemi": isletim_sistemi(), "cekirdek": platform.release(),
                   "mimari": platform.machine(), "root": root, "bellek_mb": bellek_mb(),
                   "bos_disk_mb": disk.free // (1024 * 1024)},
        "edgeai": {
            "ortam_dosyasi_var": EDGEAI_ORTAM_DOSYASI.is_file(),
            # source /opt/t3-edgeai-env yapıldıysa bu adlarla değişkenler tanımlı olur.
            # "SOC" tam ad olarak aranır; alt dize olarak "SOCKET" gibi ilgisiz adları da yakalar.
            "ortam_degiskenleri": sorted(ad for ad in os.environ
                                         if ad.upper() == "SOC" or "TIDL" in ad.upper() or "EDGEAI" in ad.upper()),
            "apt_paketleri": apt_surumleri(),
            **overlay_bilgisi(),
        },
        "python_modulleri": {ad: modul_bilgisi(ad) for ad in PYTHON_MODULLERI},
        "kameralar": sorted(glob.glob("/dev/video*")),
    }


def ozet_yazdir(rapor: dict) -> None:
    sistem, edgeai, moduller = rapor["sistem"], rapor["edgeai"], rapor["python_modulleri"]
    print(f"Python {rapor['python']['surum']} | {sistem['isletim_sistemi']} | {sistem['mimari']} | "
          f"root={sistem['root']} | RAM {sistem['bellek_mb']} MB | boş disk {sistem['bos_disk_mb']} MB")
    print(f"Edge AI ortam dosyası: {'var' if edgeai['ortam_dosyasi_var'] else 'YOK'} | "
          f"overlay uEnv'de: {'evet' if edgeai['edgeai_overlay_uenvde'] else 'HAYIR'} | "
          f"ortam değişkenleri: {', '.join(edgeai['ortam_degiskenleri']) or 'yok (source edildi mi?)'}")
    for paket, surum in edgeai["apt_paketleri"].items():
        print(f"  apt  {paket:<22} {surum or '-'}")
    for ad, bilgi in moduller.items():
        if bilgi["var"]:
            ek = ""
            if "saglayicilar" in bilgi:
                ek = f" | sağlayıcılar: {', '.join(bilgi['saglayicilar'])}"
            if "gstreamer" in bilgi:
                ek = f" | GStreamer: {bilgi['gstreamer']} | V4L: {bilgi['v4l']}"
            print(f"  py   {ad:<22} {bilgi['surum'] or '?'}{ek}")
        else:
            print(f"  py   {ad:<22} YOK ({bilgi['hata']})")
    print(f"Kameralar: {', '.join(rapor['kameralar']) or 'yok'}")
    ort = moduller["onnxruntime"]
    if not (ort["var"] and "TIDLExecutionProvider" in ort.get("saglayicilar", [])):
        print("\nUYARI: TIDLExecutionProvider görünmüyor. 'sudo su' + 'source /opt/t3-edgeai-env' yapıldı mı, "
              f"/boot/uEnv.txt'de {EDGEAI_OVERLAY} var mı ve kart yeniden başlatıldı mı?")


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Kartın yazılım ortamını raporlar (salt okunur).")
    ayristirici.add_argument("--json", type=Path, help="raporun tamamının yazılacağı JSON dosyası")
    ayarlar = ayristirici.parse_args()
    rapor = rapor_olustur()
    ozet_yazdir(rapor)
    if ayarlar.json:
        ayarlar.json.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nRapor yazıldı: {ayarlar.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

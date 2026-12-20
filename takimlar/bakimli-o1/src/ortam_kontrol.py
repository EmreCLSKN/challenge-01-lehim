"""T3 Gemstone O1 donanım, sensör ve Edge AI ortam tanılama aracı.

Uzaktan erişim veya fiziksel O1 kartında tek komutla şunları denetler:
  - Sistem bilgisi, /opt/t3-edgeai-env, t3-gem-o1-edgeai paket sürümü
  - ONNX Runtime sağlayıcıları (TIDLExecutionProvider)
  - Model ve TIDL artifact dosyaları
  - Yerleşik ICM-20948 IMU (/dev/spidev0.3, WHO_AM_I=0xEA) ve örnek okuma
  - I2C veri yolları, kamera aygıtları (/dev/video*) ve GREEN/RED LED erişimi

Kullanım:
    sudo python3 src/ortam_kontrol.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any


def komut_ciktisi(komut: list[str]) -> str | None:
    try:
        r = subprocess.run(komut, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def main() -> None:
    kok = Path(__file__).resolve().parent.parent
    rapor: dict[str, Any] = {
        "sistem": platform.platform(),
        "mimari": platform.machine(),
        "python": platform.python_version(),
        "uid": getattr(os, "geteuid", lambda: -1)(),
        "edgeai_env_var": Path("/opt/t3-edgeai-env").is_file(),
        "dpkg_edgeai": komut_ciktisi(["dpkg-query", "-W", "-f=${Version}", "t3-gem-o1-edgeai"]),
        "uenv_overlays": None,
        "onnxruntime_saglayicilar": [],
        "tidl_hazir": False,
        "spidev_aygitlari": sorted(str(p) for p in Path("/dev").glob("spidev*")) if Path("/dev").is_dir() else [],
        "i2c_aygitlari": sorted(str(p) for p in Path("/dev").glob("i2c-*")) if Path("/dev").is_dir() else [],
        "kamera_aygitlari": sorted(str(p) for p in Path("/dev").glob("video*")) if Path("/dev").is_dir() else [],
        "led_yesil": Path("/sys/class/leds/GREEN/brightness").is_file(),
        "led_kirmizi": Path("/sys/class/leds/RED/brightness").is_file(),
        "imu_durum": "denenmedi",
        "model_dosyalari": [],
    }

    uenv = Path("/boot/uEnv.txt")
    if uenv.is_file():
        for satir in uenv.read_text(encoding="utf-8", errors="ignore").splitlines():
            if satir.strip().startswith("overlays="):
                rapor["uenv_overlays"] = satir.strip()
                break

    try:
        import onnxruntime as ort

        sag = ort.get_available_providers()
        rapor["onnxruntime_saglayicilar"] = sag
        rapor["tidl_hazir"] = "TIDLExecutionProvider" in sag
    except Exception as exc:
        rapor["onnxruntime_hata"] = str(exc)

    model_dizini = kok / "model"
    if model_dizini.is_dir():
        rapor["model_dosyalari"] = sorted(
            str(p.relative_to(model_dizini)) for p in model_dizini.rglob("*") if p.is_file()
        )

    if Path("/dev/spidev0.3").exists():
        try:
            from imu_okuyucu import ICM20948SpiOkuyucu

            with ICM20948SpiOkuyucu("/dev/spidev0.3") as imu:
                ax, ay, az = imu.ivme_oku_g()
                rapor["imu_durum"] = f"OK (WHO_AM_I=0xEA, ax={ax:.3f}g, ay={ay:.3f}g, az={az:.3f}g)"
        except Exception as exc:
            rapor["imu_durum"] = f"HATA: {exc}"
    else:
        rapor["imu_durum"] = "/dev/spidev0.3 yok"

    print(json.dumps(rapor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

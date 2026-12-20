"""Yerli Yerinde ONNX Runtime TIDLExecutionProvider çalıştırıcısı (AM67A / J722S, SDK 11.0).

Bu modül yalnızca derlenmiş TIDL artefaktları (model/artifacts/*tidl_net.bin) ve
TIDLExecutionProvider mevcutsa çalışır; sessiz CPU geri dönüşü yapmaz.
"""

from __future__ import annotations

import os
import json
import hashlib
from pathlib import Path
import platform

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "model" / "yerli-yerinde.onnx"
DEFAULT_ARTIFACTS = ROOT / "model" / "artifacts"
DEFAULT_MEM_DEVICE = Path("/dev/mem")
INPUT_NAME = "rgb"
INPUT_SHAPE = (1, 3, 192, 256)
OUTPUT_NAME = "slots"
OUTPUT_SHAPE = (1, 32, 3, 4)
PROVIDER = "TIDLExecutionProvider"


def _can_rw_device(path: Path) -> bool:
    """Etkili kullanıcı kimliğiyle aygıt okuma/yazma iznini denetler (aygıtı açmaz)."""
    if os.access in getattr(os, "supports_effective_ids", set()):
        return bool(os.access(path, os.R_OK | os.W_OK, effective_ids=True))
    return bool(os.access(path, os.R_OK | os.W_OK))


def runtime_access_check(
    *,
    system: str | None = None,
    machine: str | None = None,
    mem_device: Path = DEFAULT_MEM_DEVICE,
    euid: int | None = None,
) -> tuple[bool, str | None]:
    """Linux aarch64 (O1) üzerinde yerel TIDL kütüphanesine girmeden önce cihaz erişimini denetler.

    Yalnız Linux aarch64/arm64 ortamında çalışır; x86 emülasyonu ve diğer hostları kısıtlamaz.
    """
    sys_name = platform.system() if system is None else system
    arch = (platform.machine() if machine is None else machine).lower()
    if sys_name != "Linux" or arch not in ("aarch64", "arm64"):
        return True, None
    if not mem_device.exists():
        return (
            False,
            f"TIDL donanım bellek aygıtı ({mem_device}) bulunamadı; "
            "yerel TIDL kütüphanesi çağrılmadı (sessiz CPU geri dönüşü kapalıdır). "
            "Referans O1 ortamını kontrol edin veya CPU için --backend opencv kullanın.",
        )
    if _can_rw_device(mem_device):
        return True, None
    uid = os.geteuid() if (euid is None and hasattr(os, "geteuid")) else euid
    uid_note = f" (euid={uid})" if uid is not None else ""
    return (
        False,
        f"TIDL hızlandırıcısı için {mem_device} okuma/yazma yetkisi gerekli{uid_note}; "
        "yetkisiz kullanıcıda yerel TIDL kütüphanesi çağrılmadı (sessiz CPU geri dönüşü kapalıdır). "
        "O1'de TIDL için yetkili oturum (sudo) kullanın veya CPU için --backend opencv seçin.",
    )


def artifact_checksums(directory: Path) -> dict[str, str]:
    """TI çalışma zamanına verilen dosyaları aynı derlemeye bağla."""
    nets = sorted(directory.glob("*tidl_net.bin"))
    if not nets:
        raise RuntimeError("TIDL ağ dosyası bulunamadı.")
    paths = [directory / "allowedNode.txt", directory / "onnxrtMetaData.txt"]
    for net in nets:
        paths.extend((net, net.with_name(net.name.removesuffix("net.bin") + "io_1.bin")))
    result = {}
    for item in paths:
        if item.is_symlink() or not item.is_file() or not item.stat().st_size:
            raise RuntimeError(f"TIDL çalışma dosyası eksik veya geçersiz: {item.name}")
        result[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
    return result


class Tidl:
    """Derlenmiş Yerli Yerinde modelini AM67A/J722S C7x+MMA üzerinde TIDLExecutionProvider ile çalıştırır."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        tidl_tools_path: str | Path | None = None,
        debug_level: int = 0,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS
        )

        if not self.model_path.is_file():
            raise RuntimeError(f"ONNX modeli bulunamadı: {self.model_path}")

        net_bins = (
            sorted(self.artifacts_dir.glob("*tidl_net.bin"))
            if self.artifacts_dir.is_dir()
            else []
        )
        if not net_bins:
            raise RuntimeError(
                f"TIDL derleme çıktıları bulunamadı ({self.artifacts_dir}/*tidl_net.bin). "
                "Önce x86 Linux üzerinde training/compile_tidl.py ile derleyin; "
                "sessiz CPU geri dönüşü kapalıdır."
            )

        meta_path = self.artifacts_dir / "compile_meta.json"
        if not meta_path.is_file():
            raise RuntimeError("TIDL derlemesi eksik. compile_meta.json bulunamadı.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("model_sha256") != hashlib.sha256(self.model_path.read_bytes()).hexdigest()
                or meta.get("preprocessing") != "1 - normalized RGB"):
            raise RuntimeError("TIDL dosyaları güncel ONNX modeliyle eşleşmiyor. Yeniden derleyin.")
        if (meta.get("subgraphs") != len(net_bins)
                or meta.get("artifact_sha256") != artifact_checksums(self.artifacts_dir)):
            raise RuntimeError("TIDL derleme dosyalarının özeti eşleşmiyor. Aynı derlemeyi bütünüyle kopyalayın.")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime bulunamadı. T3 Gemstone O1 üzerinde /opt/t3-edgeai-env "
                "(t3-onnxruntime) ortamını etkinleştirin; sessiz CPU geri dönüşü kapalıdır."
            ) from exc

        available = list(ort.get_available_providers())
        if PROVIDER not in available:
            raise RuntimeError(
                f"{PROVIDER} bulunamadı (mevcut sağlayıcılar: {available}). "
                "Standart PyPI onnxruntime yerine TI SDK 11.0 / t3-onnxruntime kullanın; "
                "sessiz CPU geri dönüşü kapalıdır."
            )

        access_ok, access_err = runtime_access_check()
        if not access_ok:
            raise RuntimeError(access_err)

        tools_path = (
            os.environ.get("TIDL_TOOLS_PATH", "")
            if tidl_tools_path is None
            else str(tidl_tools_path)
        )
        provider_options = {
            "tidl_tools_path": tools_path,
            "artifacts_folder": str(self.artifacts_dir),
            "platform": "J7",
            "version": "7.2",  # TI 11_00_06_00 örneğiyle aynı sağlayıcı seçeneği
            "debug_level": int(debug_level),
        }

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3 if int(debug_level) == 0 else 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=[PROVIDER, "CPUExecutionProvider"],
            provider_options=[provider_options, {}],
        )

        active = list(self.session.get_providers())
        if PROVIDER not in active:
            raise RuntimeError(
                f"{PROVIDER} oturuma bağlanamadı (etkin sağlayıcılar: {active}); "
                "sessiz CPU geri dönüşü engellendi."
            )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or inputs[0].name != INPUT_NAME:
            found_in = inputs[0].name if inputs else None
            raise RuntimeError(
                f"Beklenen model girdisi '{INPUT_NAME}', bulunan '{found_in}'."
            )
        if not outputs or outputs[0].name != OUTPUT_NAME:
            found_out = outputs[0].name if outputs else None
            raise RuntimeError(
                f"Beklenen model çıktısı '{OUTPUT_NAME}', bulunan '{found_out}'."
            )

        self.input_name = INPUT_NAME
        self.output_name = OUTPUT_NAME
        if hasattr(self.session, "disable_fallback"):
            self.session.disable_fallback()
        self.providers = active
        self.subgraphs = len(net_bins)

    def run(self, x: np.ndarray) -> np.ndarray:
        """(1, 3, 192, 256) float32 [0..1] (1 - beyaz dengeli RGB) NCHW girdisini çalıştırıp (1, 32, 3, 4) float32 ndarray döndürür."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.shape != INPUT_SHAPE:
            raise ValueError(
                f"Beklenen girdi şekli {INPUT_SHAPE}, gelen {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Girdi tensörü sonlu olmayan değer içeriyor.")

        raw = self.session.run([self.output_name], {self.input_name: arr})[0]
        result = np.ascontiguousarray(raw, dtype=np.float32)
        if (
            not isinstance(result, np.ndarray)
            or result.shape != OUTPUT_SHAPE
            or not np.isfinite(result).all()
        ):
            raise RuntimeError(
                f"Beklenmeyen TIDL çıktısı: şekil={getattr(result, 'shape', None)}."
            )
        return result

#!/usr/bin/env python3
"""T3 Gemstone O1 (AM67A / J722S) tek komutlu TIDL hazırlık denetimi.

Ağ, kamera, kök yetkisi, disk yazımı veya yeni bağımlılık gerektirmez.
Yalnızca tek sentetik çiftte kart hazırlığını sınar; resmî ölçüm yerine geçmez.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import Engine, GRID, classify, compare, demo  # noqa: E402
from tidl import DEFAULT_ARTIFACTS, DEFAULT_MODEL, PROVIDER, artifact_checksums  # noqa: E402

EXIT_OK = 0
EXIT_DEVICE_OR_SDK = 2
EXIT_BUNDLE = 3
EXIT_TIDL = 4
EXIT_PARITY = 5

EXPECTED_NODES = 16
EXPECTED_TENSOR_BITS = 16
SOC_TOKENS = ("j722s", "am67a")
BOARD_TOKENS = ("t3,gem-o1", "t3-gem-o1", "t3_gem_o1", "gemstone o1", "gem-o1")
DEFAULT_DT_PATHS = (
    Path("/proc/device-tree/compatible"),
    Path("/proc/device-tree/model"),
    Path("/sys/firmware/devicetree/base/compatible"),
    Path("/sys/firmware/devicetree/base/model"),
    Path("/sys/devices/soc0/family"),
    Path("/sys/devices/soc0/soc_id"),
)
DEFAULT_EDGEAI_ENV = Path("/opt/t3-edgeai-env")
MIXED_EXPECTED = {"A2": "missing", "B3": "wrong", "C2": "extra"}


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _read_dt_entries(paths: tuple[Path, ...]) -> list[str]:
    entries: list[str] = []
    for path in paths:
        try:
            if not path.is_file():
                continue
            raw = path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            cleaned = " ".join(raw.split())
            if cleaned:
                entries.append(cleaned)
        except OSError:
            continue
    return entries


def check_device_evidence(
    *,
    system: str | None = None,
    machine: str | None = None,
    release: str | None = None,
    dt_paths: tuple[Path, ...] | None = None,
    edgeai_env: Path = DEFAULT_EDGEAI_ENV,
) -> tuple[bool, dict, str]:
    """Linux aarch64 AM67A/J722S donanım ve referans SDK kanıtını denetler."""
    sys_name = platform.system() if system is None else system
    arch = platform.machine() if machine is None else machine
    rel = platform.release() if release is None else release
    paths = DEFAULT_DT_PATHS if dt_paths is None else tuple(dt_paths)

    details = {
        "sistem": sys_name,
        "mimari": arch,
        "wsl": "microsoft" in rel.lower(),
        "soc": None,
        "kart_teyitli": False,
        "sdk_ortami": False,
    }

    if sys_name != "Linux" or arch.lower() not in ("aarch64", "arm64") or details["wsl"]:
        return False, details, f"Bu ortamda ({sys_name}/{arch}) O1 doğrulanamıyor. Komutu kartta çalıştırın."

    lowered = " ".join(_read_dt_entries(paths)).lower()
    soc = next((tok for tok in SOC_TOKENS if tok in lowered), None)
    board = any(tok in lowered for tok in BOARD_TOKENS)
    details["soc"] = soc
    details["kart_teyitli"] = bool(soc and board)

    if not soc:
        return False, details, "Cihaz bilgilerinde AM67A veya J722S işlemci ailesi bulunamadı."

    env_ok = Path(edgeai_env).is_file()
    details["sdk_ortami"] = env_ok
    if not env_ok:
        return False, details, "/opt/t3-edgeai-env bulunamadı. Referans Edge AI kurulumunu kontrol edin."

    if details["kart_teyitli"]:
        return True, details, f"T3 Gemstone O1 (Linux/{arch}, SoC={soc}, SDK ortamı var)."
    return True, details, f"O1 ile uyumlu donanım (SoC={soc}, marka teyitsiz, SDK ortamı var)."


def check_bundle(
    model_path: Path = DEFAULT_MODEL,
    artifacts_dir: Path = DEFAULT_ARTIFACTS,
) -> tuple[bool, dict, str]:
    """ONNX, INT16 artefakt SHA256 bütünlüğü ve 16/16 tek alt grafik denetimi."""
    model_path = Path(model_path)
    artifacts_dir = Path(artifacts_dir)
    details: dict = {"alt_grafik": 0, "atanan_dugum": 0, "toplam_dugum": 0, "bit": None}

    if not model_path.is_file():
        return False, details, f"ONNX modeli yok: {model_path.name}"
    if not artifacts_dir.is_dir():
        return False, details, "model/artifacts klasörü yok."

    meta_path = artifacts_dir / "compile_meta.json"
    if not meta_path.is_file():
        return False, details, "compile_meta.json yok."

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        return False, details, f"Model veya meta okunamadı: {exc}"

    if not isinstance(meta, dict):
        return False, details, "compile_meta.json nesne (dict) değil."

    if meta.get("model_sha256") != model_sha or meta.get("preprocessing") != "1 - normalized RGB":
        return False, details, "TIDL paketi güncel ONNX veya ön işleme ile uyuşmuyor."

    bits = meta.get("tensor_bits")
    details["bit"] = bits
    if type(bits) is not int or bits != EXPECTED_TENSOR_BITS:
        return False, details, f"INT16 (tensor_bits=16) gerekli, bulunan: {bits!r}."

    net_bins = sorted(artifacts_dir.glob("*tidl_net.bin"))
    details["alt_grafik"] = len(net_bins)
    if len(net_bins) != 1 or meta.get("subgraphs") != 1:
        return False, details, f"Tek alt grafik gerekli, bulunan: {len(net_bins)}."

    try:
        checksums = artifact_checksums(artifacts_dir)
    except (RuntimeError, OSError) as exc:
        return False, details, str(exc)

    if meta.get("artifact_sha256") != checksums:
        return False, details, "TIDL dosya SHA256 özeti uyuşmuyor."

    try:
        allowed_tokens = (artifacts_dir / "allowedNode.txt").read_text(encoding="utf-8", errors="replace").split()
        meta_lines = (artifacts_dir / "onnxrtMetaData.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return False, details, f"TIDL metin dosyası okunamadı: {exc}"

    meta_kv = dict(line.split("=", 1) for line in meta_lines if "=" in line)
    try:
        total_nodes = int(meta_kv.get("numGraphNodes", "0"))
        sg_count = int(allowed_tokens[0]) if allowed_tokens else 0
        delegated = int(allowed_tokens[1]) if len(allowed_tokens) > 1 else 0
    except ValueError:
        return False, details, "allowedNode.txt veya onnxrtMetaData.txt biçimi bozuk."

    details["toplam_dugum"] = total_nodes
    details["atanan_dugum"] = delegated
    expected_allowed = ["1", str(EXPECTED_NODES)] + [str(i) for i in range(EXPECTED_NODES)]
    if (
        sg_count != 1
        or total_nodes != EXPECTED_NODES
        or delegated != EXPECTED_NODES
        or allowed_tokens != expected_allowed
        or meta_kv.get("0:inDataNames") != "rgb"
        or meta_kv.get("0:outDataNames") != "slots"
    ):
        return False, details, f"Eksik delegasyon: alt_grafik={sg_count}, düğüm={delegated}/{total_nodes}."

    return True, details, f"INT16 paket geçerli (1 alt grafik, {delegated}/{total_nodes} C7x düğümü)."


def check_tidl_engine(engine_factory=None) -> tuple[bool, object | None, dict, str]:
    """Zorunlu TIDL motorunu açar; CPU geri dönüşünü reddeder."""
    factory = Engine if engine_factory is None else engine_factory
    details: dict = {"motor": None, "saglayicilar": [], "alt_grafik": 0}
    try:
        engine = factory("tidl")
    except Exception as exc:
        return False, None, details, f"TIDL başlatılamadı (source /opt/t3-edgeai-env?): {exc}"

    accel = getattr(engine, "accelerator", None)
    providers = list(getattr(accel, "providers", [])) if accel is not None else []
    subgraphs = int(getattr(accel, "subgraphs", 0)) if accel is not None else 0
    details = {"motor": getattr(engine, "name", None), "saglayicilar": providers, "alt_grafik": subgraphs}

    if details["motor"] != "TIDL EP" or accel is None or PROVIDER not in providers or subgraphs != 1:
        return False, None, details, f"TIDL sağlayıcısı doğrulanamadı (motor={details['motor']}, alt_grafik={subgraphs})."

    return True, engine, details, f"TIDL etkin ({PROVIDER}, alt_grafik=1)."


def check_parity(tidl_engine, cpu_engine=None, scenario: str = "mixed") -> tuple[bool, dict, str]:
    """Tek sentetik çiftte TIDL ve OpenCV CPU karar eşitliğini sınar."""
    ref_grid, now_grid = demo(scenario)
    cpu = Engine("opencv") if cpu_engine is None else cpu_engine

    cpu_ref, cpu_now = cpu.encode(ref_grid), cpu.encode(now_grid)
    tidl_ref, tidl_now = tidl_engine.encode(ref_grid), tidl_engine.encode(now_grid)

    cpu_labels, cpu_dist = classify(cpu_ref, cpu_now)
    tidl_labels, tidl_dist = classify(tidl_ref, tidl_now)
    cpu_dec, tidl_dec = compare(cpu_ref, cpu_now), compare(tidl_ref, tidl_now)

    changed = [GRID[i] for i in range(len(GRID)) if int(cpu_labels[i]) != int(tidl_labels[i])]
    max_diff = float(np.abs(cpu_dist.diagonal() - tidl_dist.diagonal()).max())
    faults = {c["slot"]: c["state"] for c in tidl_dec["cells"] if c["state"] != "ok"}

    details = {
        "senaryo": scenario,
        "degisen_goz_sayisi": len(changed),
        "degisen_gozler": changed,
        "maks_mesafe_farki": round(max_diff, 6),
        "tidl_hatalar": faults,
    }

    if changed or cpu_dec["ok"] != tidl_dec["ok"] or cpu_dec["actions"] != tidl_dec["actions"]:
        return False, details, f"'{scenario}' denemesinde TIDL/CPU kararı farklı ({changed or 'öneri'})."

    if scenario == "mixed" and faults != MIXED_EXPECTED:
        return False, details, f"'mixed' beklenen hataları vermedi ({faults})."

    return True, details, f"'{scenario}' 12/12 gözde CPU ile eşit (maks mesafe farkı={max_diff:.5f})."


def run_checks(
    *,
    scenario: str = "mixed",
    model_path: Path = DEFAULT_MODEL,
    artifacts_dir: Path = DEFAULT_ARTIFACTS,
    device_kwargs: dict | None = None,
    tidl_factory=None,
    cpu_engine=None,
) -> tuple[int, dict]:
    """Hazırlık adımlarını sırayla çalıştırır; ilk hatada durur."""
    steps: list[dict] = []

    ok, info, msg = check_device_evidence(**(device_kwargs or {}))
    steps.append({"adim": "cihaz", "basarili": ok, "mesaj": msg, "detay": info})
    if not ok:
        return EXIT_DEVICE_OR_SDK, {"hazir": False, "kod": EXIT_DEVICE_OR_SDK, "adimlar": steps}

    ok, info, msg = check_bundle(model_path=model_path, artifacts_dir=artifacts_dir)
    steps.append({"adim": "paket", "basarili": ok, "mesaj": msg, "detay": info})
    if not ok:
        return EXIT_BUNDLE, {"hazir": False, "kod": EXIT_BUNDLE, "adimlar": steps}

    ok, tidl_engine, info, msg = check_tidl_engine(engine_factory=tidl_factory)
    steps.append({"adim": "tidl", "basarili": ok, "mesaj": msg, "detay": info})
    if not ok:
        return EXIT_TIDL, {"hazir": False, "kod": EXIT_TIDL, "adimlar": steps}

    try:
        ok, info, msg = check_parity(tidl_engine, cpu_engine=cpu_engine, scenario=scenario)
    except Exception as exc:
        steps.append({"adim": "esitlik", "basarili": False, "mesaj": f"Karşılaştırma hatası: {exc}", "detay": {}})
        return EXIT_PARITY, {"hazir": False, "kod": EXIT_PARITY, "adimlar": steps}

    steps.append({"adim": "esitlik", "basarili": ok, "mesaj": msg, "detay": info})
    if not ok:
        return EXIT_PARITY, {"hazir": False, "kod": EXIT_PARITY, "adimlar": steps}

    return EXIT_OK, {"hazir": True, "kod": EXIT_OK, "resmi_puan_degil": True, "adimlar": steps}


def format_report(report: dict) -> str:
    lines = [
        f"[{'TAMAM' if s['basarili'] else 'HATA '}] {s['adim']}: {s['mesaj']}"
        for s in report["adimlar"]
    ]
    if report["hazir"]:
        lines.append("TIDL HAZIR — Tek sentetik çift geçti. Bu deneme resmî puan üretmez.")
        lines.append("Resmî ölçümü depo kökünde çalıştırın.")
        lines.append("sudo python3 olcum/calistir.py --takim yerli-yerinde")
    else:
        lines.append(f"TIDL HAZIR DEĞİL (çıkış kodu {report['kod']}).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _safe_streams()
    parser = argparse.ArgumentParser(description="O1 üzerinde TIDL hazırlığını tek komutla sınar.")
    parser.add_argument(
        "--senaryo",
        choices=("ok", "missing", "extra", "swap", "wrong", "mixed"),
        default="mixed",
        help="Sentetik deneme senaryosu (varsayılan: mixed)",
    )
    args = parser.parse_args(argv)

    code, report = run_checks(scenario=args.senaryo)
    print(format_report(report))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Yerli Yerinde ONNX modelini TI Edge AI SDK 11.0 (AM67A / J722S) için x86 Linux'ta TIDL'e derler.

Kalibrasyon verisi yalnızca training/shapes.py içindeki prosedürel specimen(seed)
üreticisinden oluşturulur; test-seti klasörüne asla dokunulmaz.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np

TRAINING_DIR = Path(__file__).resolve().parent
ROOT = TRAINING_DIR.parent
DEFAULT_MODEL = ROOT / "model" / "yerli-yerinde.onnx"
DEFAULT_ARTIFACTS = ROOT / "model" / "artifacts"
INPUT_NAME = "rgb"
INPUT_SHAPE = (1, 3, 192, 256)
OUTPUT_NAME = "slots"
OUTPUT_SHAPE = (1, 32, 3, 4)
COMPILATION_PROVIDER = "TIDLCompilationProvider"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from shapes import specimen  # noqa: E402


def make_calibration_boards(
    count: int,
    seed: int = 2026,
    max_part_seed: int = 6000,
    empty_prob: float = 0.25,
) -> list[np.ndarray]:
    """3x4 (192x256) RGB NCHW float32 [0..1] kalibrasyon tahtaları üretir.

    Her göz training/shapes.py specimen(seed) (64x64 uint8 RGB) ya da saf beyaz boş gözdür.
    """
    if count < 1:
        raise ValueError("Kalibrasyon kare sayısı en az 1 olmalıdır.")
    rng = np.random.default_rng(seed)
    white_cell = np.full((64, 64, 3), 255, dtype=np.uint8)
    boards: list[np.ndarray] = []

    for idx in range(count):
        part_seeds = rng.integers(0, max_part_seed, size=12)
        if idx == 0:
            occupied = np.ones(12, dtype=bool)
        elif idx == 1:
            occupied = np.array([i % 2 == 0 for i in range(12)], dtype=bool)
        else:
            occupied = rng.random(12) >= empty_prob
            if occupied.all():
                occupied[int(rng.integers(0, 12))] = False
            elif not occupied.any():
                occupied[int(rng.integers(0, 12))] = True

        tiles = [
            specimen(int(p_seed), side=64) if occ else white_cell
            for p_seed, occ in zip(part_seeds, occupied)
        ]
        # 12 x (64, 64, 3) RGB -> 3 satır x 4 sütun -> (192, 256, 3) RGB
        grid = np.stack(tiles, axis=0).reshape(3, 4, 64, 64, 3)
        grid = grid.transpose(0, 2, 1, 3, 4).reshape(192, 256, 3)

        # Hafif aydınlatma ölçeklemesi, [0.0, 1.0] RGB NCHW float32
        gain = float(rng.uniform(0.93, 1.0))
        # Aynı dönüşüm Engine.encode içinde de uygulanır. Boş kâğıt sıfırdır.
        x = (1. - grid.astype(np.float32) / 255.) * gain
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        boards.append(x)

    return boards


def _ensure_not_test_set(path: Path) -> None:
    test_dir = (ROOT / "test-seti").resolve()
    resolved = path.resolve()
    if resolved == test_dir or test_dir in resolved.parents:
        raise ValueError("test-seti klasörüne kalibrasyon veya çıktı için dokunulamaz.")


def dry_run_check(model_path: Path, boards: list[np.ndarray]) -> None:
    """TIDL araçları olmadan kalibrasyon tensörlerini ve ONNX giriş/çıkışını doğrular."""
    for idx, board in enumerate(boards):
        if board.shape != INPUT_SHAPE or board.dtype != np.float32:
            raise RuntimeError(f"Kalibrasyon tahtası {idx} geçersiz: {board.shape} {board.dtype}")
        if not np.isfinite(board).all() or float(board.min()) < 0.0 or float(board.max()) > 1.0:
            raise RuntimeError(f"Kalibrasyon tahtası {idx} [0..1] aralığında değil.")

    # İkinci tahtada en az bir boş beyaz göz olduğunu doğrula
    if len(boards) >= 2:
        sample_cells = boards[1][0].reshape(3, 3, 64, 4, 64).transpose(1, 3, 0, 2, 4).reshape(12, -1)
        white_cells = int((sample_cells.max(axis=1) < 1e-6).sum())
        if white_cells != 6:
            raise RuntimeError("Kalibrasyon tahtasında boş beyaz göz bulunamadı.")

    net = cv2.dnn.readNetFromONNX(np.frombuffer(model_path.read_bytes(), dtype=np.uint8))
    net.setInput(boards[0])
    out = net.forward()
    if out.shape != OUTPUT_SHAPE or not np.isfinite(out).all():
        raise RuntimeError(f"ONNX ileri besleme çıktısı beklenmeyen şekil döndürdü: {out.shape}")

    print(
        f"Dry-run başarılı: {len(boards)} kalibrasyon tahtası {INPUT_SHAPE} float32 [0..1] RGB, "
        f"ONNX çıktı {out.shape} doğrulandı (test-seti kullanılmadı).",
        flush=True,
    )


def compile_model(args: argparse.Namespace) -> int:
    model_path = args.model.resolve()
    artifacts_dir = args.artifacts.resolve()
    _ensure_not_test_set(model_path)
    _ensure_not_test_set(artifacts_dir)

    if not model_path.is_file():
        raise RuntimeError(f"ONNX modeli bulunamadı: {model_path}")

    boards = make_calibration_boards(
        count=args.frames,
        seed=args.seed,
        empty_prob=args.empty_prob,
    )

    if args.dry_run:
        dry_run_check(model_path, boards)
        return 0

    tools_raw = args.tidl_tools_path or os.environ.get("TIDL_TOOLS_PATH", "")
    if not tools_raw:
        raise RuntimeError(
            "TIDL_TOOLS_PATH tanımlı değil. x86 Linux edgeai-tidl-tools 11.0 (SOC=am67a) "
            "ortamını yükleyin veya --tidl-tools-path verin."
        )
    tools_path = Path(tools_raw).resolve()
    if not tools_path.is_dir():
        raise RuntimeError(f"TIDL_TOOLS_PATH klasörü bulunamadı: {tools_path}")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime bulunamadı. x86 Linux edgeai-tidl-tools 11.0 sanal ortamını etkinleştirin."
        ) from exc

    available = list(ort.get_available_providers())
    if COMPILATION_PROVIDER not in available:
        raise RuntimeError(
            f"{COMPILATION_PROVIDER} bulunamadı (mevcut: {available}). "
            "Standart PyPI onnxruntime yerine TI edgeai-tidl-tools 11.0 içindeki "
            "onnxruntime-tidl paketini kullanın."
        )

    if artifacts_dir.exists() and any(artifacts_dir.iterdir()):
        raise ValueError("Çıktı dizini dolu. --artifacts ile yeni bir dizin seçin.")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    compile_options = {
        "tidl_tools_path": str(tools_path),
        "artifacts_folder": str(artifacts_dir),
        "platform": "J7",
        "version": "7.2",  # TI 11_00_06_00 common_utils.py içindeki sağlayıcı seçeneği
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "tensor_bits": int(args.tensor_bits),
        "accuracy_level": int(args.accuracy_level),
        "debug_level": int(args.debug_level),
        "advanced_options:calibration_frames": int(args.frames),
        "advanced_options:calibration_iterations": int(args.iterations),
    }

    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3 if int(args.debug_level) == 0 else 1

    print(
        f"TIDL 11.0 (AM67A/J722S) derlemesi başlıyor: model={model_path.name}, "
        f"tensor_bits={args.tensor_bits}, accuracy_level={args.accuracy_level}, "
        f"frames={args.frames}, artifacts={artifacts_dir}",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        compile_model_path = model_path
        try:
            import onnx
            from onnx import shape_inference

            loaded = onnx.load(str(model_path))
            if not loaded.graph.value_info:
                inferred_path = Path(tmp_dir) / model_path.name
                shape_inference.infer_shapes_path(str(model_path), str(inferred_path))
                compile_model_path = inferred_path
        except ImportError:
            pass

        session = ort.InferenceSession(
            str(compile_model_path),
            sess_options=sess_options,
            providers=[COMPILATION_PROVIDER, "CPUExecutionProvider"],
            provider_options=[compile_options, {}],
        )
        active = list(session.get_providers())
        if hasattr(session, "disable_fallback"):
            session.disable_fallback()
        # TI onnxruntime-tidl 1.15.0 derleme oturumunda get_providers() içinde TIDLExecutionProvider döndürür.
        if COMPILATION_PROVIDER not in active and "TIDLExecutionProvider" not in active:
            raise RuntimeError(
                f"{COMPILATION_PROVIDER} oturuma bağlanamadı (etkin: {active})."
            )

        for idx, board in enumerate(boards):
            out = session.run([OUTPUT_NAME], {INPUT_NAME: board})[0]
            if out.shape != OUTPUT_SHAPE or not np.isfinite(out).all():
                raise RuntimeError(
                    f"Kalibrasyon adımı {idx} beklenmeyen çıktı döndürdü: {out.shape}"
                )

    net_bins = sorted(artifacts_dir.glob("*tidl_net.bin"))
    if not net_bins:
        raise RuntimeError(
            f"Derleme tamamlandı ancak {artifacts_dir} içinde *tidl_net.bin oluşmadı. "
            "debug_level=1 ile yeniden deneyin ve derleme günlüğünü inceleyin."
        )

    sys.path.insert(0, str(ROOT / "src"))
    from tidl import artifact_checksums

    meta = {
        "artifact_sha256": artifact_checksums(artifacts_dir),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "preprocessing": "1 - normalized RGB",
        "c7x_firmware_version": "11_00_00_00",
        "target_soc": "AM67A/J722S",
        "sdk_version": "11.0",
        "model": model_path.name,
        "input": {"name": INPUT_NAME, "shape": list(INPUT_SHAPE), "dtype": "float32", "range": [0.0, 1.0], "color": "RGB"},
        "output": {"name": OUTPUT_NAME, "shape": list(OUTPUT_SHAPE), "dtype": "float32"},
        "tensor_bits": int(args.tensor_bits),
        "accuracy_level": int(args.accuracy_level),
        "calibration_frames": int(args.frames),
        "calibration_iterations": int(args.iterations),
        "calibration_seed": int(args.seed),
        "calibration_source": "training/shapes.py:specimen (test-seti kullanılmadı)",
        "subgraphs": len(net_bins),
    }
    (artifacts_dir / "compile_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temp_dir = artifacts_dir / "tempDir"
    if not getattr(args, "keep_temp", False) and temp_dir.is_dir():
        shutil.rmtree(temp_dir)

    print(
        f"TIDL derlemesi tamamlandı: {len(net_bins)} alt grafik (*tidl_net.bin), "
        f"çıktı klasörü: {artifacts_dir}",
        flush=True,
    )
    if len(net_bins) != 1:
        print(
            "UYARI: Beklenen tek alt grafik (1) yerine birden fazla alt grafik oluştu; "
            "bazı katmanlar CPU'da kalmış olabilir.",
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yerli Yerinde modelini TI SDK 11.0 (AM67A/J722S) ONNX Runtime TIDL için derler."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX model yolu")
    parser.add_argument(
        "--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="TIDL derleme çıktı klasörü"
    )
    parser.add_argument(
        "--tidl-tools-path", default=None, help="TIDL_TOOLS_PATH klasörü (boşsa ortam değişkeni)"
    )
    parser.add_argument("--frames", type=int, default=50, help="Kalibrasyon kare sayısı")
    parser.add_argument("--iterations", type=int, default=1, help="Kalibrasyon yineleme sayısı")
    parser.add_argument(
        "--tensor-bits", type=int, choices=(8, 16), default=16, help="Kuantalama bit genişliği (8 veya 16)"
    )
    parser.add_argument(
        "--accuracy-level", type=int, choices=(0, 1), default=0, help="TIDL doğruluk düzeyi (0 veya 1)"
    )
    parser.add_argument("--empty-prob", type=float, default=0.25, help="Kalibrasyonda boş beyaz göz oranı")
    parser.add_argument("--seed", type=int, default=2026, help="Kalibrasyon tohumu")
    parser.add_argument("--debug-level", type=int, default=0, help="TIDL günlük düzeyi")
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Derleme sonrası tempDir ara dosyalarını silmeden sakla",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="TIDL araçları olmadan kalibrasyon üretimini ve ONNX şekillerini doğrula",
    )
    return compile_model(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

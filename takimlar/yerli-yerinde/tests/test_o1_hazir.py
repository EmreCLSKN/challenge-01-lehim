"""Birim testleri: src/o1_hazir.py (tüm donanımlarda donanımdan bağımsız çalışır)."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import Code, Engine  # noqa: E402
import o1_hazir  # noqa: E402
from tidl import artifact_checksums  # noqa: E402


@contextmanager
def _temp_dir():
    path = Path(tempfile.gettempdir()) / f"yerli-yerinde-o1hazir-{uuid.uuid4().hex}"
    path.mkdir(parents=False, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _make_o1_env(tmp: Path, compatible: str = "t3,gem-o1\x00ti,j722s\x00", with_sdk: bool = True) -> dict:
    dt = tmp / f"compatible_{uuid.uuid4().hex[:6]}"
    dt.write_bytes(compatible.encode("utf-8"))
    env_file = tmp / f"t3-edgeai-env_{uuid.uuid4().hex[:6]}"
    if with_sdk:
        env_file.write_text("export SOC=am67a\n", encoding="utf-8")
    return {
        "system": "Linux",
        "machine": "aarch64",
        "release": "6.6.32-ti-arm64",
        "dt_paths": (dt,),
        "edgeai_env": env_file,
    }


class _StubAccel:
    def __init__(self, providers, subgraphs=1):
        self.providers = list(providers)
        self.subgraphs = subgraphs


class _FakeTidlEngine:
    def __init__(self, cpu_engine: Engine, *, name: str = "TIDL EP", providers=None, subgraphs: int = 1, corrupt: bool = False):
        self._cpu = cpu_engine
        self.name = name
        self.accelerator = _StubAccel(
            ["TIDLExecutionProvider", "CPUExecutionProvider"] if providers is None else providers,
            subgraphs=subgraphs,
        )
        self._corrupt = corrupt

    def encode(self, grid):
        code = self._cpu.encode(grid)
        if not self._corrupt:
            return code
        return Code(np.zeros_like(code.occupied), code.features.copy())


class O1HazirChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = Engine("opencv")

    def test_device_rejects_pc_wsl_plain_arm64_and_brand_only(self):
        with _temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            cases = [
                {**o1, "system": "Windows", "machine": "AMD64"},
                {**o1, "system": "Linux", "machine": "x86_64"},
                {**o1, "release": "5.15.153.1-microsoft-standard-WSL2"},
                _make_o1_env(tmp, compatible="raspberrypi,4-model-b\x00brcm,bcm2711\x00"),
                _make_o1_env(tmp, compatible="custom,gemstone\x00"),
                _make_o1_env(tmp, compatible=""),
                _make_o1_env(tmp, with_sdk=False),
            ]
            for kwargs in cases:
                with self.subTest(kwargs=kwargs):
                    code, rep = o1_hazir.run_checks(device_kwargs=kwargs, cpu_engine=self.cpu)
                    self.assertEqual(code, o1_hazir.EXIT_DEVICE_OR_SDK)
                    self.assertFalse(rep["hazir"])

    def test_device_distinguishes_generic_j722s_from_confirmed_o1(self):
        with _temp_dir() as tmp:
            generic = _make_o1_env(tmp, compatible="ti,j722s-evm\x00ti,j722s\x00")
            ok_g, info_g, msg_g = o1_hazir.check_device_evidence(**generic)
            self.assertTrue(ok_g)
            self.assertFalse(info_g["kart_teyitli"])
            self.assertIn("marka teyitsiz", msg_g)

            confirmed = _make_o1_env(tmp, compatible="t3,gem-o1\x00ti,j722s\x00")
            ok_c, info_c, msg_c = o1_hazir.check_device_evidence(**confirmed)
            self.assertTrue(ok_c)
            self.assertTrue(info_c["kart_teyitli"])
            self.assertIn("T3 Gemstone O1", msg_c)

    def test_bundle_rejects_bad_json_tensor_bits_missing_unreadable_and_partial(self):
        with _temp_dir() as tmp:
            o1 = _make_o1_env(tmp)

            # Eksik model ve eksik klasör
            code, _ = o1_hazir.run_checks(model_path=tmp / "yok.onnx", device_kwargs=o1, cpu_engine=self.cpu)
            self.assertEqual(code, o1_hazir.EXIT_BUNDLE)
            code, _ = o1_hazir.run_checks(artifacts_dir=tmp / "yok_dir", device_kwargs=o1, cpu_engine=self.cpu)
            self.assertEqual(code, o1_hazir.EXIT_BUNDLE)

            # Geçersiz JSON ve dict olmayan JSON türleri
            for bad_meta in (b"{bozuk", b"[]", b"123", b"null", b"\xff"):
                art = tmp / f"bad_json_{uuid.uuid4().hex[:6]}"
                shutil.copytree(ROOT / "model" / "artifacts", art)
                (art / "compile_meta.json").write_bytes(bad_meta)
                code, _ = o1_hazir.run_checks(artifacts_dir=art, device_kwargs=o1, cpu_engine=self.cpu)
                self.assertEqual(code, o1_hazir.EXIT_BUNDLE)

            # tensor_bits != 16 (8 ve True)
            for bad_bits in (8, True, None):
                art = tmp / f"bad_bits_{uuid.uuid4().hex[:6]}"
                shutil.copytree(ROOT / "model" / "artifacts", art)
                mp = art / "compile_meta.json"
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta["tensor_bits"] = bad_bits
                mp.write_text(json.dumps(meta), encoding="utf-8")
                code, _ = o1_hazir.run_checks(artifacts_dir=art, device_kwargs=o1, cpu_engine=self.cpu)
                self.assertEqual(code, o1_hazir.EXIT_BUNDLE)

            # Eksik compile_meta.json, eksik io dosyası, bozuk .bin
            art = tmp / "missing_files"
            shutil.copytree(ROOT / "model" / "artifacts", art)
            (art / "compile_meta.json").unlink()
            self.assertEqual(o1_hazir.run_checks(artifacts_dir=art, device_kwargs=o1, cpu_engine=self.cpu)[0], o1_hazir.EXIT_BUNDLE)

            art_io = tmp / "missing_io"
            shutil.copytree(ROOT / "model" / "artifacts", art_io)
            (art_io / "subgraph_0_tidl_io_1.bin").unlink()
            self.assertEqual(o1_hazir.run_checks(artifacts_dir=art_io, device_kwargs=o1, cpu_engine=self.cpu)[0], o1_hazir.EXIT_BUNDLE)

            art_corrupt = tmp / "corrupt_bin"
            shutil.copytree(ROOT / "model" / "artifacts", art_corrupt)
            (art_corrupt / "subgraph_0_tidl_net.bin").write_bytes(b"bozuk")
            self.assertEqual(o1_hazir.run_checks(artifacts_dir=art_corrupt, device_kwargs=o1, cpu_engine=self.cpu)[0], o1_hazir.EXIT_BUNDLE)

            # Okunamayan dosya (OSError) -> kod 3
            with patch.object(Path, "read_text", side_effect=OSError("izin yok")):
                ok, _, _ = o1_hazir.check_bundle()
                self.assertFalse(ok)
                code, _ = o1_hazir.run_checks(device_kwargs=o1, cpu_engine=self.cpu)
                self.assertEqual(code, o1_hazir.EXIT_BUNDLE)

            # Eksik düğüm delegasyonu (14/16, SHA256 güncellense bile) -> kod 3
            art_p = tmp / "partial"
            shutil.copytree(ROOT / "model" / "artifacts", art_p)
            (art_p / "allowedNode.txt").write_text("1\n14\n" + "\n".join(str(i) for i in range(14)) + "\n", encoding="utf-8")
            mp = art_p / "compile_meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["artifact_sha256"] = artifact_checksums(art_p)
            mp.write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(o1_hazir.run_checks(artifacts_dir=art_p, device_kwargs=o1, cpu_engine=self.cpu)[0], o1_hazir.EXIT_BUNDLE)

    def test_tidl_rejects_missing_provider_and_cpu_fallback(self):
        with _temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
            prev = sys.modules.get("onnxruntime")
            sys.modules["onnxruntime"] = fake_ort
            try:
                self.assertEqual(o1_hazir.run_checks(device_kwargs=o1, cpu_engine=self.cpu)[0], o1_hazir.EXIT_TIDL)
            finally:
                if prev is None:
                    sys.modules.pop("onnxruntime", None)
                else:
                    sys.modules["onnxruntime"] = prev

            bad_factory = lambda _b: _FakeTidlEngine(self.cpu, name="OpenCV CPU", providers=["CPUExecutionProvider"])
            self.assertEqual(
                o1_hazir.run_checks(device_kwargs=o1, tidl_factory=bad_factory, cpu_engine=self.cpu)[0],
                o1_hazir.EXIT_TIDL,
            )

    def test_parity_rejects_mismatch_and_passes_on_simulated_o1(self):
        with _temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            self.assertEqual(
                o1_hazir.run_checks(device_kwargs=o1, tidl_factory=lambda _b: _FakeTidlEngine(self.cpu, corrupt=True), cpu_engine=self.cpu)[0],
                o1_hazir.EXIT_PARITY,
            )

            code, rep = o1_hazir.run_checks(device_kwargs=o1, tidl_factory=lambda _b: _FakeTidlEngine(self.cpu), cpu_engine=self.cpu)
            self.assertEqual(code, o1_hazir.EXIT_OK)
            self.assertTrue(rep["hazir"])
            text = o1_hazir.format_report(rep)
            self.assertIn("TIDL HAZIR", text)
            self.assertIn("resmî puan üretmez", text)
            self.assertEqual(rep["adimlar"][-1]["detay"]["degisen_goz_sayisi"], 0)

    def test_cli_rejects_mocked_pc_host_on_any_machine(self):
        buf = io.StringIO()
        with patch("o1_hazir.platform.system", return_value="Windows"), \
             patch("o1_hazir.platform.machine", return_value="AMD64"), \
             patch("o1_hazir.platform.release", return_value="11"), \
             redirect_stdout(buf):
            code = o1_hazir.main(["--senaryo", "mixed"])
        self.assertEqual(code, o1_hazir.EXIT_DEVICE_OR_SDK)
        self.assertIn("HAZIR DEĞİL", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

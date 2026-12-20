"""Birim testleri: src/kart_olc.py (donanımdan bağımsız güvenlik ve kanıt toplama testleri)."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate  # noqa: E402
import kart_olc  # noqa: E402


@contextmanager
def _external_temp_dir():
    path = Path(tempfile.gettempdir()) / f"yerli-yerinde-kartolc-{uuid.uuid4().hex}"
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


def _write_valid_eval_outputs(target_sonuc: Path, motor: str, *, flip_one_slot: bool = False) -> None:
    """docs/olcum-pc referansından geçerli sonuc.json ve ayrinti.json kopyalar."""
    ref_dir = ROOT / "docs" / "olcum-pc"
    summary = json.loads((ref_dir / "sonuc.json").read_text(encoding="utf-8"))
    details = json.loads((ref_dir / "ayrinti.json").read_text(encoding="utf-8"))
    details["motor"] = motor
    details["sistem"] = "Linux"
    details["mimari"] = "aarch64"

    if flip_one_slot:
        first_key = sorted(details["tahminler"])[0]
        row = list(details["tahminler"][first_key])
        row[0] = (row[0] + 1) % 4
        details["tahminler"][first_key] = row
        truth = {
            p.stem: list(map(int, p.read_text(encoding="utf-8").split()))
            for p in sorted((ROOT / "test-seti" / "etiketler").glob("*.txt"))
        }
        vals, cm = evaluate.stats([truth[k] for k in truth], [details["tahminler"][k] for k in truth])
        details["matris"] = cm
        summary["metrik_degeri"] = vals["hata_makro_f1"]
        for k, v in vals.items():
            if k != "hata_makro_f1":
                summary["ek_metrikler"][k] = v

    target_sonuc.parent.mkdir(parents=True, exist_ok=True)
    target_sonuc.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    target_sonuc.with_name("ayrinti.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


class KartOlcChecks(unittest.TestCase):
    def test_rejects_pc_wsl_emulator_and_unconfirmed_board_without_writing(self):
        with _external_temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            cases = [
                {**o1, "system": "Windows", "machine": "AMD64"},
                {**o1, "system": "Linux", "machine": "x86_64"},
                {**o1, "release": "5.15.153.1-microsoft-standard-WSL2"},
                _make_o1_env(tmp, compatible="raspberrypi,4-model-b\x00"),
                _make_o1_env(tmp, compatible="ti,j722s-evm\x00ti,j722s\x00"),  # belirsiz kart modeli!
                _make_o1_env(tmp, with_sdk=False),
            ]
            for idx, kwargs in enumerate(cases):
                out_dir = tmp / f"out_rej_{idx}"
                with self.subTest(idx=idx):
                    code, rep, text = kart_olc.collect_o1_evidence(out_dir, device_kwargs=kwargs)
                    self.assertEqual(code, kart_olc.EXIT_DEVICE_OR_SDK)
                    self.assertFalse(rep["basarili"])
                    self.assertFalse(out_dir.exists())
                    self.assertNotIn("T3 Gemstone O1 Ölçüm Özeti", text)

    def test_rejects_bad_output_paths_and_non_empty_dir(self):
        with _external_temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            non_empty = tmp / "dolu"
            non_empty.mkdir()
            sentinel = non_empty / "eski.txt"
            sentinel.write_text("koru", encoding="utf-8")
            file_path = tmp / "dosya.txt"
            file_path.write_text("dosya", encoding="utf-8")

            bad_paths = [
                ROOT / "cikti-ici",
                ROOT,
                ROOT.parents[1],
                non_empty,
                file_path,
            ]
            for bad in bad_paths:
                with self.subTest(path=str(bad)):
                    code, rep, _ = kart_olc.collect_o1_evidence(bad, device_kwargs=o1)
                    self.assertEqual(code, kart_olc.EXIT_OUTPUT)
                    self.assertFalse(rep["basarili"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "koru")

    def test_rejects_missing_tidl_provider_and_failed_tidl_run(self):
        with _external_temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            out1 = tmp / "no_prov"
            code, rep, _ = kart_olc.collect_o1_evidence(
                out1,
                device_kwargs=o1,
                provider_checker=lambda: (False, ["CPUExecutionProvider"], "TIDLExecutionProvider yok"),
            )
            self.assertEqual(code, kart_olc.EXIT_TIDL)
            self.assertFalse(rep["basarili"])
            self.assertFalse(out1.exists())

            out2 = tmp / "tidl_fail"

            def fail_tidl(_root, backend, target):
                if backend == "opencv":
                    _write_valid_eval_outputs(target, "OpenCV CPU")
                    return True, "ok"
                return False, "RuntimeError: TIDL oturumu açılamadı"

            code2, rep2, text2 = kart_olc.collect_o1_evidence(
                out2,
                device_kwargs=o1,
                provider_checker=lambda: (True, ["TIDLExecutionProvider", "CPUExecutionProvider"], "ok"),
                eval_runner=fail_tidl,
            )
            self.assertEqual(code2, kart_olc.EXIT_TIDL)
            self.assertFalse(rep2["basarili"])
            self.assertNotIn("T3 Gemstone O1 Ölçüm Özeti", text2)
            self.assertFalse((out2 / "ozet.json").exists())

    def test_confirmed_o1_success_and_transparent_diff_reporting(self):
        with _external_temp_dir() as tmp:
            o1 = _make_o1_env(tmp)
            calls = []

            def stub_runner(_root, backend, target):
                calls.append(backend)
                motor = "OpenCV CPU" if backend == "opencv" else "TIDL EP"
                _write_valid_eval_outputs(target, motor, flip_one_slot=False)
                return True, "ok"

            out_ok = tmp / "o1_ok"
            code, payload, md = kart_olc.collect_o1_evidence(
                out_ok,
                device_kwargs=o1,
                provider_checker=lambda: (True, ["TIDLExecutionProvider", "CPUExecutionProvider"], "ok"),
                eval_runner=stub_runner,
            )
            self.assertEqual(code, kart_olc.EXIT_OK)
            self.assertEqual(calls, ["opencv", "tidl"])
            self.assertTrue((out_ok / "ozet.json").is_file())
            self.assertTrue((out_ok / "ozet.md").is_file())
            self.assertEqual(payload["karsilastirma"]["tidl_vs_cpu"]["degisen_goz"], 0)
            self.assertIn("T3 Gemstone O1 Ölçüm Özeti", md)
            self.assertIn("olcum/calistir.py", md)
            self.assertNotIn(socket.gethostname(), md)

            # Karar farkı olduğunda asla gizlenmez; --birebir ise çıkış kodu 5 döner.
            out_diff = tmp / "o1_diff"

            def diff_runner(_root, backend, target):
                motor = "OpenCV CPU" if backend == "opencv" else "TIDL EP"
                _write_valid_eval_outputs(target, motor, flip_one_slot=(backend == "tidl"))
                return True, "ok"

            code_d, pay_d, md_d = kart_olc.collect_o1_evidence(
                out_diff,
                device_kwargs=o1,
                strict_parity=True,
                provider_checker=lambda: (True, ["TIDLExecutionProvider", "CPUExecutionProvider"], "ok"),
                eval_runner=diff_runner,
            )
            self.assertEqual(code_d, kart_olc.EXIT_VERIFY)
            self.assertEqual(pay_d["karsilastirma"]["tidl_vs_cpu"]["degisen_goz"], 1)
            self.assertIn("`1 / 3456` göz", md_d)
            self.assertTrue((out_diff / "ozet.json").is_file())

    def test_cli_rejects_pc_host_cleanly(self):
        with _external_temp_dir() as tmp:
            out_dir = tmp / "cli_pc"
            buf = io.StringIO()
            with patch("o1_hazir.platform.system", return_value="Windows"), \
                 patch("o1_hazir.platform.machine", return_value="AMD64"), \
                 patch("o1_hazir.platform.release", return_value="11"), \
                 redirect_stdout(buf):
                code = kart_olc.main(["--cikti", str(out_dir)])
            self.assertEqual(code, kart_olc.EXIT_DEVICE_OR_SDK)
            self.assertFalse(out_dir.exists())
            self.assertIn("[HATA] cihaz", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

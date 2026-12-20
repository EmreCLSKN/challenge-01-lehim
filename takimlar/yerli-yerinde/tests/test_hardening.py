"""Regression tests for TIDL fail-fast, compile_tidl, saha CLI, HTTP hardening, and splits."""
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

import app as yerli_yerinde_app  # noqa: E402
import bench  # noqa: E402
import compile_tidl  # noqa: E402
import core  # noqa: E402
from core import Engine, MARKERS, demo, read_bgr  # noqa: E402
import evaluate  # noqa: E402
import o1_hazir  # noqa: E402
from tidl import Tidl, artifact_checksums, runtime_access_check  # noqa: E402


def make_photo(grid, skew=True):
    page = np.full((840, 1188, 3), 249, np.uint8)
    marker_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for idx, (x, y) in MARKERS.items():
        tag = draw(marker_dict, idx, 80)
        page[y * 4 : y * 4 + 80, x * 4 : x * 4 + 80] = tag[:, :, None]
    page[90:750, 154:1034] = cv2.resize(grid, (880, 660))
    if not skew:
        return page
    h = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1187, 0], [1187, 839], [0, 839]]),
        np.float32([[65, 45], [1110, 86], [1150, 785], [22, 822]]),
    )
    return cv2.warpPerspective(page, h, (1188, 840), borderValue=(57, 58, 61))


@contextmanager
def _temp_dir():
    """Windows Python 3.13 mode 0700 sorununu aşan, varsayılan izinli UUID geçici dizini."""
    path = Path(tempfile.gettempdir()) / f"yerli-yerinde-test-{uuid.uuid4().hex}"
    path.mkdir(parents=False, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class TidlChecks(unittest.TestCase):
    def test_missing_artifacts_never_fall_back_to_cpu(self):
        with _temp_dir() as tmp:
            with self.assertRaises(RuntimeError):
                Tidl(artifacts_dir=tmp / "yok")
            empty_dir = tmp / "bos"
            empty_dir.mkdir(parents=False, exist_ok=False)
            with self.assertRaises(RuntimeError):
                Tidl(artifacts_dir=empty_dir)

        has_real_artifacts = any((ROOT / "model" / "artifacts").glob("*tidl_net.bin"))
        if not has_real_artifacts:
            with self.assertRaises(RuntimeError):
                Tidl()
            with self.assertRaises(RuntimeError):
                Engine("tidl")
            self.assertEqual(Engine("auto").name, "OpenCV CPU")
        else:
            meta_path = ROOT / "model" / "artifacts" / "compile_meta.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model_sha = hashlib.sha256((ROOT / "model" / "yerli-yerinde.onnx").read_bytes()).hexdigest()
            self.assertEqual(meta.get("model_sha256"), model_sha)
            self.assertEqual(meta.get("preprocessing"), "1 - normalized RGB")

            # Without TIDLExecutionProvider, auto must fall back to OpenCV CPU while explicit tidl fails closed.
            fake_cpu_ort = types.ModuleType("onnxruntime")
            fake_cpu_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
            prev_ort = sys.modules.get("onnxruntime")
            sys.modules["onnxruntime"] = fake_cpu_ort
            try:
                self.assertEqual(Engine("auto").name, "OpenCV CPU")
                with self.assertRaises(RuntimeError):
                    Engine("tidl")
            finally:
                if prev_ort is None:
                    sys.modules.pop("onnxruntime", None)
                else:
                    sys.modules["onnxruntime"] = prev_ort

    def test_meta_and_provider_enforcement(self):
        model_path = ROOT / "model" / "yerli-yerinde.onnx"
        model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

        with _temp_dir() as tmp:
            art = Path(tmp) / "artifacts"
            art.mkdir()
            (art / "1_tidl_net.bin").write_bytes(b"stub")

            # Missing compile_meta.json
            with self.assertRaises(RuntimeError):
                Tidl(artifacts_dir=art)

            # Wrong SHA256
            (art / "compile_meta.json").write_text(
                json.dumps({"model_sha256": "0" * 64, "preprocessing": "1 - normalized RGB"}),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                Tidl(artifacts_dir=art)

            # Wrong preprocessing
            (art / "compile_meta.json").write_text(
                json.dumps({"model_sha256": model_sha, "preprocessing": "raw RGB"}),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                Tidl(artifacts_dir=art)

            for name in ("1_tidl_io_1.bin", "allowedNode.txt", "onnxrtMetaData.txt"):
                (art / name).write_bytes(b"stub")
            # Valid metadata, test onnxruntime variants
            (art / "compile_meta.json").write_text(
                json.dumps({"model_sha256": model_sha, "preprocessing": "1 - normalized RGB",
                            "subgraphs": 1, "artifact_sha256": artifact_checksums(art)}),
                encoding="utf-8",
            )
            fake_ort = types.ModuleType("onnxruntime")
            prev_ort = sys.modules.get("onnxruntime")
            sys.modules["onnxruntime"] = fake_ort
            try:
                fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
                with self.assertRaises(RuntimeError):
                    Tidl(artifacts_dir=art)

                class _SO:
                    log_severity_level = 3

                class _DropSession:
                    def __init__(self, *a, **kw):
                        pass

                    def get_providers(self):
                        return ["CPUExecutionProvider"]

                fake_ort.SessionOptions = _SO
                fake_ort.get_available_providers = lambda: [
                    "TIDLExecutionProvider",
                    "CPUExecutionProvider",
                ]
                with patch("tidl.runtime_access_check", return_value=(True, None)):
                    fake_ort.InferenceSession = _DropSession
                    with self.assertRaises(RuntimeError):
                        Tidl(artifacts_dir=art)

                    fallback_disabled = []

                    class _IO:
                        def __init__(self, name):
                            self.name = name

                    class _GoodSession:
                        def __init__(self, model, sess_options=None, providers=None, provider_options=None):
                            assert providers[0] == "TIDLExecutionProvider"
                            assert provider_options[0]["platform"] == "J7"
                            assert provider_options[0]["version"] == "7.2"
                            assert provider_options[0]["artifacts_folder"] == str(art)

                        def get_providers(self):
                            return ["TIDLExecutionProvider", "CPUExecutionProvider"]

                        def get_inputs(self):
                            return [_IO("rgb")]

                        def get_outputs(self):
                            return [_IO("slots")]

                        def disable_fallback(self):
                            fallback_disabled.append(True)

                        def run(self, out_names, feed):
                            assert out_names == ["slots"]
                            assert feed["rgb"].shape == (1, 3, 192, 256)
                            return [np.ones((1, 32, 3, 4), dtype=np.float32)]

                    fake_ort.InferenceSession = _GoodSession
                    runner = Tidl(artifacts_dir=art)
                    self.assertTrue(fallback_disabled)
                    out = runner.run(np.zeros((1, 3, 192, 256), dtype=np.float32))
                    self.assertIsInstance(out, np.ndarray)
                    self.assertEqual(out.dtype, np.float32)
                    self.assertEqual(out.shape, (1, 32, 3, 4))

                    with self.assertRaises(ValueError):
                        runner.run(np.zeros((1, 3, 64, 64), dtype=np.float32))
                    with self.assertRaises(ValueError):
                        runner.run(np.full((1, 3, 192, 256), np.nan, dtype=np.float32))

                    if any((ROOT / "model" / "artifacts").glob("*tidl_net.bin")):
                        class _DefaultArtSession(_GoodSession):
                            def __init__(self, model, sess_options=None, providers=None, provider_options=None):
                                assert providers[0] == "TIDLExecutionProvider"
                                assert provider_options[0]["artifacts_folder"] == str(ROOT / "model" / "artifacts")

                        fake_ort.InferenceSession = _DefaultArtSession
                        self.assertEqual(Engine("auto").name, "TIDL EP")
            finally:
                if prev_ort is None:
                    sys.modules.pop("onnxruntime", None)
                else:
                    sys.modules["onnxruntime"] = prev_ort


    def test_compiled_bundle_has_matching_files(self):
        bundle = ROOT / "model" / "artifacts"
        meta = json.loads((bundle / "compile_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["artifact_sha256"], artifact_checksums(bundle))
        self.assertEqual(meta["subgraphs"], 1)
        self.assertEqual(meta["tensor_bits"], 16)
        self.assertEqual((bundle / "allowedNode.txt").read_text().split(),
                         ["1", "16"] + [str(i) for i in range(16)])

    def test_mixed_or_incomplete_bundle_fails_before_provider_load(self):
        with _temp_dir() as tmp:
            art = Path(tmp) / "mixed"
            shutil.copytree(ROOT / "model" / "artifacts", art)
            net = next(art.glob("*tidl_net.bin"))
            net.write_bytes(b"invalid")
            with self.assertRaisesRegex(RuntimeError, "özeti"):
                Tidl(artifacts_dir=art)
            next(art.glob("*tidl_io_1.bin")).unlink()
            with self.assertRaisesRegex(RuntimeError, "eksik"):
                Tidl(artifacts_dir=art)

    def test_aarch64_unprivileged_tidl_prereq_guards(self):
        with _temp_dir() as tmp:
            missing_dev = tmp / "no_dev_mem"
            ok, msg = runtime_access_check(system="Linux", machine="aarch64", mem_device=missing_dev)
            self.assertFalse(ok)
            self.assertIn("no_dev_mem", msg or "")

            fake_dev = tmp / "dev_mem"
            fake_dev.write_bytes(b"")
            with patch("tidl._can_rw_device", return_value=False):
                ok, msg = runtime_access_check(system="Linux", machine="aarch64", mem_device=fake_dev, euid=1000)
                self.assertFalse(ok)
                self.assertIn("yetki", (msg or "").lower())
                self.assertIn("euid=1000", msg or "")
            with patch("tidl._can_rw_device", return_value=True):
                ok, msg = runtime_access_check(system="Linux", machine="aarch64", mem_device=fake_dev, euid=0)
                self.assertTrue(ok)
                self.assertIsNone(msg)

            # x86_64 host emulation and Windows must not be blocked by Linux aarch64 /dev/mem check.
            self.assertEqual(runtime_access_check(system="Linux", machine="x86_64", mem_device=missing_dev), (True, None))
            self.assertEqual(runtime_access_check(system="Windows", machine="AMD64", mem_device=missing_dev), (True, None))

        # When Linux aarch64 prerequisite fails, native InferenceSession must never be invoked.
        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: ["TIDLExecutionProvider", "CPUExecutionProvider"]
        fake_ort.SessionOptions = lambda: types.SimpleNamespace(log_severity_level=3)
        fake_ort.InferenceSession = Mock(side_effect=AssertionError("Yerel TIDL kütüphanesi çağrılmamalıydı"))
        prev_ort = sys.modules.get("onnxruntime")
        sys.modules["onnxruntime"] = fake_ort
        try:
            err_msg = (
                "TIDL hızlandırıcısı için /dev/mem okuma/yazma yetkisi gerekli (euid=1000); "
                "yetkisiz kullanıcıda yerel TIDL kütüphanesi çağrılmadı (sessiz CPU geri dönüşü kapalıdır)."
            )
            with patch("tidl.runtime_access_check", return_value=(False, err_msg)):
                self.assertFalse(core._tidl_ready())
                self.assertEqual(Engine("auto").name, "OpenCV CPU")
                st = yerli_yerinde_app.StationState(backend="auto")
                try:
                    self.assertEqual(st.engine.name, "OpenCV CPU")
                finally:
                    st.shutdown()
                with self.assertRaisesRegex(RuntimeError, r"/dev/mem|yetki"):
                    Engine("tidl")
                with self.assertRaisesRegex(RuntimeError, r"/dev/mem|yetki"):
                    Tidl()
                tidl_ok, tidl_eng, _det, tidl_msg = o1_hazir.check_tidl_engine()
                self.assertFalse(tidl_ok)
                self.assertIsNone(tidl_eng)
                self.assertIn("/dev/mem", tidl_msg)
                self.assertEqual(fake_ort.InferenceSession.call_count, 0)
        finally:
            if prev_ort is None:
                sys.modules.pop("onnxruntime", None)
            else:
                sys.modules["onnxruntime"] = prev_ort


class CompileTidlChecks(unittest.TestCase):
    def test_calibration_and_dry_run(self):
        boards = compile_tidl.make_calibration_boards(4, seed=2026)
        self.assertEqual(len(boards), 4)
        self.assertEqual(boards[0].shape, (1, 3, 192, 256))
        self.assertEqual(boards[0].dtype, np.float32)
        self.assertGreaterEqual(float(boards[0].min()), 0.0)
        self.assertLessEqual(float(boards[0].max()), 1.0)
        compile_tidl.dry_run_check(ROOT / "model" / "yerli-yerinde.onnx", boards)

    def test_blocks_test_set_path(self):
        with self.assertRaises(ValueError):
            compile_tidl._ensure_not_test_set(ROOT / "test-seti")
        with self.assertRaises(ValueError):
            compile_tidl._ensure_not_test_set(ROOT / "test-seti" / "alt")


class SahaCliChecks(unittest.TestCase):
    def _run_saha(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "training" / "saha.py"), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def test_end_to_end_and_guards(self):
        with _temp_dir() as tmp:
            tdir = Path(tmp)
            ref_grid, now_grid = demo("mixed")
            ref_jpg = tdir / "dogru.jpg"
            now_jpg = tdir / "deneme.jpg"
            bad_jpg = tdir / "isaretsiz.jpg"
            bench.write_image(ref_jpg, make_photo(ref_grid))
            bench.write_image(now_jpg, make_photo(now_grid))
            bench.write_image(bad_jpg, np.full((480, 640, 3), 200, np.uint8))
            out_dir = tdir / "saha-ozel"

            ok = self._run_saha(
                "--ref", str(ref_jpg), "--now", str(now_jpg),
                "--labels", "A2=missing", "B3=wrong", "C2=extra",
                "--id", "ilk01", "--out", str(out_dir),
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            pair = read_bgr(out_dir / "goruntuler" / "ilk01.jpg")
            self.assertEqual(pair.shape, (576, 1536, 3))
            self.assertEqual(
                (out_dir / "etiketler" / "ilk01.txt").read_text(encoding="utf-8").strip(),
                "0 1 0 0 0 0 3 0 0 2 0 0",
            )
            res = evaluate.evaluate(out_dir, tdir / "sonuc.json", backend="opencv")
            self.assertEqual(res["ornek_sayisi"], 1)
            self.assertEqual(res["metrik_degeri"], 1.0)

            bad_invocations = [
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--id", "ilk01", "--out", str(out_dir)],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--labels", "Z9=missing", "--id", "ilk02", "--out", str(out_dir)],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--labels", "A1=bad", "--id", "ilk02", "--out", str(out_dir)],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--labels", "A2=missing", "A2=wrong", "--id", "ilk02", "--out", str(out_dir)],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--id", "../bad", "--out", str(out_dir)],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--id", "ilk02", "--out", "test-seti"],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--id", "ilk02", "--out", "src"],
                ["--ref", str(ref_jpg), "--now", str(now_jpg), "--id", "ilk02", "--out", "."],
                ["--ref", str(bad_jpg), "--now", str(now_jpg), "--id", "ilk02", "--out", str(out_dir)],
            ]
            for args in bad_invocations:
                with self.subTest(args=args):
                    self.assertNotEqual(self._run_saha(*args).returncode, 0)


class AppSecurityChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = yerli_yerinde_app.create_server(host="127.0.0.1", port=0, backend="opencv")
        cls.port = cls.server.server_port
        cls.base = f"http://127.0.0.1:{cls.port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.state.shutdown()
        cls.server.shutdown()
        cls.server.server_close()

    def _req(self, path, method="POST", body=None, headers=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        hdrs = {"Content-Type": "application/json"} if body is not None else {}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_loopback_only_bind(self):
        with self.assertRaises(ValueError):
            yerli_yerinde_app.create_server(host="0.0.0.0", port=0)

    def test_rejected_post_finishes_with_bounded_reads(self):
        discard = yerli_yerinde_app.YerliYerindeHandler._discard_rejected_post
        handler = Mock()
        for size in ("-1", "0", "65537", "invalid"):
            handler.headers = {"Content-Length": size}
            discard(handler)
        handler.rfile.read1.assert_not_called()

        handler.headers = {"Content-Length": "10"}
        handler.rfile.read1.side_effect = [b"ab", b"cd"]
        with patch.object(yerli_yerinde_app.time, "monotonic", side_effect=[0, 0, .04, .11]):
            discard(handler)
        self.assertEqual([c.args[0] for c in handler.rfile.read1.call_args_list], [10, 8])
        self.assertAlmostEqual(handler.connection.settimeout.call_args.args[0], .06)
        handler.rfile.read1.side_effect = TimeoutError
        discard(handler)

    def test_origin_ssh_tunnel_dns_rebinding_and_options(self):
        for bad in [
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Referer": "https://evil.example/x"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": f"http://127.0.0.1:{self.port + 1}"},
            {"Host": f"evil.example:{self.port}"},
        ]:
            code, _ = self._req("/api/mode", "POST", {"mode": "browser"}, bad)
            self.assertEqual(code, 403, f"expected 403 for {bad}")

        # DNS rebinding rejected on GET as well
        code, _ = self._req("/api/state", "GET", None, {"Host": f"evil.example:{self.port}"})
        self.assertEqual(code, 403)

        # OPTIONS preflight rejected
        code, _ = self._req("/api/mode", "OPTIONS", None, {"Origin": "https://evil.example"})
        self.assertEqual(code, 403)

        # Same-origin over different-port SSH tunnel (ssh -L 8081:127.0.0.1:<port>) accepted
        code, _ = self._req(
            "/api/mode",
            "POST",
            {"mode": "browser"},
            {
                "Host": "127.0.0.1:8081",
                "Origin": "http://127.0.0.1:8081",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        self.assertEqual(code, 200)

    def test_motion_blocks_capture_ref_and_stop_clears(self):
        ref_g, miss_g = demo("missing")
        blank = np.full((480, 640, 3), 240, dtype=np.uint8)
        orig_align = yerli_yerinde_app.align
        try:
            self._req("/api/mode", "POST", {"mode": "browser"})
            yerli_yerinde_app.align = lambda _f: ref_g.copy()
            s0 = self.server.state.process_camera_frame(blank, capture_ref=True)
            self.assertFalse(s0["reference_captured"])
            self.assertEqual(s0["status"], "stabilizing")
            self.assertIsNone(s0["decision"])
            s1 = self.server.state.process_camera_frame(blank, capture_ref=True)
            self.assertTrue(s1["reference_captured"])
            self.assertEqual(s1["status"], "reference_saved")
            self.assertIsNone(s1["decision"])

            moving_g = np.clip(ref_g.astype(np.int16) - 80, 0, 255).astype(np.uint8)
            yerli_yerinde_app.align = lambda _f: moving_g
            s2 = self.server.state.process_camera_frame(blank, capture_ref=True)
            self.assertEqual(s2["status"], "moving")
            self.assertFalse(s2["reference_captured"])
            self.assertIsNone(s2["decision"])

            yerli_yerinde_app.align = lambda _f: miss_g.copy()
            self.assertFalse(self.server.state.process_camera_frame(blank, capture_ref=True)["reference_captured"])
            self.assertFalse(self.server.state.process_camera_frame(blank, capture_ref=True)["reference_captured"])
            s5 = self.server.state.process_camera_frame(blank, capture_ref=True)
            self.assertTrue(s5["reference_captured"])
            self.assertEqual(s5["status"], "reference_saved")
            self.assertIsNone(s5["decision"])
            s6 = self.server.state.process_camera_frame(blank, capture_ref=False)
            self.assertIsNone(s6["decision"])
            s7 = self.server.state.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(s7["decision"]["ok"])

            code, stopped = self._req("/api/browser/stop", "POST", {})
            self.assertEqual(code, 200)
            self.assertEqual(stopped["status"], "camera_idle")
            self.assertIsNone(stopped["decision"])

            code, usb_mode = self._req("/api/mode", "POST", {"mode": "usb"})
            self.assertEqual(code, 200)
            self.assertFalse(usb_mode["has_reference"])
            self.assertIsNone(usb_mode["decision"])

            # USB read error must not reuse stale frame
            with self.server.state._usb_lock:
                self.server.state._usb_running = True
                self.server.state._usb_latest_frame = None
                self.server.state._usb_error = "USB kameradan kare okunamadı."
            res_err = self.server.state.step_usb()
            self.assertEqual(res_err["status"], "no_markers")
            self.assertIsNone(res_err["decision"])
            with self.server.state._usb_lock:
                self.server.state._usb_running = False
        finally:
            yerli_yerinde_app.align = orig_align
            self._req("/api/mode", "POST", {"mode": "demo"})

    def test_live_false_ok_guards(self):
        ref_ok, now_ok = demo("ok")
        ref_w, now_w = demo("wrong")
        blank = np.full((240, 320, 3), 240, dtype=np.uint8)
        st = self.server.state
        orig_align = yerli_yerinde_app.align
        orig_compare = yerli_yerinde_app.compare
        try:
            # 1) Single-cell local motion clears decision
            self._req("/api/mode", "POST", {"mode": "browser"})
            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            st.process_camera_frame(blank, capture_ref=False)
            st.process_camera_frame(blank, capture_ref=False)
            cap = st.process_camera_frame(blank, capture_ref=True)
            self.assertEqual(cap["status"], "reference_saved")
            self.assertIsNone(cap["decision"])

            yerli_yerinde_app.align = lambda _f: now_ok.copy()
            st.process_camera_frame(blank, capture_ref=False)
            steady = st.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(steady["decision"]["ok"])

            local_moved = now_ok.copy()
            local_moved[36:156, 228:348] = np.clip(
                local_moved[36:156, 228:348].astype(np.int16) - 65, 0, 255
            ).astype(np.uint8)
            yerli_yerinde_app.align = lambda _f: local_moved
            s_local = st.process_camera_frame(blank, capture_ref=False)
            self.assertEqual(s_local["status"], "moving")
            self.assertIsNone(s_local["decision"])

            # 2) Low-FPS settle cannot be bypassed after lighting/motion shift
            with st.lock:
                st.last_frame_ts -= 0.55
            s_settle1 = st.process_camera_frame(blank, capture_ref=False)
            self.assertEqual(s_settle1["status"], "moving")
            self.assertIsNone(s_settle1["decision"])

            # 3) Stale live decision expires on GET /api/state
            yerli_yerinde_app.align = lambda _f: now_ok.copy()
            for _ in range(4):
                ok_s = st.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(ok_s["decision"]["ok"])
            with st.lock:
                st.decision_ts -= 2.5
                st.last_frame_ts -= 2.5
            code, expired = self._req("/api/state", "GET")
            self.assertEqual(code, 200)
            self.assertEqual(expired["status"], "stale_frame")
            self.assertIsNone(expired["decision"])

            # capture_reference() rejects stale live frame
            with self.assertRaises(ValueError):
                st.capture_reference()

            # 4) 1-frame class flicker never flashes false OK
            self._req("/api/mode", "POST", {"mode": "browser"})
            yerli_yerinde_app.align = lambda _f: ref_w.copy()
            st.process_camera_frame(blank, capture_ref=False)
            st.process_camera_frame(blank, capture_ref=False)
            st.process_camera_frame(blank, capture_ref=True)
            yerli_yerinde_app.align = lambda _f: now_w.copy()
            for _ in range(3):
                st.process_camera_frame(blank, capture_ref=False)

            dec_ok = orig_compare(st.engine.encode(ref_w), st.engine.encode(ref_w))
            dec_bad = orig_compare(st.engine.encode(ref_w), st.engine.encode(now_w))
            seq = [dec_ok, dec_bad, dec_ok, dec_bad]
            pos = {"i": 0}
            yerli_yerinde_app.compare = lambda _r, _n: seq[pos.__setitem__("i", pos["i"] + 1) or (pos["i"] - 1)]
            for _ in seq:
                snap = st.process_camera_frame(blank, capture_ref=False)
                self.assertFalse(bool((snap.get("decision") or {}).get("ok")))
            yerli_yerinde_app.compare = orig_compare

            # 5) USB unconsumed duplicate (>1.2s) and frozen identical frames clear decision
            self._req("/api/mode", "POST", {"mode": "usb"})
            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            with st._usb_lock:
                st._usb_running = True
                st._usb_error = None
                st._usb_latest_frame = blank.copy()
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
                st._usb_frame_seq = 1
                st._usb_consumed_seq = 0
                st._usb_identical_count = 0
            st.step_usb(capture_ref=False)
            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
            s_usb_ref = st.step_usb(capture_ref=True)
            self.assertTrue(s_usb_ref["reference_captured"])
            for _ in range(2):
                with st._usb_lock:
                    st._usb_frame_seq += 1
                    st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
                s_usb_ok = st.step_usb(capture_ref=False)
            self.assertTrue(s_usb_ok["decision"]["ok"])

            with st._usb_lock:
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic() - 1.4
            s_dup = st.step_usb(capture_ref=False)
            self.assertEqual(s_dup["status"], "stale_frame")
            self.assertIsNone(s_dup["decision"])

            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
                st._usb_identical_count = yerli_yerinde_app.USB_FROZEN_IDENTICAL_FRAMES
            s_frz = st.step_usb(capture_ref=False)
            self.assertEqual(s_frz["status"], "stale_frame")
            self.assertIsNone(s_frz["decision"])
            with st._usb_lock:
                st._usb_running = False

            # 6) Confirm gap (>2s) resets streak, action signature change requires re-confirm, and red->green recovers
            self._req("/api/mode", "POST", {"mode": "browser"})
            yerli_yerinde_app.align = lambda _f: ref_w.copy()
            st.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(st.process_camera_frame(blank, capture_ref=True)["reference_captured"])
            g1 = st.process_camera_frame(blank, capture_ref=False)
            self.assertIsNone(g1["decision"])
            with st.lock:
                st.last_frame_ts -= 2.5
            g2 = st.process_camera_frame(blank, capture_ref=False)
            self.assertIsNone(g2["decision"])
            g3 = st.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(g3["decision"]["ok"])

            cells_2w = [
                {"slot": f"{r}{c}", "state": ("wrong" if f"{r}{c}" in ("A1", "A2") else "ok"), "distance": 0.5}
                for r in "ABC" for c in "1234"
            ]
            dec_cmp = {"cells": cells_2w, "actions": ["A1 parçasını referansla karşılaştırın.", "A2 parçasını referansla karşılaştırın."], "ok": False}
            dec_swp = {"cells": cells_2w, "actions": ["A1 ile A2 parçalarının yerini değiştirin."], "ok": False}
            yerli_yerinde_app.compare = lambda _r, _n: dec_cmp
            st.process_camera_frame(blank, capture_ref=False)
            self.assertEqual(st.process_camera_frame(blank, capture_ref=False)["status"], "ready")
            yerli_yerinde_app.compare = lambda _r, _n: dec_swp
            s_act_chg = st.process_camera_frame(blank, capture_ref=False)
            self.assertEqual(s_act_chg["status"], "unstable")
            self.assertIsNone(s_act_chg["decision"])
            s_act_ok = st.process_camera_frame(blank, capture_ref=False)
            self.assertEqual(s_act_ok["status"], "ready")
            self.assertEqual(s_act_ok["decision"]["actions"], dec_swp["actions"])
            yerli_yerinde_app.compare = orig_compare
            for _ in range(3):
                s_rec_green = st.process_camera_frame(blank, capture_ref=False)
            self.assertTrue(s_rec_green["decision"]["ok"])
        finally:
            yerli_yerinde_app.align = orig_align
            yerli_yerinde_app.compare = orig_compare
            self._req("/api/mode", "POST", {"mode": "demo"})

    def test_ref_seq_mode_gen_and_late_capture_ref_guards(self):
        ref_ok, miss_now = demo("missing")
        blank = np.full((240, 320, 3), 240, dtype=np.uint8)
        st = self.server.state
        orig_align = yerli_yerinde_app.align
        try:
            _, m_b = self._req("/api/mode", "POST", {"mode": "browser"})
            gen_b = m_b["mode_gen"]
            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            st.process_camera_frame(blank, capture_ref=False, mode_gen=gen_b, frame_seq=1)
            cap1 = st.process_camera_frame(blank, capture_ref=True, ref_token="b-1", mode_gen=gen_b, frame_seq=2)
            self.assertTrue(cap1["reference_captured"])
            seq1 = cap1["ref_seq"]
            self.assertGreater(seq1, 0)

            # Duplicate ref_token must not re-capture reference
            dup = st.process_camera_frame(blank, capture_ref=True, ref_token="b-1", mode_gen=gen_b, frame_seq=3)
            self.assertFalse(dup["reference_captured"])
            self.assertEqual(dup["ref_seq"], seq1)

            # Newer normal frame advances _max_client_seq; late out-of-order capture_ref=1 with missing kit is rejected!
            yerli_yerinde_app.align = lambda _f: miss_now.copy()
            st.process_camera_frame(blank, capture_ref=False, mode_gen=gen_b, frame_seq=10)
            late = st.process_camera_frame(blank, capture_ref=True, ref_token="b-late", mode_gen=gen_b, frame_seq=9)
            self.assertTrue(late["stale_request"])
            self.assertFalse(late["reference_captured"])
            self.assertEqual(late["ref_seq"], seq1)

            # Preserved ok reference still detects missing kit
            for k in range(11, 16):
                cur = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen_b, frame_seq=k)
            self.assertFalse(cur["decision"]["ok"])
            self.assertTrue(any(c["state"] == "missing" for c in cur["decision"]["cells"]))

            # clear_reference bumps mode_gen so late capture_ref with old mode_gen is rejected
            _, clr = self._req("/api/reference/clear", "POST", {})
            self.assertGreater(clr["mode_gen"], gen_b)
            late_clear = st.process_camera_frame(blank, capture_ref=True, ref_token="b-oldgen", mode_gen=gen_b, frame_seq=99)
            self.assertTrue(late_clear["stale_request"])
            self.assertFalse(st.get_state()["has_reference"])

            # USB mode: late frame_seq and stale mode_gen rejected without mutating reference
            _, m_u = self._req("/api/mode", "POST", {"mode": "usb"})
            gen_u = m_u["mode_gen"]
            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            with st._usb_lock:
                st._usb_running = True
                st._usb_error = None
                st._usb_latest_frame = blank.copy()
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
                st._usb_frame_seq = 1
                st._usb_consumed_seq = 0
                st._usb_identical_count = 0
            st.step_usb(capture_ref=False, mode_gen=gen_u, frame_seq=1)
            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
            u_cap = st.step_usb(capture_ref=True, ref_token="u-1", mode_gen=gen_u, frame_seq=2)
            self.assertTrue(u_cap["reference_captured"])
            u_seq = u_cap["ref_seq"]
            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
            st.step_usb(capture_ref=False, mode_gen=gen_u, frame_seq=5)
            u_late = st.step_usb(capture_ref=True, ref_token="u-late", mode_gen=gen_u, frame_seq=4)
            self.assertTrue(u_late["stale_request"])
            self.assertEqual(u_late["ref_seq"], u_seq)
            with st._usb_lock:
                st._usb_running = False
        finally:
            yerli_yerinde_app.align = orig_align
            self._req("/api/mode", "POST", {"mode": "demo"})

    def test_tab_session_reference_isolation_and_multitab_guards(self):
        """Per-tab client_id prevents accidental stale-reference reuse (UI session hygiene, not access control)."""
        ref_ok, miss_now = demo("missing")
        blank = np.full((240, 320, 3), 240, dtype=np.uint8)
        st = self.server.state
        orig_align = yerli_yerinde_app.align
        try:
            code, m1 = self._req("/api/mode", "POST", {"mode": "browser", "client_id": "tab1"})
            self.assertEqual(code, 200)
            gen1 = m1["mode_gen"]
            yerli_yerinde_app.align = lambda _f: ref_ok.copy()

            f1 = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=1, client_id="tab1")
            self.assertEqual(f1["status"], "no_reference")
            self.assertIsNone(f1["decision"])

            f2 = st.process_camera_frame(blank, capture_ref=True, ref_token="b-1", mode_gen=gen1, frame_seq=2, client_id="tab1")
            self.assertTrue(f2["reference_captured"])
            self.assertTrue(f2["has_reference"])
            seq1 = f2["ref_seq"]

            st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=3, client_id="tab1")
            f4 = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=4, client_id="tab1")
            self.assertTrue(f4["decision"]["ok"])

            # Same tab marker loss & >2s stall preserve reference and recover with 0 false OK
            def _no_marker(_f):
                raise ValueError("Dört köşe işaretini görünür tutun (0/4).")
            yerli_yerinde_app.align = _no_marker
            fm = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=5, client_id="tab1")
            self.assertEqual(fm["status"], "no_markers")
            self.assertTrue(fm["has_reference"])
            self.assertIsNone(fm["decision"])

            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            for k in (6, 7, 8):
                frec = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=k, client_id="tab1")
            self.assertTrue(frec["decision"]["ok"])
            self.assertEqual(frec["ref_seq"], seq1)

            with st.lock:
                st.decision_ts -= 2.5
                st.last_frame_ts -= 2.5
            _, s_exp = self._req("/api/state?client_id=tab1", "GET")
            self.assertEqual(s_exp["status"], "stale_frame")
            self.assertTrue(s_exp["has_reference"])
            self.assertIsNone(s_exp["decision"])

            yerli_yerinde_app.align = lambda _f: miss_now.copy()
            for k in (9, 10, 11, 12):
                fx = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=k, client_id="tab1")
                if fx["decision"] is not None:
                    self.assertFalse(fx["decision"]["ok"])
            self.assertFalse(fx["decision"]["ok"])

            # New Tab 2 after abrupt close (Tab 1 had frame_seq=12, no /api/browser/stop)
            _, s_t2 = self._req("/api/state?client_id=tab2", "GET")
            self.assertFalse(s_t2["has_reference"])
            self.assertTrue(s_t2["foreign_reference"])
            self.assertIsNone(s_t2["decision"])

            yerli_yerinde_app.align = lambda _f: ref_ok.copy()
            t2_f1 = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=1, client_id="tab2")
            self.assertFalse(t2_f1["stale_request"])
            self.assertEqual(t2_f1["status"], "no_reference")
            self.assertIsNone(t2_f1["decision"])
            self.assertTrue(t2_f1["foreign_reference"])

            # Late beforeunload /api/browser/stop from Tab 1 does not disrupt Tab 2
            _, late_stop = self._req("/api/browser/stop", "POST", {"client_id": "tab1"})
            self.assertEqual(late_stop["mode_gen"], gen1)

            # Tab 2 captures its own ref reusing short ref_token "b-1" (per-client scoped)
            t2_f2 = st.process_camera_frame(blank, capture_ref=True, ref_token="b-1", mode_gen=gen1, frame_seq=2, client_id="tab2")
            self.assertTrue(t2_f2["reference_captured"])
            self.assertGreater(t2_f2["ref_seq"], seq1)

            # Tab 1 next frame loses ref ownership safely
            t1_after = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=20, client_id="tab1")
            self.assertFalse(t1_after["has_reference"])
            self.assertTrue(t1_after["foreign_reference"])
            self.assertIsNone(t1_after["decision"])

            # Tab 2 resumes and stops cleanly -> Tab 3 sees no_reference
            st.process_camera_frame(blank, capture_ref=False, mode_gen=gen1, frame_seq=3, client_id="tab2")
            _, t2_stop = self._req("/api/browser/stop", "POST", {"client_id": "tab2"})
            gen2 = t2_stop["mode_gen"]
            self.assertGreater(gen2, gen1)
            t3_f1 = st.process_camera_frame(blank, capture_ref=False, mode_gen=gen2, frame_seq=1, client_id="tab3")
            self.assertEqual(t3_f1["status"], "no_reference")
            self.assertIsNone(t3_f1["decision"])

            # USB mode: Tab A captures ref, Tab B does not inherit it
            _, mu = self._req("/api/mode", "POST", {"mode": "usb", "client_id": "usbA"})
            gen_u = mu["mode_gen"]
            with st._usb_lock:
                st._usb_running = True
                st._usb_error = None
                st._usb_latest_frame = blank.copy()
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
                st._usb_frame_seq = 1
                st._usb_consumed_seq = 0
                st._usb_identical_count = 0
            st.step_usb(capture_ref=False, mode_gen=gen_u, frame_seq=1, client_id="usbA")
            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
            ucap = st.step_usb(capture_ref=True, ref_token="u-1", mode_gen=gen_u, frame_seq=2, client_id="usbA")
            self.assertTrue(ucap["reference_captured"])
            _, su_b = self._req("/api/state?client_id=usbB", "GET")
            self.assertFalse(su_b["has_reference"])
            self.assertTrue(su_b["foreign_reference"])
            self.assertIsNone(su_b["decision"])
            with st._usb_lock:
                st._usb_frame_seq += 1
                st._usb_last_ok_ts = yerli_yerinde_app.time.monotonic()
            ub_step = st.step_usb(capture_ref=False, mode_gen=gen_u, frame_seq=1, client_id="usbB")
            self.assertEqual(ub_step["status"], "no_reference")
            self.assertIsNone(ub_step["decision"])
            with st._usb_lock:
                st._usb_running = False
        finally:
            yerli_yerinde_app.align = orig_align
            self._req("/api/mode", "POST", {"mode": "demo"})

    def test_coarse_to_fine_align_fallback_and_http11_keepalive(self):
        ref_ok, now_mixed = demo("mixed")
        p1024 = cv2.resize(make_photo(now_mixed, skew=False), (1024, 724), interpolation=cv2.INTER_AREA)
        tilted = cv2.resize(make_photo(now_mixed, skew=True), (1024, 724), interpolation=cv2.INTER_AREA)
        dark = np.clip(p1024.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
        ok_jpg, buf = cv2.imencode(".jpg", cv2.GaussianBlur(p1024, (5, 5), 1.5), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
        self.assertTrue(ok_jpg)
        blur_q45 = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        eng = self.server.state.engine
        ref_c = eng.encode(ref_ok)
        exp_states = [c["state"] for c in core.compare(ref_c, eng.encode(now_mixed))["cells"]]
        for label, img in [("1024", p1024), ("tilt", tilted), ("dark", dark), ("blur_q45", blur_q45)]:
            with self.subTest(case=label):
                warped = core.align(img)
                self.assertEqual(warped.shape, (576, 768, 3))
                got_states = [c["state"] for c in core.compare(ref_c, eng.encode(warped))["cells"]]
                self.assertEqual(got_states, exp_states)

        # Negative controls still rejected
        occ = p1024.copy()
        occ[10:120, 10:120] = 40
        tiny = np.full((720, 1280, 3), 80, np.uint8)
        tiny[275:445, 520:760] = cv2.resize(p1024, (240, 170), interpolation=cv2.INTER_AREA)
        too_dark = np.clip(p1024.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
        for neg_label, neg_img in [("occ", occ), ("tiny", tiny), ("too_dark", too_dark)]:
            with self.subTest(neg=neg_label):
                with self.assertRaises(ValueError):
                    core.align(neg_img)

        # Coarse miss automatically falls back to full-res _detect_markers
        calls = []
        orig_detect = core._detect_markers

        def _miss_coarse(gray):
            calls.append(gray.shape[:2])
            if max(gray.shape[:2]) <= 640:
                return (), None
            return orig_detect(gray)

        with patch.object(core, "_detect_markers", side_effect=_miss_coarse):
            warped_fb = core.align(p1024)
        self.assertEqual(warped_fb.shape, (576, 768, 3))
        self.assertEqual(len(calls), 2)
        self.assertLessEqual(max(calls[0]), 640)
        self.assertEqual(calls[1], (724, 1024))

        # HTTP/1.1 persistent keep-alive reuses a single TCP connection cleanly, 403 still closes
        self.assertEqual(yerli_yerinde_app.YerliYerindeHandler.protocol_version, "HTTP/1.1")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            for _ in range(3):
                conn.request("GET", "/api/state")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.version, 11)
                self.assertIn("engine_name", body)
            conn.request("POST", "/api/mode", body=b'{"mode":"demo"}', headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
            r403 = conn.getresponse()
            r403.read()
            self.assertEqual(r403.status, 403)
        finally:
            conn.close()


class BenchSplitChecks(unittest.TestCase):
    def test_final_split_works_and_disjoint(self):
        case, pair, y = bench.sample(0, "final")
        self.assertIn(case, ("ok", "missing", "extra", "swap", "wrong", "move", "mixed"))
        self.assertEqual(pair.shape[1] * 3, pair.shape[0] * 8)
        self.assertEqual(len(y), 12)


if __name__ == "__main__":
    unittest.main()

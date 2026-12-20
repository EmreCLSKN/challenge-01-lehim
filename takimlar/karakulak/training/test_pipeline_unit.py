"""Self-contained unit tests for NOCTIS-O1 runtime, evaluator, schema, and Core 0 architectures."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TEAM_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TEAM_ROOT.parent.parent
SRC_DIR = TEAM_ROOT / "src"
OLCUM_DIR = REPO_ROOT / "olcum"
for p in (SRC_DIR, OLCUM_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from calistir import TakimHatasi, sonucu_dogrula  # noqa: E402
from degerlendir import evaluate_detections  # noqa: E402
from noctis_pipeline import (  # noqa: E402
    Detection,
    LumaHysteresisGate,
    NoctisO1Pipeline,
    _create_ort_session,
    compute_bt601_luma,
    decode_yolov8_heads,
    letterbox_rgb,
)


class NoctisO1UnitTests(unittest.TestCase):
    def test_luma_and_hysteresis_gate(self) -> None:
        dark = np.zeros((32, 32, 3), dtype=np.uint8)
        bright = np.full((32, 32, 3), 200, dtype=np.uint8)
        self.assertEqual(compute_bt601_luma(dark), 0.0)
        self.assertLess(abs(compute_bt601_luma(bright) - 200.0 / 255.0), 1e-4)

        rng = np.random.default_rng(0)
        grad = np.tile(np.linspace(0, 220, 512, dtype=np.uint8), (384, 1))
        synth = np.stack([grad, np.roll(grad, 32, axis=1), rng.integers(0, 60, (384, 512), dtype=np.uint8)], axis=-1)
        exact_luma = float(np.mean(0.299 * synth[..., 0] + 0.587 * synth[..., 1] + 0.114 * synth[..., 2]) / 255.0)
        self.assertLess(abs(compute_bt601_luma(synth) - exact_luma), 1e-4)

        # Adversarial striped pattern (period 4) that would alias under stride-4 subsampling
        stripes = np.zeros((384, 512, 3), dtype=np.uint8)
        stripes[:, 1::4, :] = 255
        self.assertLess(abs(compute_bt601_luma(stripes) - 0.25), 1e-4)
        import noctis_pipeline as _np_mod
        orig_cv2 = _np_mod.cv2
        try:
            _np_mod.cv2 = None
            self.assertLess(abs(compute_bt601_luma(stripes) - 0.25), 1e-4)
        finally:
            _np_mod.cv2 = orig_cv2

        gate = LumaHysteresisGate(luma_on=0.08, luma_off=0.10, ema_alpha=0.5)
        active, ema = gate.update(0.05)
        self.assertTrue(active)
        self.assertLess(abs(ema - 0.05), 1e-6)
        active, _ = gate.update(0.11)
        self.assertTrue(active)
        active, _ = gate.update(0.15)
        self.assertFalse(active)

    def test_letterbox_square_and_rect(self) -> None:
        img = np.zeros((384, 512, 3), dtype=np.uint8)
        boxed_sq, s_sq, px_sq, py_sq = letterbox_rgb(img, target_size=512)
        self.assertEqual(boxed_sq.shape, (512, 512, 3))
        self.assertEqual((s_sq, px_sq, py_sq), (1.0, 0.0, 64.0))

        boxed_rect, s_rect, px_rect, py_rect = letterbox_rgb(img, target_size=(384, 512))
        self.assertIs(boxed_rect, img)
        self.assertEqual((s_rect, px_rect, py_rect), (1.0, 0.0, 0.0))

    def test_decode_yolov8_heads_rect_and_square(self) -> None:
        heads = []
        for h, w in ((48, 64), (24, 32), (12, 16)):
            heads.append(np.zeros((1, 64, h, w), dtype=np.float32))
            cls_arr = np.full((1, 12, h, w), -10.0, dtype=np.float32)
            if h == 12:
                cls_arr[0, 4, 6, 8] = 4.0
            heads.append(cls_arr)
        dets = decode_yolov8_heads(
            heads, scale=1.0, pad_x=0.0, pad_y=0.0, orig_w=512, orig_h=384, input_size=(384, 512), conf_thresh=0.5
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_name, "Car")
        self.assertGreater(dets[0].confidence, 0.9)

    def test_sonuc_json_official_validator(self) -> None:
        valid_payload = {
            "metrik_adi": "mAP@0.5",
            "metrik_degeri": 0.6881,
            "fps": 10.5,
            "gecikme_ort_ms": 95.2,
            "gecikme_p95_ms": 120.4,
            "ornek_sayisi": 200,
            "ek_metrikler": {
                "mAP@0.5:0.95": 0.4723,
                "precision": 0.7281,
                "recall": 0.7061,
                "degerlendirilen_sinif_sayisi": 11,
                "etiketsiz_sinif_tahmin_sayisi": 3,
                "conf_thresh": 0.05,
                "iou_thresh": 0.45,
                "eval_conf": 0.25,
                "throughput_fps": 11.2,
                "core0_tidl_aktif": 0,
                "core1_tidl_aktif": 0,
                "core0_cekirdek_sabit": 0,
                "core1_cekirdek_sabit": 0,
                "core0_tetiklenen_ornek": 71,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sonuc.json"
            p.write_text(json.dumps(valid_payload), encoding="utf-8")
            parsed = sonucu_dogrula(p)
            self.assertEqual(parsed["metrik_degeri"], 0.6881)

            bad_payload = json.loads(json.dumps(valid_payload))
            bad_payload["ek_metrikler"]["core0_backend"] = "CPUExecutionProvider"
            p.write_text(json.dumps(bad_payload), encoding="utf-8")
            with self.assertRaises(TakimHatasi):
                sonucu_dogrula(p)

    def test_evaluate_detections_synthetic(self) -> None:
        # 1) Duplicate prediction on single GT
        gt_single = [np.array([[0, 10.0, 10.0, 50.0, 50.0]], dtype=np.float32)]
        preds_dup = [
            [
                Detection(0, "c0", 0.90, 10.0, 10.0, 50.0, 50.0),
                Detection(0, "c0", 0.80, 10.0, 10.0, 50.0, 50.0),
            ]
        ]
        m_dup = evaluate_detections(preds_dup, gt_single, num_classes=2, eval_conf=0.25)
        self.assertEqual(m_dup["precision"], 0.5)
        self.assertEqual(m_dup["recall"], 1.0)
        self.assertEqual(m_dup["evaluated_classes"], 1)

        # 2) Two overlapping GT boxes: second pred has higher IoU with already-matched GT0,
        #    but IoU >= 0.5 with unmatched GT1 -> must match GT1 under standard COCO matching.
        gt_two = [np.array([[0, 0.0, 0.0, 100.0, 100.0], [0, 30.0, 0.0, 130.0, 100.0]], dtype=np.float32)]
        preds_two = [
            [
                Detection(0, "c0", 0.95, 0.0, 0.0, 100.0, 100.0),
                Detection(0, "c0", 0.85, 10.0, 0.0, 110.0, 100.0),  # IoU(GT0)=0.818, IoU(GT1)=0.667
            ]
        ]
        m_two = evaluate_detections(preds_two, gt_two, num_classes=1, eval_conf=0.25)
        self.assertGreaterEqual(m_two["map50"], 0.99)
        self.assertEqual(m_two["recall"], 1.0)

        # 3) Empty class with 0 predictions
        m_empty = evaluate_detections([[]], gt_single, num_classes=1, eval_conf=0.25)
        self.assertEqual(m_empty["map50"], 0.0)

        # 4) Prediction on class with 0 GT tracked in unlabeled_class_preds
        preds_unlabeled = [
            [
                Detection(0, "c0", 0.90, 10.0, 10.0, 50.0, 50.0),
                Detection(1, "c1", 0.90, 60.0, 60.0, 90.0, 90.0),
            ]
        ]
        m_unl = evaluate_detections(preds_unlabeled, gt_single, num_classes=2, eval_conf=0.25)
        self.assertEqual(m_unl["evaluated_classes"], 1)
        self.assertEqual(m_unl["unlabeled_class_preds"], 1)
        self.assertGreaterEqual(m_unl["map50"], 0.99)

    def test_require_tidl_raises_when_unavailable(self) -> None:
        try:
            import onnxruntime as ort  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        if "TIDLExecutionProvider" in ort.get_available_providers():
            self.skipTest("TIDLExecutionProvider is available in this environment")
        onnx_p = TEAM_ROOT / "model" / "karakulak_retinex.onnx"
        if not onnx_p.is_file():
            self.skipTest("karakulak_retinex.onnx not present")
        with self.assertRaises(RuntimeError):
            _create_ort_session(onnx_p, None, prefer_tidl=True, require_tidl=True)

    def test_core0_models_if_torch_available(self) -> None:
        try:
            import torch
            from karakulak_retinex import KarakulakRetinexNet, KarakulakRetinexNetFast, KarakulakUNetRetinex
        except ImportError:
            self.skipTest("torch not installed")
        x = torch.rand(1, 3, 384, 512)
        for cls in (KarakulakRetinexNet, KarakulakRetinexNetFast, KarakulakUNetRetinex):
            m = cls().eval()
            with torch.no_grad():
                out, r, g = m.forward_with_aux(x)
            self.assertEqual(out.shape, (1, 3, 384, 512))
            self.assertEqual(r.shape, (1, 3, 384, 512))
            self.assertEqual(g.shape, (1, 3, 384, 512))
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_pipeline_smoke_cpu(self) -> None:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        model_dir = TEAM_ROOT / "model"
        if not (model_dir / "karakulak_detector.onnx").is_file():
            self.skipTest("karakulak_detector.onnx not present")
        pipe = NoctisO1Pipeline(model_dir=model_dir, prefer_tidl=False, conf_thresh=0.25)
        dummy = np.full((384, 512, 3), 10, dtype=np.uint8)
        dets, meta = pipe.detect_rgb(dummy)
        self.assertIsInstance(dets, list)
        self.assertTrue(meta["enhanced"])
        self.assertEqual(
            set(meta["timings_ms"].keys()),
            {"luma_ms", "core0_ms", "letterbox_ms", "core1_ms", "decode_nms_ms"},
        )

    def test_async_dual_frame_latency_includes_core0(self) -> None:
        import time as _t
        from noctis_pipeline import NoctisAsyncDualC7xPipeline

        class _DummyPipe:
            luma_threshold = 0.08
            core0_sess = object()
            det_input_h = 512
            det_input_w = 512

            def enhance_rgb(self, rgb_u8: np.ndarray, keep_native_res: bool = False) -> np.ndarray:
                _t.sleep(0.03)
                return rgb_u8

            def _run_core1_on_prepared(self, work_rgb, use_enhance, luma, t0, orig_hw=None, luma_ms=0.0, core0_ms=0.0):
                _t.sleep(0.01)
                return [], {
                    "mean_luma": luma,
                    "enhanced": use_enhance,
                    "latency_ms": (_t.perf_counter() - t0) * 1000.0,
                    "orig_hw": orig_hw,
                    "timings_ms": {"luma_ms": luma_ms, "core0_ms": core0_ms, "letterbox_ms": 0.0, "core1_ms": 10.0, "decode_nms_ms": 0.0},
                }

        dark = np.zeros((64, 64, 3), dtype=np.uint8)
        with NoctisAsyncDualC7xPipeline(_DummyPipe()) as async_pipe:  # type: ignore[arg-type]
            results = list(async_pipe.process_stream([dark, dark, dark]))
        self.assertEqual(len(results), 3)
        for _dets, meta in results:
            self.assertGreaterEqual(meta["latency_ms"], 35.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

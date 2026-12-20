"""NOCTIS-O1: Adaptive Dual-C7x Edge AI Runtime (Core 0 Retinex + Core 1 YOLOv8s@512).

Designed for T3 Gemstone O1 (TI AM67A / J722S, 2x C7x + MMA) via ONNX Runtime
TIDLExecutionProvider, with automatic CPUExecutionProvider fallback off-board.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

from PIL import Image

EXDARK_CLASSES: list[str] = [
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def compute_bt601_luma(rgb_u8: np.ndarray) -> float:
    """Return exact normalized BT.601 luminance mean in [0, 1] without full-frame float allocation."""
    if cv2 is not None:
        r_m, g_m, b_m = cv2.mean(rgb_u8)[:3]
        return float((0.299 * r_m + 0.587 * g_m + 0.114 * b_m) / 255.0)
    return float(
        (
            0.299 * float(rgb_u8[..., 0].mean())
            + 0.587 * float(rgb_u8[..., 1].mean())
            + 0.114 * float(rgb_u8[..., 2].mean())
        )
        / 255.0
    )


class LumaHysteresisGate:
    """EMA-smoothed hysteresis gate to prevent frame-by-frame flicker near luma_on."""

    def __init__(self, luma_on: float = 0.08, luma_off: float = 0.10, ema_alpha: float = 0.30) -> None:
        self.luma_on = float(luma_on)
        self.luma_off = max(float(luma_off), self.luma_on + 1e-4)
        self.ema_alpha = float(ema_alpha)
        self.ema_luma: float | None = None
        self.active: bool = False

    def update(self, luma: float) -> tuple[bool, float]:
        if self.ema_luma is None:
            self.ema_luma = float(luma)
        else:
            self.ema_luma = self.ema_alpha * float(luma) + (1.0 - self.ema_alpha) * self.ema_luma

        if not self.active and self.ema_luma < self.luma_on:
            self.active = True
        elif self.active and self.ema_luma >= self.luma_off:
            self.active = False
        return self.active, self.ema_luma


def resize_rgb(rgb_u8: np.ndarray, width: int, height: int, linear: bool = True) -> np.ndarray:
    if rgb_u8.shape[1] == width and rgb_u8.shape[0] == height:
        return rgb_u8
    if cv2 is not None:
        interp = cv2.INTER_LINEAR if linear else cv2.INTER_AREA
        return cv2.resize(rgb_u8, (width, height), interpolation=interp)
    resample = Image.Resampling.BILINEAR if linear else Image.Resampling.BOX
    return np.asarray(Image.fromarray(rgb_u8).resize((width, height), resample=resample))


def letterbox_rgb(
    rgb_u8: np.ndarray, target_size: int | tuple[int, int] = 512, pad_value: int = 114
) -> tuple[np.ndarray, float, float, float]:
    """Letterbox HWC RGB uint8 image to square or rectangular (target_h, target_w)."""
    if isinstance(target_size, int):
        target_h, target_w = target_size, target_size
    else:
        target_h, target_w = int(target_size[0]), int(target_size[1])

    h, w = rgb_u8.shape[:2]
    if h == target_h and w == target_w:
        return rgb_u8, 1.0, 0.0, 0.0

    scale = min(target_h / max(h, 1), target_w / max(w, 1))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = resize_rgb(rgb_u8, new_w, new_h, linear=True)

    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    if cv2 is not None:
        boxed = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
        )
    else:
        boxed = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
        boxed[top : top + new_h, left : left + new_w] = resized

    if boxed.shape[0] != target_h or boxed.shape[1] != target_w:
        boxed = resize_rgb(boxed, target_w, target_h, linear=True)
    return boxed, scale, float(left), float(top)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Pure-NumPy greedy NMS on Nx4 xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


def _finalize_detections(
    xyxy_input: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_w: int,
    orig_h: int,
    iou_thresh: float,
    max_det: int,
    names: list[str],
) -> list[Detection]:
    """Un-letterbox xyxy boxes, run class-aware NMS, and build Detection objects."""
    if len(confs) == 0:
        return []
    x1 = np.clip((xyxy_input[:, 0] - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((xyxy_input[:, 1] - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((xyxy_input[:, 2] - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((xyxy_input[:, 3] - pad_y) / scale, 0.0, float(orig_h))
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    max_wh = 4096.0
    offsets = cls_ids.astype(np.float32)[:, None] * max_wh
    keep = nms_boxes(xyxy + offsets, confs, iou_thresh=iou_thresh)[:max_det]

    dets: list[Detection] = []
    for idx in keep:
        cid = int(cls_ids[idx])
        cname = names[cid] if cid < len(names) else f"class_{cid}"
        dets.append(
            Detection(
                class_id=cid,
                class_name=cname,
                confidence=float(confs[idx]),
                x1=float(xyxy[idx, 0]),
                y1=float(xyxy[idx, 1]),
                x2=float(xyxy[idx, 2]),
                y2=float(xyxy[idx, 3]),
            )
        )
    return dets


def decode_yolov8(
    raw_out: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_w: int,
    orig_h: int,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    max_det: int = 300,
    class_names: list[str] | None = None,
) -> list[Detection]:
    """Decode Ultralytics YOLOv8 [1, 4+nc, N] output into image-space Detections."""
    names = class_names or EXDARK_CLASSES
    pred = np.squeeze(raw_out, axis=0)
    if pred.ndim == 2 and pred.shape[0] == 4 + len(names):
        pred = pred.T  # (N, 4 + nc)

    boxes_cxcywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_scores)), cls_ids]

    mask = confs >= conf_thresh
    if not np.any(mask):
        return []

    cx, cy, bw, bh = boxes_cxcywh[mask, 0], boxes_cxcywh[mask, 1], boxes_cxcywh[mask, 2], boxes_cxcywh[mask, 3]
    xyxy_input = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
    return _finalize_detections(
        xyxy_input, confs[mask], cls_ids[mask], scale, pad_x, pad_y, orig_w, orig_h, iou_thresh, max_det, names
    )


def decode_yolov8_heads(
    raw_outs: list[np.ndarray],
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_w: int,
    orig_h: int,
    input_size: int | tuple[int, int] = 512,
    reg_max: int = 16,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    max_det: int = 300,
    class_names: list[str] | None = None,
) -> list[Detection]:
    """Decode 6 TIDL-friendly YOLOv8 Detect Conv heads (3x box DFL + 3x class logits)."""
    names = class_names or EXDARK_CLASSES
    nc = len(names)
    box_ch = 4 * reg_max
    bins = np.arange(reg_max, dtype=np.float32)
    if isinstance(input_size, int):
        in_h, in_w = input_size, input_size
    else:
        in_h, in_w = int(input_size[0]), int(input_size[1])

    by_hw: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for arr in raw_outs:
        if arr.ndim != 4:
            continue
        _, ch, h, w = arr.shape
        slot = by_hw.setdefault((h, w), {})
        if ch == box_ch:
            slot["box"] = arr
        elif ch == nc:
            slot["cls"] = arr

    all_xyxy: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []
    all_cids: list[np.ndarray] = []

    logit_thresh = float(np.log(max(conf_thresh, 1e-6) / max(1.0 - conf_thresh, 1e-6)))

    for (h, w), slot in sorted(by_hw.items(), key=lambda kv: kv[0][0], reverse=True):
        if "box" not in slot or "cls" not in slot:
            continue
        stride_h = float(in_h) / float(h)
        stride_w = float(in_w) / float(w)
        cls_flat = slot["cls"][0].reshape(nc, h * w).T
        max_logits = cls_flat.max(axis=1)

        mask = max_logits >= logit_thresh
        if not np.any(mask):
            continue

        sel_idx = np.flatnonzero(mask)
        confs_sel = 1.0 / (1.0 + np.exp(-np.clip(max_logits[sel_idx], -40.0, 40.0)))
        gx = (sel_idx % w).astype(np.float32) + 0.5
        gy = (sel_idx // w).astype(np.float32) + 0.5

        box_flat = slot["box"][0].reshape(box_ch, h * w).T[sel_idx].reshape(-1, 4, reg_max)
        box_shifted = box_flat - box_flat.max(axis=-1, keepdims=True)
        box_exp = np.exp(box_shifted)
        box_prob = box_exp / np.sum(box_exp, axis=-1, keepdims=True)
        ltrb = np.sum(box_prob * bins, axis=-1)

        xyxy_s = np.stack(
            [
                (gx - ltrb[:, 0]) * stride_w,
                (gy - ltrb[:, 1]) * stride_h,
                (gx + ltrb[:, 2]) * stride_w,
                (gy + ltrb[:, 3]) * stride_h,
            ],
            axis=1,
        )
        all_xyxy.append(xyxy_s)
        all_confs.append(confs_sel)
        all_cids.append(np.argmax(cls_flat[sel_idx], axis=1))

    if not all_confs:
        return []

    return _finalize_detections(
        np.concatenate(all_xyxy, axis=0),
        np.concatenate(all_confs, axis=0),
        np.concatenate(all_cids, axis=0),
        scale,
        pad_x,
        pad_y,
        orig_w,
        orig_h,
        iou_thresh,
        max_det,
        names,
    )


def _resolve_tidl_tools_path() -> str:
    candidates = [
        os.environ.get("TIDL_TOOLS_PATH", ""),
        "/opt/tidl_tools",
        "/usr/lib/tidl",
    ]
    for cand in candidates:
        if cand and Path(cand).is_dir():
            return cand
    return ""


def _has_native_tidl_ep() -> bool:
    return Path("/usr/lib/libtidl_onnxrt_EP.so").is_file() or Path("/usr/lib/libvx_tidl_rt.so").is_file()


def _create_ort_session(
    onnx_path: Path,
    artifacts_dir: Path | None,
    core_number: int = 1,
    prefer_tidl: bool = True,
    require_tidl: bool = False,
    strict_core_pin: bool = False,
) -> tuple[Any, str]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3

    avail = ort.get_available_providers()
    tidl_tools = _resolve_tidl_tools_path()
    native_tidl = _has_native_tidl_ep()
    fallback_reason = "prefer_tidl=False"

    if prefer_tidl:
        if not tidl_tools and not native_tidl:
            fallback_reason = "TIDL_TOOLS_PATH and /usr/lib/libtidl_onnxrt_EP.so not found"
        elif "TIDLExecutionProvider" not in avail:
            fallback_reason = "TIDLExecutionProvider not in onnxruntime providers"
        elif artifacts_dir is None or not artifacts_dir.is_dir():
            fallback_reason = "TIDL artifacts directory missing"
        elif not any(artifacts_dir.glob("*tidl_net.bin")):
            fallback_reason = f"no *tidl_net.bin in {artifacts_dir}"
        else:
            base_opts: dict[str, Any] = {
                "artifacts_folder": str(artifacts_dir),
                "debug_level": 0,
            }
            if tidl_tools:
                base_opts["tidl_tools_path"] = tidl_tools
                base_opts["platform"] = "J7"
                base_opts["version"] = "7.2"

            # Try with explicit C7x core pinning first, then default core assignment unless strict_core_pin
            last_exc: Exception | None = None
            for extra in ({"core_number": core_number}, {}):
                if not extra and last_exc is not None:
                    if strict_core_pin:
                        raise RuntimeError(
                            f"Strict C7x core_number={core_number} pinning failed for {onnx_path.name}: {last_exc}"
                        )
                    print(
                        f"[NOCTIS-O1][WARN] C7x core_number={core_number} pinning failed for {onnx_path.name} ({last_exc}); retrying default TIDL assignment",
                        file=sys.stderr,
                    )
                try:
                    opts = {**base_opts, **extra}
                    sess = ort.InferenceSession(
                        str(onnx_path),
                        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                        provider_options=[opts, {}],
                        sess_options=so,
                    )
                    tag = f"TIDLExecutionProvider(core={core_number})" if extra else "TIDLExecutionProvider"
                    return sess, tag
                except Exception as exc:
                    last_exc = exc
            fallback_reason = f"TIDL init failed: {last_exc}"

        if require_tidl:
            raise RuntimeError(f"TIDL required for {onnx_path.name} but unavailable: {fallback_reason}")
        print(
            f"[NOCTIS-O1][WARN] TIDL unavailable for {onnx_path.name} ({fallback_reason}); falling back to CPUExecutionProvider",
            file=sys.stderr,
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"], sess_options=so)
    return sess, "CPUExecutionProvider"


class NoctisO1Pipeline:
    """Adaptive Dual-C7x Low-Light Enhancement + Object Detection Runtime."""

    def __init__(
        self,
        model_dir: Path,
        luma_threshold: float = 0.08,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        prefer_tidl: bool = True,
        require_tidl: bool = False,
        strict_core_pin: bool = False,
        class_names: list[str] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.luma_threshold = luma_threshold
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.class_names = class_names or EXDARK_CLASSES

        core0_onnx = self.model_dir / "karakulak_retinex.onnx"
        core1_raw_onnx = self.model_dir / "karakulak_detector_raw.onnx"
        core1_enh_onnx = self.model_dir / "karakulak_detector.onnx"

        # v15s640 (final): single uint8-input YOLOv8s@640 ReLU detector, 165/165 nodes on C7x.
        # When present it replaces the legacy Core0 Retinex + Core1 pair.
        v15_onnx = self.model_dir / "v15s640_core1_o1_u8_relu.onnx"
        self.v15_mode = v15_onnx.is_file()
        if self.v15_mode:
            core0_onnx = self.model_dir / "__disabled_core0__.onnx"
            core1_raw_onnx = v15_onnx
            core1_enh_onnx = v15_onnx

        core0_art = self._pick_existing(
            [
                self.model_dir / "tidl_core0" / "mixed_int16",
                self.model_dir / "tidl_core0" / "int16",
                self.model_dir / "tidl_core0" / "int8",
            ]
        )
        core1_raw_art = self._pick_existing(
            [self.model_dir / "tidl_v15s640"] if self.v15_mode else [self.model_dir / "tidl_core1_raw_int8"]
        )
        core1_enh_art = self._pick_existing(
            [self.model_dir / "tidl_core1_enh_int8", self.model_dir / "tidl_core1_int8"]
        )

        self.core0_sess = None
        self.core0_backend = "disabled"
        self.core0_in = ""
        if core0_onnx.is_file():
            self.core0_sess, self.core0_backend = _create_ort_session(
                core0_onnx,
                core0_art,
                core_number=1,
                prefer_tidl=prefer_tidl,
                require_tidl=require_tidl,
                strict_core_pin=strict_core_pin,
            )
            self.core0_in = self.core0_sess.get_inputs()[0].name

        # Core 1 raw/unified detector: pin to C7x Core 2 when paired as a unified detector alongside Core 0
        raw_target = core1_raw_onnx if core1_raw_onnx.is_file() else core1_enh_onnx
        raw_art = core1_raw_art if core1_raw_onnx.is_file() else core1_enh_art
        raw_core = 2 if (raw_target == core1_enh_onnx and self.core0_sess is not None) else 1
        self.core1_raw_sess, self.core1_raw_backend = _create_ort_session(
            raw_target,
            raw_art,
            core_number=raw_core,
            prefer_tidl=prefer_tidl,
            require_tidl=require_tidl,
            strict_core_pin=strict_core_pin,
        )
        self.core1_raw_in = self.core1_raw_sess.get_inputs()[0].name
        in_shape = self.core1_raw_sess.get_inputs()[0].shape
        self.det_input_h = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 512
        self.det_input_w = int(in_shape[3]) if len(in_shape) >= 4 and isinstance(in_shape[3], int) else self.det_input_h
        self.det_input_size = self.det_input_w
        self._core0_lock = threading.Lock()
        self._core1_lock = threading.Lock()
        self._c0_buf = np.empty((1, 3, 384, 512), dtype=np.float32)
        self.det_u8 = "uint8" in str(self.core1_raw_sess.get_inputs()[0].type)
        self._det_buf = np.empty(
            (1, 3, self.det_input_h, self.det_input_w), dtype=np.uint8 if self.det_u8 else np.float32
        )

        # Core 1 enhanced-domain detector (paired with Core 0 Retinex on Core 2)
        if core1_enh_onnx.is_file() and core1_enh_onnx != raw_target:
            self.core1_enh_sess, self.core1_enh_backend = _create_ort_session(
                core1_enh_onnx,
                core1_enh_art,
                core_number=2,
                prefer_tidl=prefer_tidl,
                require_tidl=require_tidl,
                strict_core_pin=strict_core_pin,
            )
            self.core1_enh_in = self.core1_enh_sess.get_inputs()[0].name
        else:
            self.core1_enh_sess = self.core1_raw_sess
            self.core1_enh_backend = self.core1_raw_backend
            self.core1_enh_in = self.core1_raw_in

    @staticmethod
    def _pick_existing(paths: list[Path]) -> Path | None:
        for p in paths:
            if p.is_dir() and any(p.glob("*tidl_net.bin")):
                return p
        return None

    def enhance_rgb(self, rgb_u8: np.ndarray, keep_native_res: bool = False) -> np.ndarray:
        """Run Core 0 KarakulakRetinexNet on an HWC RGB uint8 frame (512x384 static ONNX)."""
        if self.core0_sess is None:
            return rgb_u8
        orig_h, orig_w = rgb_u8.shape[:2]
        resized = resize_rgb(rgb_u8, 512, 384, linear=False)
        with self._core0_lock:
            np.multiply(resized.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=self._c0_buf[0])
            out = self.core0_sess.run(None, {self.core0_in: self._c0_buf})[0]
        out_hwc = np.clip(np.squeeze(out, axis=0), 0.0, 1.0).transpose(1, 2, 0)
        out_u8 = (out_hwc * 255.0).round().astype(np.uint8)
        if keep_native_res:
            return out_u8
        return resize_rgb(out_u8, orig_w, orig_h, linear=True)

    def _run_core1_on_prepared(
        self,
        work_rgb: np.ndarray,
        use_enhance: bool,
        luma: float,
        t0: float,
        orig_hw: tuple[int, int] | None = None,
        luma_ms: float = 0.0,
        core0_ms: float = 0.0,
    ) -> tuple[list[Detection], dict[str, Any]]:
        t_lb0 = time.perf_counter()
        work_h, work_w = work_rgb.shape[:2]
        boxed, scale, pad_x, pad_y = letterbox_rgb(work_rgb, target_size=(self.det_input_h, self.det_input_w))

        sess = self.core1_enh_sess if use_enhance else self.core1_raw_sess
        in_name = self.core1_enh_in if use_enhance else self.core1_raw_in
        with self._core1_lock:
            if self.det_u8:
                self._det_buf[0] = boxed.transpose(2, 0, 1)
            else:
                np.multiply(boxed.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=self._det_buf[0])
            t_c10 = time.perf_counter()
            raw_outs = sess.run(None, {in_name: self._det_buf})

        t_dec0 = time.perf_counter()
        if len(raw_outs) == 6:
            dets = decode_yolov8_heads(
                raw_outs,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                orig_w=work_w,
                orig_h=work_h,
                input_size=(self.det_input_h, self.det_input_w),
                conf_thresh=self.conf_thresh,
                iou_thresh=self.iou_thresh,
                class_names=self.class_names,
            )
        else:
            dets = decode_yolov8(
                raw_outs[0],
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                orig_w=work_w,
                orig_h=work_h,
                conf_thresh=self.conf_thresh,
                iou_thresh=self.iou_thresh,
                class_names=self.class_names,
            )

        if orig_hw is not None and orig_hw != (work_h, work_w) and dets:
            sx = float(orig_hw[1]) / float(max(work_w, 1))
            sy = float(orig_hw[0]) / float(max(work_h, 1))
            for d in dets:
                d.x1 *= sx
                d.x2 *= sx
                d.y1 *= sy
                d.y2 *= sy

        t_end = time.perf_counter()
        latency_ms = (t_end - t0) * 1000.0
        meta = {
            "mean_luma": round(luma, 4),
            "enhanced": use_enhance,
            "latency_ms": latency_ms,
            "orig_hw": orig_hw if orig_hw is not None else (work_h, work_w),
            "enhanced_rgb": work_rgb if use_enhance else None,
            "timings_ms": {
                "luma_ms": round(luma_ms, 3),
                "core0_ms": round(core0_ms, 3),
                "letterbox_ms": round((t_c10 - t_lb0) * 1000.0, 3),
                "core1_ms": round((t_dec0 - t_c10) * 1000.0, 3),
                "decode_nms_ms": round((t_end - t_dec0) * 1000.0, 3),
            },
        }
        return dets, meta

    def detect_rgb(
        self, rgb_u8: np.ndarray, force_enhance: bool | None = None
    ) -> tuple[list[Detection], dict[str, Any]]:
        """Run adaptive Dual-C7x enhancement + detection on an HWC RGB uint8 frame."""
        t0 = time.perf_counter()
        luma = compute_bt601_luma(rgb_u8)
        t_luma_end = time.perf_counter()
        luma_ms = (t_luma_end - t0) * 1000.0

        use_enhance = (luma < self.luma_threshold) if force_enhance is None else force_enhance
        use_enhance = bool(use_enhance and self.core0_sess is not None)
        orig_hw: tuple[int, int] = (int(rgb_u8.shape[0]), int(rgb_u8.shape[1]))

        core0_ms = 0.0
        if use_enhance:
            keep_native = (self.det_input_h, self.det_input_w) == (384, 512)
            t_c0 = time.perf_counter()
            work_rgb = self.enhance_rgb(rgb_u8, keep_native_res=keep_native)
            core0_ms = (time.perf_counter() - t_c0) * 1000.0
        else:
            work_rgb = rgb_u8
        return self._run_core1_on_prepared(
            work_rgb, use_enhance, luma, t0, orig_hw=orig_hw, luma_ms=luma_ms, core0_ms=core0_ms
        )


class NoctisAsyncDualC7xPipeline:
    """Double-buffered async Dual-C7x pipeline overlapping Core 0 (t+1) with Core 1 (t)."""

    def __init__(self, pipeline: NoctisO1Pipeline) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.pipe = pipeline
        self._core0_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c7x_core0")
        self._core1_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c7x_core1")

    def _run_stage0(self, rgb_u8: np.ndarray, use_enhance: bool, keep_native: bool) -> tuple[np.ndarray, float]:
        if not use_enhance:
            return rgb_u8, 0.0
        t_c0 = time.perf_counter()
        out = self.pipe.enhance_rgb(rgb_u8, keep_native_res=keep_native)
        return out, (time.perf_counter() - t_c0) * 1000.0

    def _submit_stage0(self, rgb_u8: np.ndarray, force_enhance: bool | None = None):
        t_frame_start = time.perf_counter()
        luma = compute_bt601_luma(rgb_u8)
        luma_ms = (time.perf_counter() - t_frame_start) * 1000.0
        use_enhance = (luma < self.pipe.luma_threshold) if force_enhance is None else force_enhance
        use_enhance = bool(use_enhance and self.pipe.core0_sess is not None)
        keep_native = (self.pipe.det_input_h, self.pipe.det_input_w) == (384, 512)
        orig_hw: tuple[int, int] = (int(rgb_u8.shape[0]), int(rgb_u8.shape[1]))
        fut = self._core0_exec.submit(self._run_stage0, rgb_u8, use_enhance, keep_native)
        return fut, use_enhance, luma, orig_hw, luma_ms, t_frame_start

    def process_stream(self, frames_iter):
        """Yield (dets, meta) in exact input order while overlapping Core 0(t+1) and Core 1(t)."""
        it = iter(frames_iter)
        try:
            first_rgb = next(it)
        except StopIteration:
            return

        cur_fut, cur_enh, cur_luma, cur_hw, cur_luma_ms, cur_t0 = self._submit_stage0(first_rgb)

        for next_rgb in it:
            work_rgb, cur_c0_ms = cur_fut.result()
            det_fut = self._core1_exec.submit(
                self.pipe._run_core1_on_prepared,
                work_rgb,
                cur_enh,
                cur_luma,
                cur_t0,
                cur_hw,
                cur_luma_ms,
                cur_c0_ms,
            )
            next_fut, next_enh, next_luma, next_hw, next_luma_ms, next_t0 = self._submit_stage0(next_rgb)
            dets, meta = det_fut.result()
            yield dets, meta
            cur_fut, cur_enh, cur_luma, cur_hw, cur_luma_ms, cur_t0 = (
                next_fut,
                next_enh,
                next_luma,
                next_hw,
                next_luma_ms,
                next_t0,
            )

        work_rgb, cur_c0_ms = cur_fut.result()
        yield self.pipe._run_core1_on_prepared(
            work_rgb, cur_enh, cur_luma, cur_t0, cur_hw, cur_luma_ms, cur_c0_ms
        )

    def close(self) -> None:
        self._core0_exec.shutdown(wait=True)
        self._core1_exec.shutdown(wait=True)

    def __enter__(self) -> NoctisAsyncDualC7xPipeline:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

#!/usr/bin/env python3
"""Yerli Yerinde yerel tarayıcı kontrol istasyonu (stdlib HTTP, bellek içi işleme)."""

from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
WEB_DIR = SRC_DIR / "web"
PDF_PATH = ROOT / "docs" / "altlik.pdf"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import Engine, GRID, align, compare, demo  # noqa: E402

SCENARIOS = ("ok", "missing", "extra", "swap", "wrong", "mixed")
SCENARIO_LABELS = {
    "ok": "Doğru",
    "missing": "Eksik",
    "extra": "Fazla",
    "swap": "Yer Değişimi",
    "wrong": "Yanlış",
    "mixed": "Karışık",
}
MODES = ("demo", "browser", "usb")
CELL_W = 192
CELL_H = 192
MAX_FRAME_BYTES = 4 * 1024 * 1024
MOTION_MAD_THRESHOLD = 6.5
MOTION_RATIO_THRESHOLD = 0.045
MOTION_DIFF_PIXEL = 18
CELL_MOTION_MAD_THRESHOLD = 14.0
CELL_MOTION_RATIO_THRESHOLD = 0.14
DECISION_CONFIRM_FRAMES = 2
LIVE_DECISION_STALE_SECONDS = 2.0
USB_FRAME_STALE_SECONDS = 2.0
USB_DUPLICATE_STALE_SECONDS = 1.2
USB_FROZEN_IDENTICAL_FRAMES = 15
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _clean_client_id(raw: object) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip()
    if not val or not CLIENT_ID_RE.match(val):
        return None
    return val


def _is_loopback_host(host: str) -> bool:
    if not host:
        return False
    clean = host.strip().strip("[]").lower()
    if clean == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def cell_bounds(slot_index: int) -> tuple[int, int, int, int]:
    row = slot_index // 4
    col = slot_index % 4
    return row * CELL_H, (row + 1) * CELL_H, col * CELL_W, (col + 1) * CELL_W


def encode_jpeg_data_url(bgr_img: np.ndarray | None, quality: int = 84) -> str | None:
    if bgr_img is None:
        return None
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def decode_jpeg_bgr(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise ValueError("Boş kare verisi alındı.")
    if len(raw_bytes) > MAX_FRAME_BYTES:
        raise ValueError("Kare boyutu 4 MB sınırını aşıyor.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Geçerli bir JPEG renkli kare çözülemedi.")
    return frame


def synthesize_empty_cell(cell_bgr: np.ndarray) -> np.ndarray:
    """Create a clean paper cell matching the local border illumination."""
    border = np.concatenate(
        [
            cell_bgr[:16, :, :].reshape(-1, 3),
            cell_bgr[-16:, :, :].reshape(-1, 3),
            cell_bgr[:, :16, :].reshape(-1, 3),
            cell_bgr[:, -16:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    paper = np.median(border, axis=0).astype(np.uint8)
    clean = cell_bgr.copy()
    clean[16:-16, 16:-16] = paper
    cy, cx = CELL_H // 2, CELL_W // 2
    cross = np.clip(paper.astype(np.int16) - 18, 0, 255).astype(np.uint8).tolist()
    cv2.line(clean, (cx - 5, cy), (cx + 5, cy), cross, 1)
    cv2.line(clean, (cx, cy - 5), (cx, cy + 5), cross, 1)
    return clean


class StationState:
    """Thread-safe, memory-only state for the Yerli Yerinde control station."""

    def __init__(self, backend: str = "auto", default_camera: int = 0) -> None:
        self.lock = threading.Lock()
        self.backend = backend
        self.engine = Engine(backend=backend)
        self.mode = "demo"
        self.scenario = "mixed"
        self.ref_grid: np.ndarray | None = None
        self.ref_encoded = None
        self.ref_source: str | None = None
        self.ref_captured_at: float | None = None
        self.ref_seq: int = 0
        self.ref_token: str | None = None
        self.ref_owner: str | None = None
        self._active_client_id: str | None = None
        self._last_frame_client_id: str | None = None
        self._mode_gen: int = 0
        self._max_client_seq: int | None = None
        self._client_max_seq: dict[str, int] = {}
        self._consumed_ref_tokens: list[str] = []
        self.now_grid: np.ndarray | None = None
        self.last_decision: dict | None = None
        self.status = "camera_idle"
        self.message = "Hazır."
        self.custom_edits = 0

        self.prev_gray: np.ndarray | None = None
        self.stable_frames = 0
        self.last_frame_ts: float | None = None
        self.decision_ts: float | None = None
        self._confirmed_sig: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._candidate_sig: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._candidate_streak = 0
        self.metrics: dict[str, float | None] = {
            "infer_ms": None,
            "align_ms": None,
            "total_ms": None,
            "fps": None,
            "motion_score": None,
        }

        self._usb_lock = threading.Lock()
        self._usb_stop_event = threading.Event()
        self._usb_thread: threading.Thread | None = None
        self._usb_cap = None
        self._usb_running = False
        self._usb_device = default_camera
        self._usb_latest_frame: np.ndarray | None = None
        self._usb_last_ok_ts: float | None = None
        self._usb_error: str | None = None
        self._usb_frame_seq = 0
        self._usb_consumed_seq = 0
        self._usb_prev_sig: bytes | None = None
        self._usb_identical_count = 0

        self._donor_empty: np.ndarray | None = None
        self._donor_parts: list[np.ndarray] = []

        self.load_demo_scenario("mixed")

    def _bump_mode_gen_locked(self) -> None:
        self._mode_gen += 1
        self._max_client_seq = None
        self._client_max_seq.clear()

    def _record_ref_locked(
        self, ref_token: str | None = None, ref_owner: str | None = None
    ) -> None:
        self.ref_seq += 1
        self.ref_token = ref_token
        self.ref_owner = ref_owner
        if ref_token:
            token_key = f"{ref_owner or ''}:{ref_token}"
            if token_key not in self._consumed_ref_tokens:
                self._consumed_ref_tokens.append(token_key)
                if len(self._consumed_ref_tokens) > 64:
                    self._consumed_ref_tokens = self._consumed_ref_tokens[-64:]

    def _accept_client_seq_locked(
        self,
        mode_gen: int | None,
        frame_seq: int | None,
        client_id: str | None = None,
    ) -> bool:
        if mode_gen is not None and mode_gen != self._mode_gen:
            return False
        if frame_seq is not None:
            if client_id is not None:
                prev = self._client_max_seq.get(client_id)
                if prev is not None and frame_seq < prev:
                    return False
                self._client_max_seq[client_id] = frame_seq
                if len(self._client_max_seq) > 64:
                    oldest = next(iter(self._client_max_seq))
                    if oldest != client_id:
                        self._client_max_seq.pop(oldest, None)
            else:
                if self._max_client_seq is not None and frame_seq < self._max_client_seq:
                    return False
                self._max_client_seq = frame_seq
        return True

    def _is_foreign_ref_locked(self, client_id: str | None) -> bool:
        return (
            self.mode in ("browser", "usb")
            and self.ref_encoded is not None
            and client_id is not None
            and self.ref_owner != client_id
        )

    def _reset_decision_confirm_locked(self) -> None:
        self._confirmed_sig = None
        self._candidate_sig = None
        self._candidate_streak = 0

    def _reset_motion_locked(self) -> None:
        self.prev_gray = None
        self.stable_frames = 0
        self.last_frame_ts = None
        self._reset_decision_confirm_locked()

    def _clear_decision_locked(self, status: str, message: str) -> None:
        self.last_decision = None
        self.decision_ts = None
        self.status = status
        self.message = message

    def _expire_stale_live_decision_locked(self, now_ts: float | None = None) -> bool:
        if self.mode not in ("browser", "usb"):
            return False
        if self.last_decision is None or self.decision_ts is None:
            return False
        ts = time.monotonic() if now_ts is None else now_ts
        if (ts - self.decision_ts) <= LIVE_DECISION_STALE_SECONDS:
            return False
        self._reset_motion_locked()
        self.now_grid = None
        self._clear_decision_locked(
            "stale_frame",
            "Kare akışı durduğu için önceki karar temizlendi.",
        )
        self.metrics["infer_ms"] = None
        self.metrics["fps"] = None
        return True

    def _update_fps_locked(self, now_ts: float) -> float | None:
        fps = None
        if self.last_frame_ts is not None:
            dt = now_ts - self.last_frame_ts
            if dt > 0.001:
                fps = round(1.0 / dt, 1)
        self.last_frame_ts = now_ts
        return fps

    def _snapshot_locked(
        self,
        include_ref: bool = True,
        include_now: bool = True,
        reference_captured: bool = False,
        stale_request: bool = False,
        client_id: str | None = None,
        force_no_ref: bool = False,
    ) -> dict:
        foreign_ref = self._is_foreign_ref_locked(client_id)
        hide_ref = bool(foreign_ref or force_no_ref)
        if force_no_ref:
            status = "no_reference"
            message = (
                "Bu oturum için referans alınmadı. Önceki oturumun referansı otomatik kullanılmaz; "
                "doğru dizilişi kurup 'Referans Al' düğmesine basın."
            )
            now_img = encode_jpeg_data_url(self.now_grid, quality=74) if include_now else None
            decision = None
        elif foreign_ref:
            if self.status in ("no_markers", "moving", "stale_frame", "no_reference"):
                status = self.status
                message = self.message
                now_img = encode_jpeg_data_url(self.now_grid, quality=74) if include_now else None
            elif self.mode == "browser":
                status = "camera_idle"
                message = "Tarayıcı kamerası kapalı. Başlatmak için düğmeye basın."
                now_img = None
            elif self._usb_running:
                status = "no_reference"
                message = (
                    "Bu oturum için referans alınmadı. Önceki oturumun referansı otomatik kullanılmaz; "
                    "'Referans Al' düğmesine basın."
                )
                now_img = None
            else:
                status = "camera_idle"
                message = "Kart USB kamerası kapalı. Başlatmak için düğmeye basın."
                now_img = None
            decision = None
        else:
            status = self.status
            message = self.message
            now_img = encode_jpeg_data_url(self.now_grid, quality=74) if include_now else None
            decision = self.last_decision

        return {
            "engine_name": self.engine.name,
            "backend": self.backend,
            "mode": self.mode,
            "grid": list(GRID),
            "scenario": self.scenario,
            "scenarios": [
                {"id": sid, "label": SCENARIO_LABELS[sid]} for sid in SCENARIOS
            ],
            "status": status,
            "message": message,
            "has_reference": False if hide_ref else (self.ref_encoded is not None),
            "foreign_reference": bool(foreign_ref),
            "reference_captured": bool(reference_captured),
            "ref_seq": 0 if hide_ref else self.ref_seq,
            "ref_token": None if hide_ref else self.ref_token,
            "mode_gen": self._mode_gen,
            "stale_request": bool(stale_request),
            "ref_source": None if hide_ref else self.ref_source,
            "ref_captured_at": None if hide_ref else self.ref_captured_at,
            "custom_edits": self.custom_edits,
            "decision": decision,
            "metrics": dict(self.metrics),
            "usb_active": self._usb_running,
            "usb_device": self._usb_device,
            "usb_error": self._usb_error,
            "pdf_available": PDF_PATH.is_file(),
            "ref_image": (
                None if hide_ref else (encode_jpeg_data_url(self.ref_grid) if include_ref else None)
            ),
            "now_image": now_img,
        }

    def get_state(self, client_id: str | None = None) -> dict:
        with self.lock:
            self._expire_stale_live_decision_locked()
            return self._snapshot_locked(
                include_ref=True, include_now=True, client_id=client_id
            )

    def _collect_donors_locked(self, ref_grid: np.ndarray, ref_code) -> None:
        if self._donor_empty is None:
            for idx, occ in enumerate(ref_code.occupied):
                if not occ:
                    y0, y1, x0, x1 = cell_bounds(idx)
                    self._donor_empty = ref_grid[y0:y1, x0:x1].copy()
                    break
        if self._donor_empty is None:
            try:
                _, miss_grid = demo("missing")
                miss_code = self.engine.encode(miss_grid)
                for idx, occ in enumerate(miss_code.occupied):
                    if not occ:
                        y0, y1, x0, x1 = cell_bounds(idx)
                        self._donor_empty = miss_grid[y0:y1, x0:x1].copy()
                        break
            except Exception:
                pass

        if not self._donor_parts:
            for extra_sc in ("wrong", "extra"):
                try:
                    d_ref, d_now = demo(extra_sc)
                    c_ref = self.engine.encode(d_ref)
                    c_now = self.engine.encode(d_now)
                    res = compare(c_ref, c_now)
                    for idx, cell in enumerate(res["cells"]):
                        if cell["state"] in ("wrong", "extra"):
                            y0, y1, x0, x1 = cell_bounds(idx)
                            self._donor_parts.append(d_now[y0:y1, x0:x1].copy())
                except Exception:
                    continue

    def load_demo_scenario(self, scenario: str) -> dict:
        if scenario not in SCENARIOS:
            raise ValueError("Bilinmeyen senaryo.")
        with self.lock:
            self.mode = "demo"
            self.scenario = scenario
            self.custom_edits = 0
            self._bump_mode_gen_locked()
            self._reset_motion_locked()
            try:
                ref_grid, now_grid = demo(scenario)
            except RuntimeError as exc:
                self.ref_grid = None
                self.ref_encoded = None
                self.ref_source = None
                self.ref_captured_at = None
                self.ref_token = None
                self.now_grid = None
                self._clear_decision_locked("demo_unavailable", str(exc))
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": 0.0,
                    "total_ms": None,
                    "fps": None,
                    "motion_score": 0.0,
                }
                return self._snapshot_locked()

            t0 = time.perf_counter()
            ref_encoded = self.engine.encode(ref_grid)
            t1 = time.perf_counter()
            now_encoded = self.engine.encode(now_grid)
            decision = compare(ref_encoded, now_encoded)
            t2 = time.perf_counter()

            infer_ms = round((t2 - t1) * 1000.0, 2)
            total_ms = round((t2 - t0) * 1000.0, 2)

            self.ref_grid = ref_grid.copy()
            self.ref_encoded = ref_encoded
            self.ref_source = f"Sentetik prova ({SCENARIO_LABELS[scenario]})"
            self.ref_captured_at = time.time()
            self._record_ref_locked(None)
            self.now_grid = now_grid.copy()
            self.last_decision = decision
            self.status = "ready"
            self.message = (
                "Kit referansla tamamen uyumlu."
                if decision["ok"]
                else f"{len(decision['actions'])} düzeltme adımı bulundu."
            )
            self.metrics = {
                "infer_ms": infer_ms,
                "align_ms": 0.0,
                "total_ms": total_ms,
                "fps": None,
                "motion_score": 0.0,
            }
            self._collect_donors_locked(self.ref_grid, self.ref_encoded)
            return self._snapshot_locked()

    def edit_demo_cell(
        self, action: str, slot: str, target_slot: str | None = None
    ) -> dict:
        if slot not in GRID:
            raise ValueError("Geçersiz göz koordinatı.")
        if action not in ("restore", "remove", "wrong", "extra", "swap"):
            raise ValueError("Geçersiz hücre işlemi.")

        with self.lock:
            if self.mode != "demo":
                raise ValueError("Hücre özelleştirme yalnızca sentetik prova modunda kullanılır.")
            if self.ref_grid is None or self.now_grid is None or self.ref_encoded is None:
                raise ValueError("Önce bir sentetik prova senaryosu yükleyin.")

            idx = GRID.index(slot)
            y0, y1, x0, x1 = cell_bounds(idx)
            updated = self.now_grid.copy()

            if action == "restore":
                updated[y0:y1, x0:x1] = self.ref_grid[y0:y1, x0:x1]
            elif action == "remove":
                if self._donor_empty is not None:
                    updated[y0:y1, x0:x1] = self._donor_empty
                else:
                    updated[y0:y1, x0:x1] = synthesize_empty_cell(updated[y0:y1, x0:x1])
            elif action == "wrong":
                patch = self._pick_different_part_locked(idx)
                updated[y0:y1, x0:x1] = patch
            elif action == "extra":
                patch = self._pick_occupied_patch_locked(idx)
                updated[y0:y1, x0:x1] = patch
            elif action == "swap":
                if not target_slot or target_slot not in GRID or target_slot == slot:
                    raise ValueError("Yer değiştirme için farklı bir hedef göz seçin.")
                t_idx = GRID.index(target_slot)
                ty0, ty1, tx0, tx1 = cell_bounds(t_idx)
                first = updated[y0:y1, x0:x1].copy()
                updated[y0:y1, x0:x1] = updated[ty0:ty1, tx0:tx1]
                updated[ty0:ty1, tx0:tx1] = first

            t0 = time.perf_counter()
            now_encoded = self.engine.encode(updated)
            decision = compare(self.ref_encoded, now_encoded)
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            self.now_grid = updated
            self.last_decision = decision
            self.custom_edits += 1
            self.status = "ready"
            self.message = (
                "Kit referansla tamamen uyumlu."
                if decision["ok"]
                else f"{len(decision['actions'])} düzeltme adımı bulundu."
            )
            self.metrics = {
                "infer_ms": infer_ms,
                "align_ms": 0.0,
                "total_ms": infer_ms,
                "fps": None,
                "motion_score": 0.0,
            }
            return self._snapshot_locked(include_ref=False, include_now=True)

    def _pick_different_part_locked(self, target_idx: int) -> np.ndarray:
        assert self.ref_grid is not None and self.ref_encoded is not None
        target_feat = self.ref_encoded.features[target_idx]
        best_patch = None
        best_dist = -1.0

        for i, occ in enumerate(self.ref_encoded.occupied):
            if i == target_idx or not occ:
                continue
            dist = float(1.0 - np.dot(target_feat, self.ref_encoded.features[i]))
            if dist > best_dist:
                best_dist = dist
                py0, py1, px0, px1 = cell_bounds(i)
                best_patch = self.ref_grid[py0:py1, px0:px1].copy()

        if self._donor_parts:
            donor = self._donor_parts[(target_idx + self.custom_edits) % len(self._donor_parts)]
            probe = self.ref_grid.copy()
            y0, y1, x0, x1 = cell_bounds(target_idx)
            probe[y0:y1, x0:x1] = donor
            donor_code = self.engine.encode(probe)
            donor_dist = float(1.0 - np.dot(target_feat, donor_code.features[target_idx]))
            if donor_dist > 0.25 and donor_dist >= best_dist * 0.85:
                return donor.copy()

        if best_patch is not None and best_dist > 0.25:
            return best_patch
        y0, y1, x0, x1 = cell_bounds(target_idx)
        return cv2.rotate(self.ref_grid[y0:y1, x0:x1], cv2.ROTATE_90_CLOCKWISE)

    def _pick_occupied_patch_locked(self, target_idx: int) -> np.ndarray:
        if self._donor_parts:
            return self._donor_parts[(target_idx + self.custom_edits) % len(self._donor_parts)]
        assert self.ref_grid is not None and self.ref_encoded is not None
        for i, occ in enumerate(self.ref_encoded.occupied):
            if occ:
                py0, py1, px0, px1 = cell_bounds(i)
                return self.ref_grid[py0:py1, px0:px1].copy()
        return self._pick_different_part_locked(target_idx)

    def set_mode(self, new_mode: str, client_id: str | None = None) -> dict:
        if new_mode not in MODES:
            raise ValueError("Geçersiz mod. demo, browser veya usb seçin.")
        if new_mode != "usb":
            self.stop_usb(client_id=client_id)

        if new_mode == "demo":
            return self.load_demo_scenario(self.scenario)

        with self.lock:
            self.mode = new_mode
            self._bump_mode_gen_locked()
            self._reset_motion_locked()
            self.now_grid = None
            self.ref_grid = None
            self.ref_encoded = None
            self.ref_source = None
            self.ref_captured_at = None
            self.ref_token = None
            self.ref_owner = None
            self._active_client_id = client_id
            self._last_frame_client_id = None
            self.custom_edits = 0
            idle_msg = (
                "Tarayıcı kamerası kapalı. Başlatmak için düğmeye basın."
                if new_mode == "browser"
                else "Kart USB kamerası kapalı. Başlatmak için düğmeye basın."
            )
            self._clear_decision_locked("camera_idle", idle_msg)
            self.metrics = {
                "infer_ms": None,
                "align_ms": None,
                "total_ms": None,
                "fps": None,
                "motion_score": None,
            }
            return self._snapshot_locked(client_id=client_id)

    def capture_reference(self, client_id: str | None = None) -> dict:
        with self.lock:
            if self.mode != "demo":
                stale_frame = (
                    self.last_frame_ts is None
                    or (time.monotonic() - self.last_frame_ts) > LIVE_DECISION_STALE_SECONDS
                )
                if (
                    self.status in ("moving", "no_markers", "stale_frame", "camera_idle")
                    or self.stable_frames < 2
                    or stale_frame
                ):
                    raise ValueError(
                        "Hareket varken veya kare akışı durmuşken referans alınamaz. Görüntü sabitlenince tekrar deneyin."
                    )
            if self.now_grid is None:
                raise ValueError("Referans alınacak hizalanmış bir altlık görüntüsü yok.")
            t0 = time.perf_counter()
            ref_encoded = self.engine.encode(self.now_grid)
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            self.ref_grid = self.now_grid.copy()
            self.ref_encoded = ref_encoded
            source_labels = {
                "demo": "Sentetik prova (özel referans)",
                "browser": "Tarayıcı kamerası",
                "usb": f"Kart USB kamerası ({self._usb_device})",
            }
            self.ref_source = source_labels.get(self.mode, self.mode)
            self.ref_captured_at = time.time()
            self._active_client_id = client_id
            self._record_ref_locked(None, ref_owner=client_id)
            self._reset_decision_confirm_locked()
            self.metrics["infer_ms"] = infer_ms
            if self.mode == "demo":
                decision = compare(ref_encoded, ref_encoded)
                self.last_decision = decision
                self.decision_ts = None
                self.status = "ready"
                self.message = "Referans kaydedildi. Kit referansla uyumlu."
                self.stable_frames = 2
            else:
                self._clear_decision_locked(
                    "reference_saved",
                    "Referans kaydedildi. Yeni kararlı kare bekleniyor.",
                )
            return self._snapshot_locked(
                include_ref=True, include_now=True, reference_captured=True, client_id=client_id
            )

    def stop_browser(self, client_id: str | None = None) -> dict:
        with self.lock:
            if self.mode == "browser":
                if client_id is not None:
                    self._client_max_seq.pop(client_id, None)
                if (
                    client_id is not None
                    and self._last_frame_client_id is not None
                    and client_id != self._last_frame_client_id
                ):
                    return self._snapshot_locked(
                        include_ref=False, include_now=False, client_id=client_id
                    )
                self._bump_mode_gen_locked()
                self._reset_motion_locked()
                self.now_grid = None
                self._last_frame_client_id = None
                self._clear_decision_locked(
                    "camera_idle",
                    "Tarayıcı kamerası durduruldu. Başlatmak için düğmeye basın.",
                )
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": None,
                    "total_ms": None,
                    "fps": None,
                    "motion_score": None,
                }
            return self._snapshot_locked(
                include_ref=False, include_now=False, client_id=client_id
            )

    def clear_reference(self, client_id: str | None = None) -> dict:
        with self.lock:
            self._bump_mode_gen_locked()
            self.ref_grid = None
            self.ref_encoded = None
            self.ref_source = None
            self.ref_captured_at = None
            self.ref_token = None
            self.ref_owner = None
            self._reset_decision_confirm_locked()
            self._clear_decision_locked(
                "no_reference" if self.now_grid is not None else "camera_idle",
                "Referans temizlendi. Yeni kontrol için 'Referans Al' düğmesine basın.",
            )
            return self._snapshot_locked(
                include_ref=True, include_now=False, client_id=client_id
            )

    def process_camera_frame(
        self,
        bgr_frame: np.ndarray,
        capture_ref: bool = False,
        ref_token: str | None = None,
        mode_gen: int | None = None,
        frame_seq: int | None = None,
        client_id: str | None = None,
    ) -> dict:
        t_start = time.perf_counter()
        with self.lock:
            if not self._accept_client_seq_locked(mode_gen, frame_seq, client_id=client_id):
                return self._snapshot_locked(
                    include_ref=False,
                    include_now=False,
                    reference_captured=False,
                    stale_request=True,
                    client_id=client_id,
                )
            if capture_ref and ref_token and f"{client_id or ''}:{ref_token}" in self._consumed_ref_tokens:
                capture_ref = False
            if client_id is not None and self._last_frame_client_id != client_id:
                self._reset_motion_locked()
                self._last_frame_client_id = client_id
                if self.ref_owner is None or self.ref_owner == client_id:
                    self._active_client_id = client_id
            now_ts = time.monotonic()
            prev_ts = self.last_frame_ts
            fps = self._update_fps_locked(now_ts)
            if prev_ts is not None and (now_ts - prev_ts) > LIVE_DECISION_STALE_SECONDS:
                self.stable_frames = 0
                self._reset_decision_confirm_locked()

            try:
                aligned = align(bgr_frame)
            except ValueError as exc:
                self._reset_motion_locked()
                self.now_grid = None
                self._clear_decision_locked(
                    "no_markers", f"{exc} Önceki karar temizlendi."
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": total_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": None,
                }
                return self._snapshot_locked(
                    include_ref=False, include_now=False, client_id=client_id
                )

            align_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            gray = cv2.cvtColor(
                cv2.resize(aligned, (192, 144), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            motion_score = 0.0
            is_moving = False
            if self.prev_gray is not None:
                diff = cv2.absdiff(gray, self.prev_gray)
                mad = float(diff.mean())
                changed_ratio = float((diff > MOTION_DIFF_PIXEL).mean())
                cell_diffs = diff.reshape(3, 48, 4, 48)
                cell_max_mad = float(cell_diffs.mean(axis=(1, 3)).max())
                cell_max_ratio = float((cell_diffs > MOTION_DIFF_PIXEL).mean(axis=(1, 3)).max())
                motion_score = round(max(mad, cell_max_mad), 2)
                if (
                    mad > MOTION_MAD_THRESHOLD
                    or changed_ratio > MOTION_RATIO_THRESHOLD
                    or cell_max_mad > CELL_MOTION_MAD_THRESHOLD
                    or cell_max_ratio > CELL_MOTION_RATIO_THRESHOLD
                ):
                    is_moving = True

            was_moving = self.status == "moving"
            self.prev_gray = gray
            self.now_grid = aligned

            if is_moving:
                self.stable_frames = 0
                self._reset_decision_confirm_locked()
                self._clear_decision_locked(
                    "moving",
                    (
                        "Hareket algılandı — referans almak için görüntünün sabitlenmesi bekleniyor."
                        if capture_ref
                        else "Hareket algılandı — görüntü sabitlenene kadar önceki karar temizlendi."
                    ),
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": align_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": motion_score,
                }
                return self._snapshot_locked(
                    include_ref=False,
                    include_now=True,
                    reference_captured=False,
                    client_id=client_id,
                )

            self.stable_frames += 1
            if was_moving and self.stable_frames < 2:
                self._reset_decision_confirm_locked()
                self._clear_decision_locked(
                    "moving",
                    (
                        "Görüntü sabitleniyor — referans kaydı bekleniyor."
                        if capture_ref
                        else "Görüntü sabitleniyor — önceki karar temizlendi."
                    ),
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": align_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": motion_score,
                }
                return self._snapshot_locked(
                    include_ref=False,
                    include_now=True,
                    reference_captured=False,
                    client_id=client_id,
                )

            if capture_ref:
                if self.stable_frames < 2:
                    self._reset_decision_confirm_locked()
                    self._clear_decision_locked(
                        "stabilizing",
                        "Referans kaydı için kararlı kare bekleniyor...",
                    )
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    self.metrics = {
                        "infer_ms": None,
                        "align_ms": align_ms,
                        "total_ms": total_ms,
                        "fps": fps,
                        "motion_score": motion_score,
                    }
                    return self._snapshot_locked(
                        include_ref=False, include_now=True, reference_captured=False
                    )
                t_inf = time.perf_counter()
                ref_encoded = self.engine.encode(aligned)
                infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
                self.ref_grid = aligned.copy()
                self.ref_encoded = ref_encoded
                self.ref_source = (
                    "Tarayıcı kamerası"
                    if self.mode == "browser"
                    else f"Kart USB kamerası ({self._usb_device})"
                )
                self.ref_captured_at = time.time()
                self._active_client_id = client_id
                self._record_ref_locked(ref_token, ref_owner=client_id)
                self._reset_decision_confirm_locked()
                self._clear_decision_locked(
                    "reference_saved",
                    "Referans kaydedildi. Yeni kararlı kare bekleniyor.",
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": infer_ms,
                    "align_ms": align_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": motion_score,
                }
                return self._snapshot_locked(
                    include_ref=True, include_now=True, reference_captured=True, client_id=client_id
                )

            if self.ref_encoded is None:
                self._reset_decision_confirm_locked()
                self._clear_decision_locked(
                    "no_reference",
                    "Altlık hizalandı. Doğru dizilişi kurup 'Referans Al' düğmesine basın.",
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": align_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": motion_score,
                }
                return self._snapshot_locked(include_ref=False, include_now=True, client_id=client_id)

            if self._is_foreign_ref_locked(client_id):
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": align_ms,
                    "total_ms": total_ms,
                    "fps": fps,
                    "motion_score": motion_score,
                }
                return self._snapshot_locked(
                    include_ref=False,
                    include_now=True,
                    client_id=client_id,
                    force_no_ref=True,
                )

            t_inf = time.perf_counter()
            now_encoded = self.engine.encode(aligned)
            decision = compare(self.ref_encoded, now_encoded)
            infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

            sig = (
                tuple(c["state"] for c in decision["cells"]),
                tuple(decision["actions"]),
            )
            self.metrics = {
                "infer_ms": infer_ms,
                "align_ms": align_ms,
                "total_ms": total_ms,
                "fps": fps,
                "motion_score": motion_score,
            }
            if sig == self._confirmed_sig:
                self._candidate_sig = sig
                self._candidate_streak = DECISION_CONFIRM_FRAMES
                self.last_decision = decision
                self.decision_ts = now_ts
                self.status = "ready"
                self.message = (
                    "Kit referansla tamamen uyumlu."
                    if decision["ok"]
                    else f"{len(decision['actions'])} düzeltme adımı bulundu."
                )
                return self._snapshot_locked(
                    include_ref=False, include_now=True, client_id=client_id
                )

            if sig == self._candidate_sig:
                self._candidate_streak += 1
            else:
                self._candidate_sig = sig
                self._candidate_streak = 1

            if self._candidate_streak >= DECISION_CONFIRM_FRAMES:
                self._confirmed_sig = sig
                self.last_decision = decision
                self.decision_ts = now_ts
                self.status = "ready"
                self.message = (
                    "Kit referansla tamamen uyumlu."
                    if decision["ok"]
                    else f"{len(decision['actions'])} düzeltme adımı bulundu."
                )
                return self._snapshot_locked(
                    include_ref=False, include_now=True, client_id=client_id
                )

            had_decision = self.last_decision is not None
            self._confirmed_sig = None
            if had_decision:
                self._clear_decision_locked(
                    "unstable",
                    "Karar değişiyor — kararlı doğrulama bekleniyor.",
                )
            else:
                self._clear_decision_locked(
                    "stabilizing",
                    "Yeni kararlı kare doğrulanıyor...",
                )
            return self._snapshot_locked(
                include_ref=False, include_now=True, client_id=client_id
            )

    def start_usb(
        self, device: int | None = None, client_id: str | None = None
    ) -> dict:
        self.stop_usb(client_id=client_id)
        dev = self._usb_device if device is None else int(device)
        if dev < 0 or dev > 16:
            raise ValueError("Kamera aygıt numarası 0–16 arasında olmalı.")

        cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Kart USB kamerası (aygıt {dev}) açılamadı. Kameranın bağlı olduğunu "
                "ve başka bir uygulama tarafından kullanılmadığını kontrol edin."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._usb_lock:
            self._usb_cap = cap
            self._usb_device = dev
            self._usb_latest_frame = None
            self._usb_last_ok_ts = None
            self._usb_error = None
            self._usb_frame_seq = 0
            self._usb_consumed_seq = 0
            self._usb_prev_sig = None
            self._usb_identical_count = 0
            self._usb_stop_event.clear()
            self._usb_running = True
            self._usb_thread = threading.Thread(
                target=self._usb_capture_loop, name="yerli-yerinde-usb", daemon=True
            )
            self._usb_thread.start()

        with self.lock:
            if self.mode != "usb":
                self.ref_grid = None
                self.ref_encoded = None
                self.ref_source = None
                self.ref_captured_at = None
                self.ref_token = None
                self.ref_owner = None
                self.custom_edits = 0
            self.mode = "usb"
            self._active_client_id = client_id
            self._last_frame_client_id = None
            self._bump_mode_gen_locked()
            self._reset_motion_locked()
            self.now_grid = None
            self._clear_decision_locked(
                "no_markers",
                f"Kart USB kamerası (aygıt {dev}) başlatıldı. Altlık bekleniyor.",
            )
            return self._snapshot_locked(include_ref=True, include_now=False, client_id=client_id)

    def _usb_capture_loop(self) -> None:
        while not self._usb_stop_event.is_set():
            cap = self._usb_cap
            if cap is None:
                break
            ok, frame = cap.read()
            if ok and frame is not None:
                sig = frame[::8, ::8].tobytes()
                with self._usb_lock:
                    if self._usb_prev_sig == sig:
                        self._usb_identical_count += 1
                    else:
                        self._usb_prev_sig = sig
                        self._usb_identical_count = 0
                    self._usb_frame_seq += 1
                    self._usb_latest_frame = frame
                    self._usb_last_ok_ts = time.monotonic()
                    self._usb_error = None
            else:
                with self._usb_lock:
                    self._usb_latest_frame = None
                    self._usb_error = "USB kameradan kare okunamadı."
                time.sleep(0.05)

    def stop_usb(self, client_id: str | None = None) -> dict:
        self._usb_stop_event.set()
        thread = self._usb_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        with self._usb_lock:
            if self._usb_cap is not None:
                try:
                    self._usb_cap.release()
                except Exception:
                    pass
                self._usb_cap = None
            self._usb_thread = None
            self._usb_running = False
            self._usb_latest_frame = None
            self._usb_last_ok_ts = None
            self._usb_error = None
            self._usb_frame_seq = 0
            self._usb_consumed_seq = 0
            self._usb_prev_sig = None
            self._usb_identical_count = 0

        with self.lock:
            if self.mode == "usb":
                self._bump_mode_gen_locked()
                self._reset_motion_locked()
                self.now_grid = None
                self._clear_decision_locked(
                    "camera_idle",
                    "Kart USB kamerası durduruldu. Başlatmak için düğmeye basın.",
                )
                self.metrics = {
                    "infer_ms": None,
                    "align_ms": None,
                    "total_ms": None,
                    "fps": None,
                    "motion_score": None,
                }
            return self._snapshot_locked(include_ref=False, include_now=False, client_id=client_id)

    def step_usb(
        self,
        capture_ref: bool = False,
        ref_token: str | None = None,
        mode_gen: int | None = None,
        frame_seq: int | None = None,
        client_id: str | None = None,
    ) -> dict:
        now_ts = time.monotonic()
        with self.lock:
            if not self._accept_client_seq_locked(mode_gen, frame_seq, client_id=client_id):
                return self._snapshot_locked(
                    include_ref=False,
                    include_now=False,
                    reference_captured=False,
                    stale_request=True,
                    client_id=client_id,
                )
        with self._usb_lock:
            if not self._usb_running:
                raise RuntimeError("Kart USB kamerası aktif değil.")
            err = self._usb_error
            last_ok_ts = self._usb_last_ok_ts
            seq = self._usb_frame_seq
            consumed = self._usb_consumed_seq
            identical_count = self._usb_identical_count
            has_latest = self._usb_latest_frame is not None
            stale_total = (
                last_ok_ts is not None
                and (now_ts - last_ok_ts) > USB_FRAME_STALE_SECONDS
            )
            frozen_identical = identical_count >= USB_FROZEN_IDENTICAL_FRAMES
            is_new_frame = has_latest and seq > consumed
            dup_stale = (
                (not is_new_frame)
                and last_ok_ts is not None
                and (now_ts - last_ok_ts) > USB_DUPLICATE_STALE_SECONDS
            )
            frame = None
            if not (err or stale_total or frozen_identical or dup_stale) and is_new_frame:
                self._usb_consumed_seq = seq
                frame = self._usb_latest_frame.copy()

        if err or stale_total or frozen_identical or dup_stale or not has_latest:
            with self.lock:
                self._reset_motion_locked()
                self.now_grid = None
                if err:
                    status = "no_markers"
                    reason = err
                elif frozen_identical:
                    status = "stale_frame"
                    reason = "USB kamera görüntüsü dondu (aynı kare tekrar ediyor)."
                elif stale_total or dup_stale:
                    status = "stale_frame"
                    reason = "USB kameradan yeni kare alınamıyor."
                else:
                    status = "no_markers"
                    reason = "USB kameradan ilk kare bekleniyor..."
                self._clear_decision_locked(
                    status,
                    f"{reason} Önceki karar temizlendi.",
                )
                self.metrics["infer_ms"] = None
                return self._snapshot_locked(
                    include_ref=False, include_now=False, client_id=client_id
                )

        if frame is None:
            with self.lock:
                self._expire_stale_live_decision_locked(now_ts)
                return self._snapshot_locked(include_ref=False, include_now=False, client_id=client_id)

        return self.process_camera_frame(
            frame,
            capture_ref=capture_ref,
            ref_token=ref_token,
            mode_gen=mode_gen,
            frame_seq=frame_seq,
            client_id=client_id,
        )

    def shutdown(self) -> None:
        self.stop_usb()


class YerliYerindeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], state: StationState) -> None:
        self.state = state
        super().__init__(server_address, YerliYerindeHandler)


class YerliYerindeHandler(BaseHTTPRequestHandler):
    server: YerliYerindeServer
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.settimeout(30.0)
        except OSError:
            pass

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_body(self, max_bytes: int = MAX_FRAME_BYTES) -> bytes:
        length_hdr = self.headers.get("Content-Length")
        if not length_hdr:
            return b""
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("Geçersiz Content-Length başlığı.") from exc
        if length < 0:
            raise ValueError("Geçersiz gövde uzunluğu.")
        if length > max_bytes:
            raise OverflowError("İstek gövdesi izin verilen sınırı aşıyor.")
        return self.rfile.read(length)

    def _read_json(self) -> dict:
        raw = self._read_body(max_bytes=65536)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Geçersiz JSON gövdesi.") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON nesnesi bekleniyordu.")
        return data

    def _serve_file(
        self,
        file_path: Path,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Dosya bulunamadı."}, status=HTTPStatus.NOT_FOUND)
            return
        mime = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "image/svg+xml"):
            mime = f"{mime}; charset=utf-8"
        self._send_bytes(file_path.read_bytes(), mime, extra_headers=extra_headers)

    def _parse_request_host(self) -> tuple[str | None, int]:
        host_hdr = self.headers.get("Host")
        if not host_hdr:
            return None, self.server.server_port
        parsed = urlparse("http://" + host_hdr.strip())
        if not parsed.hostname or not _is_loopback_host(parsed.hostname):
            return "", -1
        return parsed.hostname.lower(), (parsed.port or 80)

    def do_GET(self) -> None:
        req_host, req_port = self._parse_request_host()
        if req_port < 0:
            self._send_json(
                {"error": "Geçersiz Host başlığı; yalnızca yerel loopback erişimine izin verilir."},
                status=HTTPStatus.FORBIDDEN,
            )
            return

        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_file(WEB_DIR / "index.html", "text/html")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            candidate = (WEB_DIR / rel).resolve()
            try:
                candidate.relative_to(WEB_DIR.resolve())
            except ValueError:
                self._send_json({"error": "Geçersiz yol."}, status=HTTPStatus.FORBIDDEN)
                return
            self._serve_file(candidate)
            return

        if path == "/docs/altlik.pdf":
            self._serve_file(
                PDF_PATH,
                "application/pdf",
                extra_headers={"Content-Disposition": 'inline; filename="yerli-yerinde-altlik.pdf"'},
            )
            return

        if path == "/api/state":
            q = parse_qs(parsed.query)
            client_id = _clean_client_id(q.get("client_id", [None])[0])
            self._send_json(self.server.state.get_state(client_id=client_id))
            return

        self._send_json({"error": "Bilinmeyen adres."}, status=HTTPStatus.NOT_FOUND)

    def _is_valid_local_origin(
        self, raw_url: str, expected_host: str | None, expected_port: int
    ) -> bool:
        if not raw_url or raw_url.strip().lower() == "null":
            return False
        parsed = urlparse(raw_url.strip())
        if parsed.scheme != "http" or not parsed.hostname:
            return False
        if not _is_loopback_host(parsed.hostname):
            return False
        port = parsed.port or 80
        if port != expected_port:
            return False
        if expected_host is not None and parsed.hostname.lower() != expected_host:
            return False
        return True

    def _check_post_origin(self) -> bool:
        expected_host, expected_port = self._parse_request_host()
        if expected_port < 0:
            return False

        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site and sec_fetch_site.strip().lower() not in ("same-origin", "none"):
            return False

        origin = self.headers.get("Origin")
        if origin is not None:
            return self._is_valid_local_origin(origin, expected_host, expected_port)

        referer = self.headers.get("Referer")
        if referer is not None:
            return self._is_valid_local_origin(referer, expected_host, expected_port)

        return True

    def do_OPTIONS(self) -> None:
        self._send_json(
            {"error": "Farklı kaynaklı (CORS) istekler desteklenmez."},
            status=HTTPStatus.FORBIDDEN,
        )

    def _discard_rejected_post(self) -> None:
        # On Windows a close with unread data can reset TCP before the client
        # sees the 403. Discard at most one small JSON request, without parsing
        # it or extending the deadline when the sender delivers more bytes.
        try:
            remaining = int(self.headers.get("Content-Length", "0"))
            if not 0 < remaining <= 65536:
                return
            deadline = time.monotonic() + 0.1
            while remaining:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                self.connection.settimeout(timeout)
                data = self.rfile.read1(remaining)
                if not data:
                    break
                remaining -= len(data)
        except (ValueError, OSError):
            return

    def do_POST(self) -> None:
        if not self._check_post_origin():
            self.close_connection = True
            self._send_json(
                {"error": "Farklı kaynaklı (cross-origin) POST isteği reddedildi."},
                status=HTTPStatus.FORBIDDEN,
            )
            self._discard_rejected_post()
            return

        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        capture_ref = query.get("capture_ref", ["0"])[0] in ("1", "true", "yes")
        raw_token = query.get("ref_token", [None])[0]
        ref_token = str(raw_token)[:64] if raw_token else None
        raw_mode_gen = query.get("mode_gen", [None])[0]
        raw_frame_seq = query.get("frame_seq", [None])[0]
        query_client_id = _clean_client_id(query.get("client_id", [None])[0])

        try:
            mode_gen = int(raw_mode_gen) if raw_mode_gen is not None else None
            frame_seq = int(raw_frame_seq) if raw_frame_seq is not None else None
            if path == "/api/mode":
                body = self._read_json()
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(
                    self.server.state.set_mode(str(body.get("mode", "")), client_id=cid)
                )
                return

            if path == "/api/demo/scenario":
                body = self._read_json()
                self._send_json(
                    self.server.state.load_demo_scenario(str(body.get("scenario", "")))
                )
                return

            if path == "/api/demo/cell":
                body = self._read_json()
                self._send_json(
                    self.server.state.edit_demo_cell(
                        str(body.get("action", "")),
                        str(body.get("slot", "")),
                        body.get("target_slot"),
                    )
                )
                return

            if path == "/api/reference/capture":
                body = self._read_json()
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(self.server.state.capture_reference(client_id=cid))
                return

            if path == "/api/reference/clear":
                body = self._read_json()
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(self.server.state.clear_reference(client_id=cid))
                return

            if path == "/api/frame":
                raw = self._read_body(max_bytes=MAX_FRAME_BYTES)
                frame = decode_jpeg_bgr(raw)
                self._send_json(
                    self.server.state.process_camera_frame(
                        frame,
                        capture_ref=capture_ref,
                        ref_token=ref_token,
                        mode_gen=mode_gen,
                        frame_seq=frame_seq,
                        client_id=query_client_id,
                    )
                )
                return

            if path == "/api/browser/stop":
                body = self._read_json()
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(self.server.state.stop_browser(client_id=cid))
                return

            if path == "/api/usb/start":
                body = self._read_json()
                device = body.get("device")
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(self.server.state.start_usb(device=device, client_id=cid))
                return

            if path == "/api/usb/stop":
                body = self._read_json()
                cid = _clean_client_id(body.get("client_id")) or query_client_id
                self._send_json(self.server.state.stop_usb(client_id=cid))
                return

            if path == "/api/usb/step":
                self._send_json(
                    self.server.state.step_usb(
                        capture_ref=capture_ref,
                        ref_token=ref_token,
                        mode_gen=mode_gen,
                        frame_seq=frame_seq,
                        client_id=query_client_id,
                    )
                )
                return

            self._send_json({"error": "Bilinmeyen uç nokta."}, status=HTTPStatus.NOT_FOUND)
        except OverflowError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
        except Exception as exc:  # pragma: no cover
            self._send_json(
                {"error": f"Beklenmeyen sunucu hatası: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    backend: str = "auto",
    camera: int = 0,
) -> YerliYerindeServer:
    if not _is_loopback_host(host):
        raise ValueError(
            "Sunucu yalnızca yerel loopback (127.0.0.1 / ::1 / localhost) adresine bağlanabilir."
        )
    state = StationState(backend=backend, default_camera=camera)
    return YerliYerindeServer((host, port), state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yerli Yerinde yerel tarayıcı kontrol istasyonu"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek adres (varsayılan: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP portu (varsayılan: 8080)")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "opencv", "cpu", "tidl"),
        help="Çıkarım motoru seçimi (varsayılan: auto)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Varsayılan kart USB kamera aygıtı")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host, port=args.port, backend=args.backend, camera=args.camera
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        f"Yerli Yerinde kontrol istasyonu hazır: http://{actual_host}:{actual_port} "
        f"(motor: {server.state.engine.name})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nYerli Yerinde durduruluyor...", flush=True)
    finally:
        server.state.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

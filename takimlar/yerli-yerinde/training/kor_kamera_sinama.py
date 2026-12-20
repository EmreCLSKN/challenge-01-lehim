#!/usr/bin/env python3
"""Bagimsiz kor sentetik kamera sinamasi (A4 PDF + ArUco + perspektif + JPEG, CPU vs TI SDK INT16)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

MASTER_SEED = 20260719
NEG_SEED = 20260799
PPM = 4.0  # 4 px/mm -> A4 297x210 mm = 1188x840 px
MAT_W = 1188
MAT_H = 840
CELL_PX = 220  # 55 mm * 4 px/mm
CELL_ORIGIN_MM = (38.5, 22.5)
CELL_PITCH_MM = 55.0

SCENARIO_PLAN: tuple[tuple[str, int], ...] = (
    ("dogru", 80),
    ("eksik", 26),
    ("fazla", 26),
    ("yanlis", 28),
    ("ikili_degisim", 28),
    ("uclu_degisim", 26),
    ("karisik", 26),
)

NEG_PLAN: tuple[tuple[str, int], ...] = (
    ("gizli_kose", 6),
    ("sinir_tasma", 6),
    ("uzak_kucuk", 6),
    ("karanlik", 6),
)

FAMILIES = (
    "kablo_bagi",
    "conta",
    "klips",
    "plaket",
    "pim",
    "konnektor",
    "sigorta",
    "klemens",
)

# Curated high-contrast workshop BGR palette (independent of training/bench)
PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (44, 52, 198),   # kirmizi
    (36, 128, 228),  # turuncu
    (42, 194, 226),  # sari
    (68, 152, 54),   # yesil
    (168, 156, 38),  # camgobegi
    (194, 114, 42),  # mavi
    (138, 66, 46),   # lacivert
    (156, 62, 142),  # mor
    (74, 78, 86),    # koyu gri
    (72, 116, 178),  # bakir
)

RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1280, 720),
    (1920, 1080),
)


@dataclass(frozen=True)
class PartSpec:
    part_id: int
    family: int
    color_idx: int
    variant: int
    base_angle: float
    scale: float


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_mat_image(repo_root: Path, mat_png: Path | None) -> tuple[np.ndarray, str]:
    if mat_png is not None and mat_png.is_file():
        raw = np.frombuffer(mat_png.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (MAT_H, MAT_W):
            raise RuntimeError(f"Gecersiz altlik PNG boyutu: {None if img is None else img.shape}")
        return img, sha256_file(mat_png)

    pdf_path = repo_root / "docs" / "altlik.pdf"
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Altlik PDF bulunamadi: {pdf_path}")

    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(str(pdf_path))
        scale = (PPM * 25.4) / 72.0
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()
        if img.shape[:2] != (MAT_H, MAT_W):
            img = cv2.resize(img, (MAT_W, MAT_H), interpolation=cv2.INTER_AREA)
        return img, sha256_file(pdf_path)
    except ImportError:
        pass

    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        win_ppm = Path("/mnt/c/Program Files/poppler-25.11.0/Library/bin/pdftoppm.EXE")
        if win_ppm.is_file():
            pdftoppm = str(win_ppm)
    if pdftoppm is None:
        raise RuntimeError("Altlik PDF icin pymupdf, pdftoppm veya --mat-png gerekli.")

    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "mat"
        subprocess.run(
            [pdftoppm, "-png", "-r", "102", "-singlefile", str(pdf_path), str(prefix)],
            check=True,
            capture_output=True,
        )
        out_png = Path(str(prefix) + ".png")
        raw = np.frombuffer(out_png.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("pdftoppm cikti PNG okunamadi.")
        if img.shape[:2] != (MAT_H, MAT_W):
            img = cv2.resize(img, (MAT_W, MAT_H), interpolation=cv2.INTER_AREA)
        return img, sha256_file(pdf_path)


def _tone(bgr: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(round(c * factor), 8, 248)) for c in bgr)


def render_part_tile(
    part: PartSpec,
    dx_px: float,
    dy_px: float,
    d_angle: float,
    light_dir: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Render one original workshop object onto a 220x220 canvas (BGR, float32 alpha)."""
    s = CELL_PX
    c = s // 2
    img = np.zeros((s, s, 3), dtype=np.uint8)
    mask = np.zeros((s, s), dtype=np.uint8)
    col = PALETTE_BGR[part.color_idx]
    metal = (178, 182, 188)
    brass = (78, 168, 206)
    dark = _tone(col, 0.48)
    hi = _tone(col, 1.32)
    fam = part.family
    var = part.variant

    def fill_rect(x1: int, y1: int, x2: int, y2: int, bgr: tuple[int, int, int], mval: int = 255) -> None:
        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, -1, cv2.LINE_AA)
        cv2.rectangle(mask, (x1, y1), (x2, y2), mval, -1, cv2.LINE_AA)

    def fill_circ(x: int, y: int, r: int, bgr: tuple[int, int, int], mval: int = 255) -> None:
        cv2.circle(img, (x, y), r, bgr, -1, cv2.LINE_AA)
        cv2.circle(mask, (x, y), r, mval, -1, cv2.LINE_AA)

    if fam == 0:  # kablo_bagi (renkli kablo bagi halkasi + kilit basi + disli kuyruk)
        rx = 52 if var % 2 == 0 else 46
        ry = 34 if var % 2 == 0 else 42
        cv2.ellipse(img, (c - 6, c), (rx, ry), 0, 0, 360, dark, 13, cv2.LINE_AA)
        cv2.ellipse(img, (c - 6, c), (rx, ry), 0, 0, 360, col, 9, cv2.LINE_AA)
        cv2.ellipse(mask, (c - 6, c), (rx, ry), 0, 0, 360, 255, 13, cv2.LINE_AA)
        # Locking head + ribbed tail stub
        hx = c - 6 + rx
        fill_rect(hx - 11, c - 13, hx + 11, c + 13, dark)
        fill_rect(hx - 9, c - 10, hx + 9, c + 10, hi)
        fill_rect(hx + 9, c - 5, min(s - 34, hx + 28), c + 5, col)
        for tx in range(hx + 12, min(s - 36, hx + 27), 4):
            cv2.line(img, (tx, c - 4), (tx, c + 4), dark, 1, cv2.LINE_AA)

    elif fam == 1:  # conta (flansli kaucuk/bakir conta + kulakciklar)
        n_ears = 2 if var % 2 == 0 else 3
        for k in range(n_ears):
            ang = k * (math.tau / n_ears)
            ex = int(round(c + math.cos(ang) * 44))
            ey = int(round(c + math.sin(ang) * 44))
            fill_circ(ex, ey, 16, dark)
            fill_circ(ex, ey, 13, col)
            fill_circ(ex, ey, 6, (0, 0, 0), mval=0)
        fill_circ(c, c, 44, dark)
        fill_circ(c, c, 41, col)
        cv2.circle(img, (c, c), 33, hi, 3, cv2.LINE_AA)
        fill_circ(c, c, 24, dark)
        fill_circ(c, c, 21, (0, 0, 0), mval=0)

    elif fam == 2:  # klips (yayli klips govdesi + ikiz metal tel kulplar)
        # Twin metallic wire handles on left
        for oy in (-14, 14):
            cv2.ellipse(img, (c - 32, c + oy), (22, 11), 0, 0, 360, (115, 120, 126), 6, cv2.LINE_AA)
            cv2.ellipse(img, (c - 32, c + oy), (22, 11), 0, 0, 360, metal, 3, cv2.LINE_AA)
            cv2.ellipse(mask, (c - 32, c + oy), (22, 11), 0, 0, 360, 255, 6, cv2.LINE_AA)
        pts = np.array(
            [[c - 18, c - 26], [c + 44, c - 36], [c + 50, c], [c + 44, c + 36], [c - 18, c + 26]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], dark, cv2.LINE_AA)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        pts_in = np.array(
            [[c - 13, c - 22], [c + 40, c - 31], [c + 45, c], [c + 40, c + 31], [c - 13, c + 22]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts_in], col, cv2.LINE_AA)
        cv2.line(img, (c - 8, c - 18), (c + 34, c - 24), hi, 3, cv2.LINE_AA)
        fill_circ(c + 24, c, 7, metal)

    elif fam == 3:  # plaket (pahli baskili plaket + kose percinleri + seritler)
        w = 50 if var % 2 == 0 else 44
        h = 34 if var % 2 == 0 else 42
        ch = 10
        pts = np.array(
            [
                [c - w + ch, c - h], [c + w - ch, c - h],
                [c + w, c - h + ch], [c + w, c + h - ch],
                [c + w - ch, c + h], [c - w + ch, c + h],
                [c - w, c + h - ch], [c - w, c - h + ch],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], dark, cv2.LINE_AA)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        pts_in = np.rint(c + (pts - c) * 0.92).astype(np.int32)
        cv2.fillPoly(img, [pts_in], col, cv2.LINE_AA)
        # Silkscreen diagonal warning/code bars
        for bx in range(-28, 30, 14):
            cv2.line(img, (c + bx - 8, c - h + 12), (c + bx + 8, c + h - 12), (235, 238, 240), 3, cv2.LINE_AA)
        # Center dark label patch + 4 corner rivets
        fill_rect(c - 18, c - 11, c + 18, c + 11, _tone(col, 0.35))
        fill_rect(c - 12, c - 3, c + 12, c + 3, brass)
        for rx in (c - w + 11, c + w - 11):
            for ry in (c - h + 11, c + h - 11):
                fill_circ(rx, ry, 4, metal)

    elif fam == 4:  # pim (baslikli yivli pim + renkli tanimlama halkasi)
        # Flanged head on left
        fill_rect(c - 54, c - 26, c - 34, c + 26, (105, 110, 118))
        fill_rect(c - 51, c - 23, c - 37, c + 23, metal)
        # Main cylindrical shaft
        fill_rect(c - 34, c - 13, c + 44, c + 13, (118, 124, 132))
        fill_rect(c - 34, c - 9, c + 44, c + 6, metal)
        fill_rect(c - 34, c - 5, c + 44, c - 1, (225, 228, 232))
        # Chamfered tip on right
        tip = np.array([[c + 44, c - 13], [c + 56, c - 6], [c + 56, c + 6], [c + 44, c + 13]], dtype=np.int32)
        cv2.fillPoly(img, [tip], metal, cv2.LINE_AA)
        cv2.fillPoly(mask, [tip], 255, cv2.LINE_AA)
        # Colored ID collar + retaining circlip groove
        fill_rect(c - 16, c - 17, c + 14, c + 17, dark)
        fill_rect(c - 13, c - 14, c + 11, c + 14, col)
        fill_rect(c + 26, c - 13, c + 32, c + 13, (52, 56, 62))

    elif fam == 5:  # konnektor (cok pinli renkli konnektor + mandal + metal pinler)
        # Side latch wings
        fill_rect(c - 44, c - 16, c + 44, c + 16, dark)
        fill_rect(c - 42, c - 13, c + 42, c + 13, col)
        # Stepped housing body
        fill_rect(c - 36, c - 32, c + 36, c + 24, dark)
        fill_rect(c - 33, c - 29, c + 33, c + 21, col)
        # Keyed release tab on top
        fill_rect(c - 14, c - 44, c + 14, c - 26, hi)
        # Pin cavity + metallic contact pins along bottom
        fill_rect(c - 28, c + 18, c + 28, c + 44, (62, 66, 72))
        n_pins = 4 if var % 2 == 0 else 5
        for px in np.linspace(c - 20, c + 20, n_pins):
            ix = int(round(px))
            fill_rect(ix - 3, c + 22, ix + 3, c + 42, brass)
        # Polarity ribs
        for rx in (-20, 0, 20):
            fill_rect(c + rx - 3, c - 20, c + rx + 3, c + 8, hi)

    elif fam == 6:  # sigorta (bicakli oto sigortasi + pencere + iki metal bicak)
        # Dual metal blades at bottom
        for bx in (c - 18, c + 18):
            fill_rect(bx - 8, c + 14, bx + 8, c + 50, (132, 138, 146))
            fill_rect(bx - 5, c + 16, bx + 5, c + 47, metal)
        # T-shaped top housing
        fill_rect(c - 44, c - 42, c + 44, c - 18, dark)
        fill_rect(c - 41, c - 39, c + 41, c - 21, hi)
        fill_rect(c - 34, c - 22, c + 34, c + 18, dark)
        fill_rect(c - 31, c - 19, c + 31, c + 15, col)
        # Inner fusible S-link window
        fill_rect(c - 18, c - 12, c + 18, c + 8, _tone(col, 1.45))
        s_pts = np.array(
            [[c - 14, c + 4], [c - 6, c - 8], [c + 6, c + 4], [c + 14, c - 8]], dtype=np.int32
        )
        cv2.polylines(img, [s_pts], False, (65, 68, 74), 3, cv2.LINE_AA)

    else:  # klemens (2 veya 3 yollu vidali klemens blogu)
        ways = 2 if var % 2 == 0 else 3
        half_w = 34 if ways == 2 else 48
        fill_rect(c - half_w, c - 32, c + half_w, c + 32, dark)
        fill_rect(c - half_w + 3, c - 29, c + half_w - 3, c + 29, col)
        # Side dovetail tongue
        fill_rect(c + half_w - 1, c - 12, c + half_w + 8, c + 12, dark)
        xs = np.linspace(c - half_w + 17, c + half_w - 17, ways)
        for idx_w, px in enumerate(xs):
            ix = int(round(px))
            fill_circ(ix, c - 9, 11, (48, 52, 58))
            fill_circ(ix, c - 9, 8, brass)
            ang = 0.4 + idx_w * 0.9
            dx = int(round(math.cos(ang) * 6))
            dy = int(round(math.sin(ang) * 6))
            cv2.line(img, (ix - dx, c - 9 - dy), (ix + dx, c - 9 + dy), (52, 48, 42), 2, cv2.LINE_AA)
            fill_rect(ix - 8, c + 10, ix + 8, c + 23, (44, 48, 54))

    # Apply subtle 3D directional shading across object
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    nx = (xx - c) / (s * 0.5)
    ny = (yy - c) / (s * 0.5)
    shade = 1.0 + 0.14 * (nx * light_dir[0] + ny * light_dir[1])
    img_f = np.clip(img.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)

    # Rotate & shift part safely within cell
    rot = cv2.getRotationMatrix2D((c, c), part.base_angle + d_angle, part.scale)
    rot[0, 2] += dx_px
    rot[1, 2] += dy_px
    warped_bgr = cv2.warpAffine(img_f, rot, (s, s), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    warped_mask = cv2.warpAffine(mask, rot, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)

    # Keep unprinted white cell border strictly clear (margin 18 px = 4.5 mm around cell)
    margin = 18
    warped_mask[:margin, :] = 0
    warped_mask[-margin:, :] = 0
    warped_mask[:, :margin] = 0
    warped_mask[:, -margin:] = 0
    alpha = warped_mask.astype(np.float32) / 255.0
    return warped_bgr, alpha


def composite_kit_on_mat(
    base_mat: np.ndarray,
    parts: list[PartSpec | None],
    jitters: list[tuple[float, float, float]],
    light_dir: tuple[float, float],
    shadow_strength: float,
) -> np.ndarray:
    canvas = base_mat.astype(np.float32)
    sh_dx = int(round(-light_dir[0] * 6.5))
    sh_dy = int(round(-light_dir[1] * 6.5))
    for slot_idx, part in enumerate(parts):
        if part is None:
            continue
        row, col = divmod(slot_idx, 4)
        x0 = int(round((CELL_ORIGIN_MM[0] + col * CELL_PITCH_MM) * PPM))
        y0 = int(round((CELL_ORIGIN_MM[1] + row * CELL_PITCH_MM) * PPM))
        dx_px, dy_px, d_angle = jitters[slot_idx]
        obj_bgr, alpha = render_part_tile(part, dx_px, dy_px, d_angle, light_dir)

        # Cast soft directional shadow onto paper
        m_shift = np.float32([[1.0, 0.0, sh_dx], [0.0, 1.0, sh_dy]])
        shadow = cv2.warpAffine(alpha, m_shift, (CELL_PX, CELL_PX), borderValue=0.0)
        shadow = cv2.GaussianBlur(shadow, (11, 11), 3.0)
        # Keep shadow out of outer 14px margin so cell border stays crisp
        shadow[:14, :] = 0.0
        shadow[-14:, :] = 0.0
        shadow[:, :14] = 0.0
        shadow[:, -14:] = 0.0

        roi = canvas[y0 : y0 + CELL_PX, x0 : x0 + CELL_PX]
        roi *= 1.0 - (shadow * shadow_strength)[:, :, None]
        roi[:] = roi * (1.0 - alpha[:, :, None]) + obj_bgr.astype(np.float32) * alpha[:, :, None]
    return np.clip(canvas, 0, 255).astype(np.uint8)


def make_workbench_bg(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    if rng.integers(0, 2) == 0:
        base = np.array([rng.uniform(76, 112), rng.uniform(96, 134), rng.uniform(118, 162)], dtype=np.float32)
    else:
        g = rng.uniform(62, 118)
        base = np.array([g + rng.uniform(-6, 6), g + rng.uniform(-4, 4), g + rng.uniform(-6, 6)], dtype=np.float32)
    bg = np.broadcast_to(base, (h, w, 3)).copy()
    # Subtle wood/mat directional grain
    grain = rng.normal(0.0, 4.5, (h // 4, w // 4, 1)).astype(np.float32)
    grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    return np.clip(bg + grain, 20, 225).astype(np.uint8)


def project_mat_to_camera(
    mat_bgr: np.ndarray,
    frame_size: tuple[int, int],
    rng: np.random.Generator,
    fill_override: float | None = None,
    darken_override: float | None = None,
) -> tuple[np.ndarray, bytes]:
    fw, fh = frame_size
    bg = make_workbench_bg(fw, fh, rng)

    pitch = math.radians(float(rng.uniform(-9.0, 9.0)))
    yaw = math.radians(float(rng.uniform(-9.0, 9.0)))
    roll = math.radians(float(rng.uniform(-4.5, 4.5)))
    fill = float(rng.uniform(0.68, 0.80)) if fill_override is None else float(fill_override)

    rx = np.array(
        [[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]],
        dtype=np.float64,
    )
    rz = np.array(
        [[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    rot = rz @ ry @ rx

    focal = 1.65 * fh
    dist = focal * (MAT_H / (fill * fh))
    cx = fw * (0.5 + float(rng.uniform(-0.035, 0.035)))
    cy = fh * (0.5 + float(rng.uniform(-0.035, 0.035)))

    src = np.array([[0, 0], [MAT_W, 0], [MAT_W, MAT_H], [0, MAT_H]], dtype=np.float32)
    corners_3d = np.array(
        [
            [-MAT_W / 2, -MAT_H / 2, 0.0],
            [MAT_W / 2, -MAT_H / 2, 0.0],
            [MAT_W / 2, MAT_H / 2, 0.0],
            [-MAT_W / 2, MAT_H / 2, 0.0],
        ],
        dtype=np.float64,
    )
    pts_rot = corners_3d @ rot.T
    pts_rot[:, 2] += dist
    dst = np.stack(
        [cx + focal * pts_rot[:, 0] / pts_rot[:, 2], cy + focal * pts_rot[:, 1] / pts_rot[:, 2]],
        axis=1,
    ).astype(np.float32)

    homog = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(mat_bgr, homog, (fw, fh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((MAT_H, MAT_W), 255, dtype=np.uint8),
        homog,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderValue=0,
    ).astype(np.float32) / 255.0
    frame = bg.astype(np.float32) * (1.0 - mask[:, :, None]) + warped.astype(np.float32) * mask[:, :, None]

    # Independent illumination: gain, color temperature, directional ramp, subtle vignette
    gain = float(rng.uniform(0.84, 1.08)) if darken_override is None else float(darken_override)
    tint = np.array([rng.uniform(0.94, 1.06), 1.0, rng.uniform(0.94, 1.06)], dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, fw, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, fh, dtype=np.float32)[:, None]
    ramp = 1.0 + float(rng.uniform(-0.11, 0.11)) * gx + float(rng.uniform(-0.11, 0.11)) * gy
    vig = 1.0 - 0.06 * (gx * gx + gy * gy) * 0.5
    frame = frame * (gain * ramp * vig)[:, :, None] * tint[None, None, :]

    # Optical defocus + sensor noise + JPEG encode/decode
    sigma_blur = float(rng.uniform(0.30, 0.75))
    frame = cv2.GaussianBlur(np.clip(frame, 0, 255).astype(np.uint8), (3, 3), sigma_blur).astype(np.float32)
    noise_sigma = float(rng.uniform(1.5, 3.8))
    frame = np.clip(frame + rng.normal(0.0, noise_sigma, frame.shape).astype(np.float32), 0, 255).astype(np.uint8)

    quality = int(rng.integers(74, 93))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG kodlama basarisiz.")
    jpg_bytes = buf.tobytes()
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG cozme basarisiz.")
    return decoded, jpg_bytes


def build_kit_and_fault(
    scenario: str, rng: np.random.Generator
) -> tuple[list[PartSpec | None], list[PartSpec | None], list[int]]:
    """Build deterministic reference kit and scenario-modified kit + 12 ground-truth labels."""
    n_occ = int(rng.integers(9, 11))  # 9 or 10 occupied, 2 or 3 empty
    occ_slots = sorted(rng.choice(12, size=n_occ, replace=False).tolist())
    empty_slots = [i for i in range(12) if i not in occ_slots]

    # Assign unique (family, color) combinations, prioritizing distinct families first
    fam_order = rng.permutation(len(FAMILIES)).tolist()
    col_order = rng.permutation(len(PALETTE_BGR)).tolist()
    used_pairs: set[tuple[int, int]] = set()
    used_fams: list[int] = []
    next_pid = 1

    def make_part(forbid_fams: set[int] | None = None, forbid_cols: set[int] | None = None) -> PartSpec:
        nonlocal next_pid
        forbid_fams = forbid_fams or set()
        forbid_cols = forbid_cols or set()
        # Try unused (family, color) avoiding forbidden ones
        for f in rng.permutation(len(FAMILIES)).tolist():
            if f in forbid_fams:
                continue
            for c in rng.permutation(len(PALETTE_BGR)).tolist():
                if c in forbid_cols or (f, c) in used_pairs:
                    continue
                used_pairs.add((f, c))
                pid = next_pid
                next_pid += 1
                return PartSpec(
                    part_id=pid,
                    family=f,
                    color_idx=c,
                    variant=int(rng.integers(0, 4)),
                    base_angle=float(rng.uniform(-180.0, 180.0)),
                    scale=float(rng.uniform(0.84, 0.96)),
                )
        raise RuntimeError("Benzersiz parca uretilemedi.")

    ref_parts: list[PartSpec | None] = [None] * 12
    for idx_k, slot in enumerate(occ_slots):
        if idx_k < len(FAMILIES):
            f = fam_order[idx_k]
            c = col_order[idx_k % len(col_order)]
            used_pairs.add((f, c))
            used_fams.append(f)
            ref_parts[slot] = PartSpec(
                part_id=next_pid,
                family=f,
                color_idx=c,
                variant=int(rng.integers(0, 4)),
                base_angle=float(rng.uniform(-180.0, 180.0)),
                scale=float(rng.uniform(0.84, 0.96)),
            )
            next_pid += 1
        else:
            ref_parts[slot] = make_part()

    now_parts: list[PartSpec | None] = list(ref_parts)
    if scenario == "dogru":
        pass
    elif scenario == "eksik":
        k = int(rng.integers(1, 3))
        for s in rng.choice(occ_slots, size=k, replace=False).tolist():
            now_parts[s] = None
    elif scenario == "fazla":
        k = min(len(empty_slots), int(rng.integers(1, 3)))
        for s in rng.choice(empty_slots, size=k, replace=False).tolist():
            now_parts[s] = make_part()
    elif scenario == "yanlis":
        k = int(rng.integers(1, 3))
        for s in rng.choice(occ_slots, size=k, replace=False).tolist():
            orig = ref_parts[s]
            assert orig is not None
            now_parts[s] = make_part(forbid_fams={orig.family}, forbid_cols={orig.color_idx})
    elif scenario == "ikili_degisim":
        a, b = rng.choice(occ_slots, size=2, replace=False).tolist()
        now_parts[a], now_parts[b] = now_parts[b], now_parts[a]
    elif scenario == "uclu_degisim":
        a, b, c = rng.choice(occ_slots, size=3, replace=False).tolist()
        now_parts[a], now_parts[b], now_parts[c] = ref_parts[c], ref_parts[a], ref_parts[b]
    elif scenario == "karisik":
        mode = int(rng.integers(0, 2))
        if mode == 0:
            # Missing + extra + wrong on disjoint slots
            m_slot, w_slot = rng.choice(occ_slots, size=2, replace=False).tolist()
            e_slot = int(rng.choice(empty_slots))
            now_parts[m_slot] = None
            orig_w = ref_parts[w_slot]
            assert orig_w is not None
            now_parts[w_slot] = make_part(forbid_fams={orig_w.family}, forbid_cols={orig_w.color_idx})
            now_parts[e_slot] = make_part()
        else:
            # Swap2 + missing (or relocation if empty slot used)
            a, b, m_slot = rng.choice(occ_slots, size=3, replace=False).tolist()
            now_parts[a], now_parts[b] = now_parts[b], now_parts[a]
            if int(rng.integers(0, 2)) == 0:
                now_parts[m_slot] = None
            else:
                e_slot = int(rng.choice(empty_slots))
                now_parts[e_slot] = now_parts[m_slot]
                now_parts[m_slot] = None
    else:
        raise ValueError(f"Bilinmeyen senaryo: {scenario}")

    truth = []
    for r, n in zip(ref_parts, now_parts):
        if r is None and n is None:
            truth.append(0)
        elif r is not None and n is None:
            truth.append(1)  # missing
        elif r is None and n is not None:
            truth.append(2)  # extra
        elif r is not None and n is not None and r.part_id == n.part_id:
            truth.append(0)  # ok
        else:
            truth.append(3)  # wrong / swapped
    return ref_parts, now_parts, truth


RE_SWAP = re.compile(r"^([A-C][1-4]) ile ([A-C][1-4]) parçalarının yerini değiştirin\.$")
RE_MOVE = re.compile(r"^([A-C][1-4]) parçasını ([A-C][1-4]) gözüne taşıyın\.$")
RE_ADD = re.compile(r"^([A-C][1-4]) gözüne eksik parçayı ekleyin\.$")
RE_REM = re.compile(r"^([A-C][1-4]) gözündeki fazla parçayı çıkarın\.$")
RE_CMP = re.compile(r"^([A-C][1-4]) parçasını referansla karşılaştırın\.$")


def evaluate_actions(
    ref_parts: list[PartSpec | None],
    now_parts: list[PartSpec | None],
    actions: list[str],
    grid: tuple[str, ...],
) -> dict:
    """Simulate core.compare() Turkish actions on ground-truth part IDs."""
    ref_ids = [None if p is None else p.part_id for p in ref_parts]
    sim = [None if p is None else p.part_id for p in now_parts]
    slot_to_idx = {name: i for i, name in enumerate(grid)}

    wrong_individual = 0
    for act in actions:
        m = RE_SWAP.match(act)
        if m:
            ia, ib = slot_to_idx[m.group(1)], slot_to_idx[m.group(2)]
            if sim[ia] is None or sim[ib] is None or sim[ia] == ref_ids[ia] or sim[ib] == ref_ids[ib]:
                wrong_individual += 1
            else:
                # Valid swap must place at least one part into its reference slot
                if not (sim[ib] == ref_ids[ia] or sim[ia] == ref_ids[ib]):
                    wrong_individual += 1
                sim[ia], sim[ib] = sim[ib], sim[ia]
            continue

        m = RE_MOVE.match(act)
        if m:
            src_i, dst_i = slot_to_idx[m.group(1)], slot_to_idx[m.group(2)]
            if sim[src_i] is None or sim[dst_i] is not None or sim[src_i] != ref_ids[dst_i]:
                wrong_individual += 1
            else:
                sim[dst_i] = sim[src_i]
                sim[src_i] = None
            continue

        m = RE_ADD.match(act)
        if m:
            ia = slot_to_idx[m.group(1)]
            if sim[ia] is not None or ref_ids[ia] is None:
                wrong_individual += 1
            else:
                sim[ia] = ref_ids[ia]
            continue

        m = RE_REM.match(act)
        if m:
            ia = slot_to_idx[m.group(1)]
            if sim[ia] is None or ref_ids[ia] is not None:
                wrong_individual += 1
            else:
                sim[ia] = None
            continue

        m = RE_CMP.match(act)
        if m:
            ia = slot_to_idx[m.group(1)]
            if sim[ia] is None or ref_ids[ia] is None or sim[ia] == ref_ids[ia]:
                wrong_individual += 1
            else:
                sim[ia] = ref_ids[ia]
            continue

        wrong_individual += 1

    resolved = sim == ref_ids
    pair_ok = (wrong_individual == 0) and resolved
    return {
        "total_actions": len(actions),
        "wrong_individual_actions": wrong_individual,
        "resolved_to_ref": resolved,
        "pair_action_correct": pair_ok,
    }


def compute_metrics(truth_rows: list[list[int]], pred_rows: list[list[int]], states: tuple[str, ...]) -> dict:
    if not truth_rows:
        return {"kabul_edilen_cift": 0}
    t = np.array(truth_rows, dtype=int)
    p = np.array(pred_rows, dtype=int)
    cm = np.bincount((4 * t + p).ravel(), minlength=16).reshape(4, 4)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    bad = t.any(axis=1)
    alarm = p.any(axis=1)
    exact_count = int((t == p).all(axis=1).sum())
    return {
        "kabul_edilen_cift": int(len(truth_rows)),
        "hata_makro_f1": float(f1[1:].mean()),
        **{f"f1_{k}": float(v) for k, v in zip(states, f1)},
        "goz_dogruluk": float((t == p).mean()),
        "tam_eslesme_sayisi": exact_count,
        "tam_eslesme_orani": float(exact_count / len(truth_rows)),
        "hatali_kit": int(bad.sum()),
        "kacan_kit": int((bad & ~alarm).sum()),
        "dogru_kit": int((~bad).sum()),
        "yanlis_alarm": int((~bad & alarm).sum()),
        "karisiklik_matrisi": cm.tolist(),
    }


def run_backend(repo_root: Path, mat_png: Path | None, backend: str, out_path: Path) -> None:
    sys.path.insert(0, str(repo_root / "src"))
    import core  # noqa: E402

    base_mat, mat_sha = load_mat_image(repo_root, mat_png)
    engine = core.Engine(backend=backend)
    for _ in range(3):
        engine.encode(np.full((288, 384, 3), 230, dtype=np.uint8))

    jpeg_hasher = hashlib.sha256()
    pair_records = []
    timings_ms = []

    pair_idx = 0
    for scenario, count in SCENARIO_PLAN:
        for _ in range(count):
            rng = np.random.default_rng(MASTER_SEED + pair_idx * 9973)
            res_size = RESOLUTIONS[pair_idx % 2]
            ref_parts, now_parts, truth = build_kit_and_fault(scenario, rng)

            # Reference photo
            ang_l1 = float(rng.uniform(0.0, math.tau))
            ld1 = (math.cos(ang_l1), math.sin(ang_l1))
            j_ref = [(float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-4.0, 4.0)), 0.0) for _ in range(12)]
            mat_ref = composite_kit_on_mat(base_mat, ref_parts, j_ref, ld1, float(rng.uniform(0.20, 0.34)))
            cam_ref, jpg_ref = project_mat_to_camera(mat_ref, res_size, rng)

            # Current photo (independent lighting, camera pose, small physical jitter)
            ang_l2 = float(rng.uniform(0.0, math.tau))
            ld2 = (math.cos(ang_l2), math.sin(ang_l2))
            j_now = []
            for s_i in range(12):
                moved = (ref_parts[s_i] is None) != (now_parts[s_i] is None) or (
                    ref_parts[s_i] is not None
                    and now_parts[s_i] is not None
                    and ref_parts[s_i].part_id != now_parts[s_i].part_id
                )
                lim_xy = 8.0 if moved else 6.4  # +-2.0 mm vs +-1.6 mm
                lim_ang = 12.0 if moved else 8.0
                j_now.append(
                    (
                        j_ref[s_i][0] + float(rng.uniform(-lim_xy, lim_xy)) * (0.5 if not moved else 1.0),
                        j_ref[s_i][1] + float(rng.uniform(-lim_xy, lim_xy)) * (0.5 if not moved else 1.0),
                        float(rng.uniform(-lim_ang, lim_ang)),
                    )
                )
            mat_now = composite_kit_on_mat(base_mat, now_parts, j_now, ld2, float(rng.uniform(0.20, 0.34)))
            cam_now, jpg_now = project_mat_to_camera(mat_now, res_size, rng)

            jpeg_hasher.update(jpg_ref)
            jpeg_hasher.update(jpg_now)

            rec = {
                "id": f"k{pair_idx:03d}_{scenario}",
                "scenario": scenario,
                "resolution": f"{res_size[0]}x{res_size[1]}",
                "truth": truth,
                "accepted": False,
                "reject_reason": None,
                "pred": None,
                "distances": None,
                "actions": None,
                "action_eval": None,
            }

            try:
                aligned_ref = core.align(cam_ref)
                aligned_now = core.align(cam_now)
            except ValueError as exc:
                rec["reject_reason"] = str(exc)
                pair_records.append(rec)
                pair_idx += 1
                continue

            t0 = time.perf_counter_ns()
            c_ref = engine.encode(aligned_ref)
            c_now = engine.encode(aligned_now)
            decision = core.compare(c_ref, c_now)
            timings_ms.append((time.perf_counter_ns() - t0) / 1e6)

            state_to_id = {st: i for i, st in enumerate(core.STATES)}
            pred = [state_to_id[cell["state"]] for cell in decision["cells"]]
            dists = [float(cell["distance"]) for cell in decision["cells"]]
            act_eval = evaluate_actions(ref_parts, now_parts, decision["actions"], core.GRID)

            rec["accepted"] = True
            rec["pred"] = pred
            rec["distances"] = dists
            rec["actions"] = decision["actions"]
            rec["action_eval"] = act_eval
            pair_records.append(rec)
            pair_idx += 1

    # Negative controls (outside the 240-pair evaluation denominator)
    neg_records = []
    neg_idx = 0
    for neg_type, count in NEG_PLAN:
        for _ in range(count):
            rng = np.random.default_rng(NEG_SEED + neg_idx * 7919)
            ref_parts, _, _ = build_kit_and_fault("dogru", rng)
            j_zero = [(0.0, 0.0, 0.0) for _ in range(12)]
            mat = composite_kit_on_mat(base_mat, ref_parts, j_zero, (0.7, 0.7), 0.25)

            fill_ov = None
            dark_ov = None
            res_size = (1280, 720)
            if neg_type == "gizli_kose":
                corners = [(9, 9), (268, 9), (268, 181), (9, 181)]
                mx, my = corners[neg_idx % 4]
                x1 = max(0, int((mx - 4) * PPM))
                y1 = max(0, int((my - 4) * PPM))
                x2 = min(MAT_W, int((mx + 24) * PPM))
                y2 = min(MAT_H, int((my + 24) * PPM))
                cv2.rectangle(mat, (x1, y1), (x2, y2), (38, 42, 48), -1)
            elif neg_type == "sinir_tasma":
                slot = neg_idx % 12
                row, col = divmod(slot, 4)
                x0 = int(round((CELL_ORIGIN_MM[0] + col * CELL_PITCH_MM) * PPM))
                y0 = int(round((CELL_ORIGIN_MM[1] + row * CELL_PITCH_MM) * PPM))
                cv2.rectangle(mat, (x0, y0), (x0 + 38, y0 + CELL_PX), (28, 30, 34), -1)
            elif neg_type == "uzak_kucuk":
                fill_ov = 0.25
            elif neg_type == "karanlik":
                dark_ov = 0.18

            cam_neg, _ = project_mat_to_camera(mat, res_size, rng, fill_override=fill_ov, darken_override=dark_ov)
            rejected = False
            reason = None
            try:
                core.align(cam_neg)
            except ValueError as exc:
                rejected = True
                reason = str(exc)
            neg_records.append({"id": f"n{neg_idx:02d}_{neg_type}", "type": neg_type, "rejected": rejected, "reason": reason})
            neg_idx += 1

    payload = {
        "backend_requested": backend,
        "engine_name": engine.name,
        "master_seed": MASTER_SEED,
        "neg_seed": NEG_SEED,
        "threshold": core.THRESHOLD,
        "mat_sha256": mat_sha,
        "model_sha256": sha256_file(repo_root / "model" / "yerli-yerinde.onnx"),
        "dataset_jpeg_sha256": jpeg_hasher.hexdigest(),
        "system": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "timing_ms": {
            "mean": float(np.mean(timings_ms)) if timings_ms else None,
            "p95": float(np.percentile(timings_ms, 95)) if timings_ms else None,
        },
        "pairs": pair_records,
        "negative_controls": neg_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{engine.name}] pairs={len(pair_records)} accepted={sum(r['accepted'] for r in pair_records)} "
          f"neg_rejected={sum(r['rejected'] for r in neg_records)}/{len(neg_records)} "
          f"jpeg_sha256={payload['dataset_jpeg_sha256'][:16]}...")


def summarize_single(raw: dict) -> dict:
    states = ("ok", "missing", "extra", "wrong")
    pairs = raw["pairs"]
    total = len(pairs)
    acc = [r for r in pairs if r["accepted"]]
    rej = [r for r in pairs if not r["accepted"]]

    overall = compute_metrics([r["truth"] for r in acc], [r["pred"] for r in acc], states)
    exact_all = overall.get("tam_eslesme_sayisi", 0)

    # Action evaluation across accepted pairs
    total_actions = sum(r["action_eval"]["total_actions"] for r in acc)
    wrong_ind_actions = sum(r["action_eval"]["wrong_individual_actions"] for r in acc)
    wrong_action_pairs = sum(1 for r in acc if not r["action_eval"]["pair_action_correct"])
    unresolved_pairs = sum(1 for r in acc if not r["action_eval"]["resolved_to_ref"])

    by_scenario = {}
    for sc, planned in SCENARIO_PLAN:
        sc_all = [r for r in pairs if r["scenario"] == sc]
        sc_acc = [r for r in sc_all if r["accepted"]]
        sc_m = compute_metrics([r["truth"] for r in sc_acc], [r["pred"] for r in sc_acc], states)
        sc_exact = sc_m.get("tam_eslesme_sayisi", 0)
        sc_wrong_act_pairs = sum(1 for r in sc_acc if not r["action_eval"]["pair_action_correct"])
        by_scenario[sc] = {
            "toplam_cift": planned,
            "kabul_edilen": len(sc_acc),
            "gecersiz_sahne": planned - len(sc_acc),
            "tam_eslesme_kabul": f"{sc_exact}/{len(sc_acc)}",
            "tam_eslesme_tum": f"{sc_exact}/{planned}",
            "yanlis_duzeltme_cift": f"{sc_wrong_act_pairs}/{len(sc_acc)}",
            "hata_makro_f1": sc_m.get("hata_makro_f1"),
            "kacan_kit": sc_m.get("kacan_kit"),
            "yanlis_alarm": sc_m.get("yanlis_alarm"),
        }

    neg = raw["negative_controls"]
    neg_by_type = {}
    for nt, cnt in NEG_PLAN:
        sub = [n for n in neg if n["type"] == nt]
        neg_by_type[nt] = f"{sum(n['rejected'] for n in sub)}/{cnt}"

    return {
        "motor": raw["engine_name"],
        "toplam_cift": total,
        "kabul_edilen_cift": len(acc),
        "gecersiz_sahne_sayisi": len(rej),
        "gecersiz_sahne_orani": float(len(rej) / total) if total else 0.0,
        "gecersiz_nedenleri": sorted({r["reject_reason"] for r in rej if r["reject_reason"]}),
        "kabul_edilen_metrikler": overall,
        "tum_ciftlerde_tam_eslesme_sayisi": exact_all,
        "tum_ciftlerde_tam_eslesme_orani": float(exact_all / total) if total else 0.0,
        "duzeltme_onerileri": {
            "kabul_edilen_cift": len(acc),
            "yanlis_duzeltme_cift_sayisi": wrong_action_pairs,
            "cozulemeyen_cift_sayisi": unresolved_pairs,
            "toplam_tekil_oneri": total_actions,
            "yanlis_tekil_oneri": wrong_ind_actions,
        },
        "senaryo_kirilimi": by_scenario,
        "olumsuz_kontroller": {
            "toplam": len(neg),
            "reddedilen": sum(1 for n in neg if n["rejected"]),
            "kategoriler": neg_by_type,
        },
        "gecikme_ms": raw["timing_ms"],
    }


def compare_runs(cpu_path: Path, tidl_path: Path, out_path: Path) -> None:
    cpu = json.loads(cpu_path.read_text(encoding="utf-8"))
    tidl = json.loads(tidl_path.read_text(encoding="utf-8"))
    if cpu["dataset_jpeg_sha256"] != tidl["dataset_jpeg_sha256"]:
        raise RuntimeError("CPU ve TIDL ayni JPEG kare dizisi uzerinde calismadi!")

    cell_diffs = 0
    pair_diffs = 0
    action_pair_diffs = 0
    dist_diffs = []
    accepted_both = 0

    for rc, rt in zip(cpu["pairs"], tidl["pairs"]):
        if rc["accepted"] != rt["accepted"]:
            raise RuntimeError(f"Hizalama kabul farki: {rc['id']}")
        if not rc["accepted"]:
            continue
        accepted_both += 1
        c_diff = sum(int(a != b) for a, b in zip(rc["pred"], rt["pred"]))
        cell_diffs += c_diff
        if c_diff > 0:
            pair_diffs += 1
        if rc["actions"] != rt["actions"]:
            action_pair_diffs += 1
        dist_diffs.extend(abs(a - b) for a, b in zip(rc["distances"], rt["distances"]))

    summary = {
        "uyari": "Sentetik A4 kamera + TI SDK 11.0 AM67A INT16 host emulasyonu sinamasidir; fiziksel kamera veya fiziksel O1 karti degildir.",
        "tohumlar": {"master_seed": MASTER_SEED, "neg_seed": NEG_SEED},
        "sha256": {
            "script": sha256_file(Path(__file__).resolve()),
            "model_onnx": cpu["model_sha256"],
            "mat_kaynak": cpu["mat_sha256"],
            "dataset_jpeg": cpu["dataset_jpeg_sha256"],
        },
        "denge": {
            "toplam_cift": sum(c for _, c in SCENARIO_PLAN),
            "normal_dogru": dict(SCENARIO_PLAN)["dogru"],
            "hatali_toplam": sum(c for s, c in SCENARIO_PLAN if s != "dogru"),
            "senaryolar": dict(SCENARIO_PLAN),
            "olumsuz_kontrol_ayri": dict(NEG_PLAN),
        },
        "cpu": summarize_single(cpu),
        "tidl_int16_host_emulasyon": summarize_single(tidl),
        "cpu_vs_tidl": {
            "ortak_kabul_edilen_cift": accepted_both,
            "ortak_goz_sayisi": accepted_both * 12,
            "degisen_goz_sayisi": cell_diffs,
            "degisen_cift_sayisi": pair_diffs,
            "degisen_eylem_cift_sayisi": action_pair_diffs,
            "max_abs_mesafe_farki": float(max(dist_diffs)) if dist_diffs else 0.0,
            "ort_abs_mesafe_farki": float(np.mean(dist_diffs)) if dist_diffs else 0.0,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["cpu_vs_tidl"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Yerli Yerinde kor sentetik kamera sinamasi.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mat-png", type=Path, default=None)
    parser.add_argument("--backend", choices=["opencv", "tidl"], default=None)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("CPU_JSON", "TIDL_JSON"), default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.compare is not None:
        compare_runs(args.compare[0], args.compare[1], args.out)
    elif args.backend is not None:
        run_backend(args.repo, args.mat_png, args.backend, args.out)
    else:
        raise SystemExit("--backend veya --compare belirtilmelidir.")


if __name__ == "__main__":
    main()

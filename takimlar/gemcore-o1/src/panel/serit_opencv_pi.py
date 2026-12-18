# -*- coding: utf-8 -*-
import argparse
import collections
import os
import time

import cv2
import numpy as np


class Config:
    width = 640
    height = 360
    panel_w = 640
    panel_h = 360
    grid_color = (255, 0, 255)
    title_color = (0, 255, 255) 
    ema_alpha = 0.22
    miss_decay = 0.96
    nwindows = 9
    margin = 70
    minpix = 35
    min_lane_width = 95
    max_lane_width = 600
    min_confidence = 0.18
    scanline_count = 20
    decision_ignore_bottom_anchors = 5
    decision_min_points = 4  # bu kadarindan az kalirsa yakin ankorlar geri eklenir
    roi_top = 0.46
    roi_bottom = 0.98
    perspective_top_width = 145
    perspective_bottom_width = 500
    run_min_width = 5
    run_max_width = 95
    pair_score_min = -0.25
    center_prior_weight = 1.85
    width_prior_weight = 0.75
    outlier_px = 85
    lane_point_jump_px = 65
    lane_point_gap_px = 34
    lane_fit_outlier_px = 75
    recovery_after_misses = 1
    recovery_hold_frames = 10
    recovery_center_outlier_px = 220
    recovery_lane_point_jump_px = 140
    recovery_lane_point_gap_px = 68
    width_profile_alpha = 0.10
    synthetic_inner_enabled = True
    synthetic_inner_min_outer_points = 4
    synthetic_inner_max_real_inner_points = 2
    synthetic_inner_score = 0.35
    route_filter_min_points = 6
    initial_trend_single_residual_px = 16
    initial_trend_pair_residual_px = 30
    initial_trend_angle_deg = 28
    initial_trend_distance_ratio = 1.75
    route_straight_tolerance_px = 38
    route_arc_tolerance_px = 44
    route_arc_min_radius_px = 45
    route_arc_max_radius_px = 2200
    route_arc_min_span_rad = 0.55
    route_arc_max_span_rad = 2.05
    lane_boundary_gap_px = 8
    curve_min_shift_px = 24
    curve_inner_min_points = 3
    curve_sparse_inner_max_points = 4
    curve_outer_min_points = 6
    curve_outer_point_margin = 2
    curve_right_inner_max_points = 4
    curve_right_outer_sparse_min_points = 5
    curve_right_outer_sparse_max_points = 7
    curve_point_shift_px = 20
    curve_outer_gap_open_px = 7
    curve_inner_gap_close_px = -5
    curve_outer_inner_gap_delta_px = 1.5
    curve_outer_inner_gap_ratio = 1.08
    curve_center_min_shift_px = 18
    curve_inner_opposite_min_px = 32
    curve_inner_opposite_center_ratio = 1.35
    curve_bottom_red_point_count = 5
    curve_bottom_red_min_shift_px = 18
    curve_bottom_fit_conflict_px = 10
    curve_hold_frames = 2
    lost_reset_frames = 8
    default_threshold = 145
    default_blind_top_y = 150
    ghost_enabled = True
    ghost_kp = 0.10
    ghost_vehicle_y_ratio = 0.85
    ghost_arrow_scale = 55

    # --- Hemzemin gecit tespiti (Sartname Sekil 4) ---
    # GECICI: hicbiri gercek kamerada olculmedi, sadece sartname geometrisinden
    # (100x40cm desen, 12 sutun bolunmus cubuk) tahmin edildi. hemzemin_kalibrasyon.py
    # ile fiziksel desenin onunde kalibre edilmeli.
    hemzemin_scan_top_ratio = 0.55    # taramanin baslayacagi ust sinir (h oraninda)
    hemzemin_scan_bottom_ratio = 0.99
    hemzemin_scan_step = 2            # her N satirda bir tara (performans)
    hemzemin_min_cubuk_px = 2         # tek bir dikey cubugun min genisligi
    hemzemin_max_cubuk_px = 40        # tek bir dikey cubugun max genisligi
    hemzemin_min_cubuk_sayisi = 8     # bir satirda bu kadar cubuk varsa aday satir
    hemzemin_min_ardarda_satir = 5    # bu kadar ardarda aday satir -> gercek tespit
    hemzemin_min_bant_boslugu = 3     # iki cubuk yarisi arasindaki min bos tarama satiri
    hemzemin_hizalama_px = 20         # ust/alt yarilardaki cubuk merkez esleme toleransi
    hemzemin_min_hizali_cubuk = 6     # ayni sutuna ait olmasi gereken min cubuk sayisi


class LaneState:
    def __init__(self):
        self.left_fit = None
        self.right_fit = None
        self.center_fit = None
        self.error_ema = 0.0
        self.confidence_ema = 0.0
        self.width_ema = Config.width * 0.56
        profile_denominator = max(1, Config.scanline_count - 1)
        self.rb_width_profile_ema = [
            Config.perspective_top_width
            + (Config.perspective_bottom_width - Config.perspective_top_width)
            * (index / profile_denominator)
            for index in range(Config.scanline_count)
        ]
        self.prev_center_x = Config.width * 0.5
        self.center_samples_ema = [Config.width * 0.5] * Config.scanline_count
        self.missing_frames = 0
        self.recovery_frames = 0
        self.curve_label = "DUZ"
        self.curve_hold_frames = 0
        self.fps_history = collections.deque(maxlen=20)

    def smooth_fit(self, old_fit, new_fit):
        if new_fit is None:
            return old_fit
        if old_fit is None:
            return new_fit.astype(np.float64)
        return old_fit + Config.ema_alpha * (new_fit - old_fit)

    def stabilize_curve_state(self, curve_state):
        if curve_state.get("clear_straight"):
            self.curve_label = "DUZ"
            self.curve_hold_frames = 0
            return curve_state

        if curve_state["label"] != "DUZ":
            self.curve_label = curve_state["label"]
            self.curve_hold_frames = Config.curve_hold_frames
            return curve_state

        if self.curve_hold_frames > 0:
            self.curve_hold_frames -= 1
            stabilized = curve_state.copy()
            stabilized["label"] = self.curve_label
            stabilized["direction"] = "right" if self.curve_label == "SAGA VIRAJ" else "left"
            return stabilized

        self.curve_label = "DUZ"
        return curve_state


class GhostVehicleState:
    def __init__(self):
        self.vehicle_x = None
        self.vehicle_y = None
        self.last_lane_center_x = None
        self.last_lane_width = Config.width * 0.56

    def reset_if_needed(self, w, h):
        if self.vehicle_x is None or self.vehicle_y is None:
            self.vehicle_x = w * 0.5
            self.vehicle_y = h * Config.ghost_vehicle_y_ratio

    def update(self, fit_result, frame_shape):
        h, w = frame_shape[:2]
        self.reset_if_needed(w, h)

        lane_center_x = self.last_lane_center_x
        lane_width = max(1.0, self.last_lane_width)
        if fit_result["center_fit"] is not None:
            lane_center_x = float(np.polyval(fit_result["center_fit"], self.vehicle_y))
            lane_center_x = float(np.clip(lane_center_x, 0, w - 1))
            self.last_lane_center_x = lane_center_x
        if fit_result.get("lane_width") is not None:
            lane_width = max(1.0, float(fit_result["lane_width"]))
            self.last_lane_width = lane_width

        if lane_center_x is None:
            lane_center_x = w * 0.5
            self.last_lane_center_x = lane_center_x

        error = lane_center_x - self.vehicle_x
        steering = Config.ghost_kp * error
        self.vehicle_x = float(np.clip(self.vehicle_x + steering, 0, w - 1))

        distance = abs(self.vehicle_x - lane_center_x)
        vehicle_offset = self.vehicle_x - lane_center_x
        status = "LANE LOST" if distance > lane_width * 0.5 else "TRACKING OK"

        return {
            "vehicle_x": self.vehicle_x,
            "vehicle_y": self.vehicle_y,
            "lane_center_x": lane_center_x,
            "lane_width": lane_width,
            "error": error,
            "steering": steering,
            "offset": vehicle_offset,
            "distance": distance,
            "status": status,
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="MEBotonom 2x3 lane simulation viewer."
    )
    parser.add_argument(
        "--video",
        default="Gorev030_tel02.mp4",
        help="Input video path. Default: Gorev030_tel02.mp4",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output video path, for example outputs/simulation.mp4",
    )
    parser.add_argument(
        "--snapshot-dir",
        default="outputs",
        help="Directory used when pressing S. Default: outputs",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without cv2 window. Useful for quick verification/export.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames. 0 means no limit.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=Config.default_threshold,
        help="White lane threshold used by Color Transform and Polynomial Fit panels.",
    )
    parser.add_argument(
        "--blind-top",
        type=int,
        default=Config.default_blind_top_y,
        help="Ust kor alan cizgisinin Y piksel konumu; ustundeki pikseller yok sayilir.",
    )
    parser.add_argument(
        "--rgb-input",
        action="store_true",
        help="Kaynak RGB ise BGR formatina cevir.",
    )
    return parser.parse_args()


def normalize_frame_bgr(frame, rgb_input=False):
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if rgb_input and frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def order_points(points):
    points = np.asarray(points, dtype=np.float32)
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect


def perspective_matrices(w, h):
    src = order_points(
        [
            (w * 0.32, h * 0.50),
            (w * 0.68, h * 0.50),
            (w * 0.98, h * 0.98),
            (w * 0.02, h * 0.98),
        ]
    )
    dst = np.float32(
        [
            (w * 0.20, 0),
            (w * 0.80, 0),
            (w * 0.86, h),
            (w * 0.14, h),
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    inverse = cv2.getPerspectiveTransform(dst, src)
    return matrix, inverse, src


def threshold_frame(frame, threshold_value):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold_value = int(np.clip(threshold_value, 60, 255))

    white = cv2.inRange(hsv, np.array([0, 0, threshold_value]), np.array([179, 90, 255]))
    yellow = cv2.inRange(hsv, np.array([12, 70, 90]), np.array([40, 255, 255]))
    bright = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -8
    )
    edges = cv2.Canny(blur, 60, 150)

    mask = cv2.bitwise_or(white, yellow)
    mask = cv2.bitwise_or(mask, cv2.bitwise_and(bright, cv2.dilate(edges, None)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask, edges


def clamp_blind_top_y(blind_top_y, h):
    return int(np.clip(blind_top_y, 0, max(0, h - 1)))


def apply_top_blind_zone(mask, blind_top_y):
    blind_top_y = clamp_blind_top_y(blind_top_y, mask.shape[0])
    if blind_top_y <= 0:
        return mask

    masked = mask.copy()
    masked[:blind_top_y, :] = 0
    return masked


def scan_bounds(h, blind_top_y=0):
    bottom_y = int(np.clip(h * Config.roi_bottom, 0, h - 1))
    top_y = max(int(h * Config.roi_top), clamp_blind_top_y(blind_top_y, h))
    top_y = int(np.clip(top_y, 0, bottom_y))
    if top_y >= bottom_y and bottom_y > 0:
        top_y = bottom_y - 1
    return top_y, bottom_y


def road_mask_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dark_gray = cv2.inRange(gray, 0, 92)
    dark_hsv = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 150, 120]))
    road = cv2.bitwise_or(dark_gray, dark_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 7))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel)
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return road


def road_boundary_lane_mask(road_mask, blind_top_y=0):
    h, w = road_mask.shape[:2]
    top_y, bottom_y = scan_bounds(h, blind_top_y)
    scan_y = np.linspace(top_y, bottom_y, 72, dtype=int)
    left_points = []
    right_points = []

    for y in scan_y:
        runs = [
            run
            for run in find_runs(road_mask[y, :])
            if Config.min_lane_width <= run[2] <= Config.max_lane_width
        ]
        if not runs:
            continue

        def score(run):
            center = run_center(run)
            width_score = run[2] / max(1.0, Config.max_lane_width)
            center_score = 1.0 - abs(center - w * 0.5) / (w * 0.65)
            return width_score + 0.45 * center_score

        left_x, right_x, _width = max(runs, key=score)
        left_points.append((left_x, y))
        right_points.append((right_x, y))

    boundary = np.zeros_like(road_mask)
    if len(left_points) >= 4:
        cv2.polylines(boundary, [np.asarray(left_points, dtype=np.int32)], False, 255, 3, cv2.LINE_AA)
    if len(right_points) >= 4:
        cv2.polylines(boundary, [np.asarray(right_points, dtype=np.int32)], False, 255, 3, cv2.LINE_AA)

    return cv2.dilate(boundary, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


def widest_run(row, min_width, max_width):
    runs = [r for r in find_runs(row) if min_width <= r[2] <= max_width]
    if not runs:
        return None
    return max(runs, key=lambda r: r[2])


def detect_hemzemin_gecit(mask, road_mask, blind_top_y=0):
    """Hemzemin gecit (Sartname Sekil 4) tespiti.

    Desen: yol genisligi boyunca iki yatay sinir cizgisi arasinda 12 sutun
    halinde, ORTADAN BOLUNMUS dikey cubuklar. Yaya gecidinden (Sekil 3) farki
    tam da bu bolunme. Bu nedenle yalnizca bir satirdaki beyaz run sayisi
    yeterli degildir: yaya gecidinin tam boy cubuklari da ayni kosulu saglar.
    Algilayici iki ayri yatay cubuk bandi, aralarinda bosluk ve iki bantta
    yatay olarak hizalanmis cubuk merkezleri arar.

    Yakindan uzaga degil, YAKINDAN (alt, buyuk y) UZAGA (ust, kucuk y) taranir;
    ilk ardarda-esik'i asan satir dizisinin BASLANGICI (araca en yakin satir)
    "satir" olarak donulur - motor tarafi bu deger uzerinden dur karari verir.

    GECICI: esik sabitleri (Config.hemzemin_*) fiziksel olarak kalibre edilmedi.
    """
    h, w = mask.shape[:2]
    top_y = int(np.clip(h * Config.hemzemin_scan_top_ratio, 0, h - 1))
    bottom_y = int(np.clip(h * Config.hemzemin_scan_bottom_ratio, 0, h - 1))
    top_y = max(top_y, clamp_blind_top_y(blind_top_y, h))
    if top_y >= bottom_y:
        return {"tespit": False, "satir": None}

    bantlar = []
    guncel_bant = []

    def bandi_bitir():
        nonlocal guncel_bant
        if len(guncel_bant) >= Config.hemzemin_min_ardarda_satir:
            bantlar.append(guncel_bant)
        guncel_bant = []

    for y in range(bottom_y, top_y - 1, -Config.hemzemin_scan_step):
        yol = widest_run(road_mask[y, :], Config.min_lane_width, Config.max_lane_width)
        eslesme = False
        if yol is not None:
            sol_x, sag_x, _ = yol
            cubuklar = [
                r for r in find_runs(mask[y, sol_x:sag_x + 1])
                if Config.hemzemin_min_cubuk_px <= r[2] <= Config.hemzemin_max_cubuk_px
            ]
            eslesme = len(cubuklar) >= Config.hemzemin_min_cubuk_sayisi

        if eslesme:
            merkezler = [sol_x + (r[0] + r[1]) * 0.5 for r in cubuklar]
            guncel_bant.append((y, merkezler))
        else:
            bandi_bitir()

    bandi_bitir()

    # Tarama asagidan yukariya oldugu icin bantlar da yakindan uzaga sirali.
    # Hemzemin deseninde ayni sutunlarin alt ve ust yarilari iki ayri banttir.
    # Tam boy yaya cubuklari ise kesintisiz tek bant olarak kalir ve elenir.
    for i, yakin_bant in enumerate(bantlar):
        for uzak_bant in bantlar[i + 1:]:
            bosluk = (yakin_bant[-1][0] - uzak_bant[0][0]) // Config.hemzemin_scan_step - 1
            if bosluk < Config.hemzemin_min_bant_boslugu:
                continue

            yakin_merkezler = yakin_bant[-1][1]  # bosluga komsu satirlar
            uzak_merkezler = uzak_bant[0][1]
            hizali = sum(
                1 for x in yakin_merkezler
                if any(abs(x - ux) <= Config.hemzemin_hizalama_px for ux in uzak_merkezler)
            )
            if hizali >= Config.hemzemin_min_hizali_cubuk:
                return {"tespit": True, "satir": yakin_bant[0][0]}

    return {"tespit": False, "satir": None}


def color_transform_view(mask, edges):
    combined = cv2.bitwise_or(mask, edges)
    view = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
    view[mask > 0] = (255, 255, 255)
    return view


def grayscale_threshold_view(frame, threshold_value, blind_top_y=0):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, int(threshold_value), 255, cv2.THRESH_BINARY)
    binary = apply_top_blind_zone(binary, blind_top_y)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def paint_lane_pixels_near_fit(
    paint_mask,
    source_mask,
    fit,
    y_min,
    y_max,
    search_margin=34,
    paint_half_width=22,
    max_run_width=130,
):
    if fit is None:
        return

    h, w = source_mask.shape[:2]
    start_y = int(np.clip(y_min, 0, h - 1))
    end_y = int(np.clip(y_max, 0, h - 1))
    if end_y <= start_y:
        return

    for y in range(start_y, end_y + 1):
        fit_x = int(round(float(np.polyval(fit, y))))
        if fit_x < -search_margin or fit_x >= w + search_margin:
            continue

        best_run = None
        best_distance = search_margin + 1
        for run in find_runs(source_mask[y, :]):
            left_x, right_x, _width = run
            if _width > max_run_width:
                continue
            if right_x < fit_x - search_margin or left_x > fit_x + search_margin:
                continue
            if left_x <= fit_x <= right_x:
                distance = 0
            else:
                distance = min(abs(fit_x - left_x), abs(fit_x - right_x))
            if distance < best_distance:
                best_distance = distance
                best_run = run

        if best_run is not None:
            left_x, right_x, _width = best_run
            center_x = int(np.clip(fit_x, left_x, right_x))
            x0 = max(0, left_x, center_x - paint_half_width)
            x1 = min(w, right_x + 1, center_x + paint_half_width + 1)
            source_slice = source_mask[y, x0:x1] > 0
            paint_slice = paint_mask[y, x0:x1]
            paint_slice[source_slice] = 255


def draw_tracked_pair_on_color_view(color_view, fit_result, blind_top_y=0):
    view = color_view.copy()
    gray = cv2.cvtColor(color_view, cv2.COLOR_BGR2GRAY)
    source_mask = cv2.inRange(gray, 1, 255)
    paint_mask = np.zeros_like(source_mask)
    y_values = [point[1] for point in fit_result.get("center_points", [])]
    fallback_y_min, fallback_y_max = scan_bounds(view.shape[0], blind_top_y)
    y_min = min(y_values) if y_values else fallback_y_min
    y_max = max(y_values) if y_values else fallback_y_max

    # Ikinci panelde cizgi cizmiyoruz; secili sol ve sag seridin gercek beyaz piksellerini boyuyoruz.
    purple = (255, 0, 255)
    paint_lane_pixels_near_fit(paint_mask, source_mask, fit_result.get("left_fit"), y_min, y_max)
    paint_lane_pixels_near_fit(paint_mask, source_mask, fit_result.get("right_fit"), y_min, y_max)
    view[paint_mask > 0] = purple
    return view


def draw_center_point_trace(image, center_points):
    if not center_points:
        return

    h, w = image.shape[:2]
    points = [(int(point[0]), int(point[1])) for point in center_points]
    if len(points) >= 2:
        cv2.polylines(
            image,
            [np.asarray(points, dtype=np.int32)],
            False,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    for index, (x, y) in enumerate(points, start=1):
        label = str(index)
        label_x = int(np.clip(x + 8, 2, w - 24))
        label_y = int(np.clip(y - 8, 14, h - 4))
        cv2.putText(
            image,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (120, 255, 120),
            1,
            cv2.LINE_AA,
        )


def lane_pair_selection_view(frame, fit_result, blind_top_y=0):
    view = cv2.addWeighted(frame, 0.34, np.zeros_like(frame), 0.66, 0)
    h, w = view.shape[:2]

    for x1, y1, x2, y2, _side in fit_result["candidate_runs"]:
        cv2.rectangle(
            view,
            (max(0, x1), max(0, y1)),
            (min(w - 1, x2), min(h - 1, y2)),
            (70, 90, 70),
            1,
        )

    for x1, y1, x2, y2, side in fit_result["windows"]:
        color = (0, 0, 255) if side == "left" else (255, 0, 0)
        cv2.rectangle(
            view,
            (max(0, x1), max(0, y1)),
            (min(w - 1, x2), min(h - 1, y2)),
            color,
            2,
        )

    for x, y in fit_result["left_points"]:
        cv2.circle(view, (int(x), int(y)), 6, (0, 0, 255), -1, cv2.LINE_AA)
    for x, y in fit_result["right_points"]:
        cv2.circle(view, (int(x), int(y)), 6, (255, 0, 0), -1, cv2.LINE_AA)
    for x, y in fit_result.get("synthetic_right_points", []):
        cv2.circle(view, (int(x), int(y)), 8, (255, 180, 0), 2, cv2.LINE_AA)

    for x, y, score, is_pair in fit_result["center_points"]:
        color = (0, 255, 0) if is_pair else (0, 180, 255)
        cv2.line(view, (0, int(y)), (w, int(y)), (45, 90, 45), 1)
        cv2.circle(view, (int(x), int(y)), 6, color, -1, cv2.LINE_AA)

    y_values = [p[1] for p in fit_result["center_points"]]
    fallback_y_min, fallback_y_max = scan_bounds(h, blind_top_y)
    y_min = min(y_values) if y_values else fallback_y_min
    y_max = max(y_values) if y_values else fallback_y_max
    draw_polyline(view, fit_result["center_fit"], (0, 255, 80), 5, y_min, y_max)
    draw_center_point_trace(view, fit_result["center_points"])

    cv2.putText(view, "red: left  blue: right  green: center", (18, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return view


def find_runs(row):
    runs = []
    in_run = False
    start = 0
    for i, val in enumerate(row):
        if val > 0 and not in_run:
            start = i
            in_run = True
        elif val == 0 and in_run:
            runs.append((start, i - 1, i - start))
            in_run = False
    if in_run:
        runs.append((start, len(row) - 1, len(row) - start))
    return runs


def run_center(run):
    return int((run[0] + run[1]) * 0.5)


def expected_pair_width(y, h, state, blind_top_y=0):
    top_y, bottom_y = scan_bounds(h, blind_top_y)
    t = np.clip((y - top_y) / max(1, bottom_y - top_y), 0.0, 1.0)
    geometric_width = Config.perspective_top_width + (
        Config.perspective_bottom_width - Config.perspective_top_width
    ) * t
    return 0.65 * geometric_width + 0.35 * state.width_ema


def rb_width_for_anchor(state, anchor_index):
    if not state.rb_width_profile_ema:
        return float(state.width_ema)

    index = int(np.clip(anchor_index, 0, len(state.rb_width_profile_ema) - 1))
    width = float(state.rb_width_profile_ema[index])
    return float(np.clip(width, Config.min_lane_width, Config.max_lane_width))


def update_rb_width_profile(state, anchor_index, pair_width):
    if state.curve_label != "DUZ":
        return
    if not np.isfinite(pair_width):
        return

    index = int(anchor_index)
    if index < 0 or index >= len(state.rb_width_profile_ema):
        return

    width = float(np.clip(pair_width, Config.min_lane_width, Config.max_lane_width))
    current = float(state.rb_width_profile_ema[index])
    state.rb_width_profile_ema[index] = current + Config.width_profile_alpha * (width - current)


def select_lane_pair(runs, y, h, w, prior_center, state, blind_top_y=0):
    if not runs:
        return None

    runs = sorted(runs, key=run_center)
    best = None
    best_score = -999.0
    expected_width = expected_pair_width(y, h, state, blind_top_y)

    for i, left in enumerate(runs[:-1]):
        left_x = run_center(left)
        for right in runs[i + 1 :]:
            right_x = run_center(right)
            pair_width = right_x - left_x
            if pair_width < Config.min_lane_width or pair_width > Config.max_lane_width:
                continue

            mid_x = (left_x + right_x) * 0.5
            center_error = abs(mid_x - prior_center) / (w * 0.5)
            width_error = abs(pair_width - expected_width) / max(1.0, expected_width)
            strength = min(left[2], right[2]) / Config.run_max_width
            road_center_bonus = 1.0 - abs(mid_x - w * 0.5) / (w * 0.55)
            score = (
                strength
                + 0.25 * road_center_bonus
                - Config.center_prior_weight * center_error
                - Config.width_prior_weight * width_error
            )
            if score > best_score:
                best_score = score
                best = (left_x, right_x, int(mid_x), float(pair_width), float(score), True)

    if best is not None and best_score >= Config.pair_score_min:
        return best

    best_single = None
    best_single_score = -999.0
    for run in runs:
        x = run_center(run)
        as_left_mid = x + state.width_ema * 0.5
        as_right_mid = x - state.width_ema * 0.5
        left_score = 1.0 - abs(as_left_mid - prior_center) / (w * 0.75)
        right_score = 1.0 - abs(as_right_mid - prior_center) / (w * 0.75)
        if left_score > best_single_score:
            best_single_score = left_score
            best_single = (x, None, int(as_left_mid), state.width_ema, float(left_score), False)
        if right_score > best_single_score:
            best_single_score = right_score
            best_single = (None, x, int(as_right_mid), state.width_ema, float(right_score), False)

    return best_single if best_single_score > 0.45 else None


def select_road_run(runs, w, prior_center, state):
    useful = [run for run in runs if Config.min_lane_width <= run[2] <= Config.max_lane_width]
    if not useful:
        return None

    best = None
    best_score = -999.0
    for run in useful:
        left_x, right_x, width = run
        mid_x = (left_x + right_x) * 0.5
        center_error = abs(mid_x - prior_center) / (w * 0.5)
        image_center_error = abs(mid_x - w * 0.5) / (w * 0.65)
        width_error = abs(width - state.width_ema) / max(1.0, state.width_ema)
        score = 1.25 - 1.5 * center_error - 0.45 * image_center_error - 0.35 * width_error
        if score > best_score:
            best_score = score
            best = (left_x, right_x, int(mid_x), float(width), float(score), True)
    return best if best_score > -0.55 else None


def filter_lane_points(points, previous_fit=None, jump_px=None, fit_outlier_px=None, max_y_gap_px=None):
    if len(points) <= 1:
        return points

    jump_px = Config.lane_point_jump_px if jump_px is None else jump_px
    fit_outlier_px = Config.lane_fit_outlier_px if fit_outlier_px is None else fit_outlier_px
    max_y_gap_px = Config.lane_point_gap_px if max_y_gap_px is None else max_y_gap_px
    ordered = sorted(points, key=lambda point: point[1], reverse=True)

    if previous_fit is not None:
        fit_consistent = [
            point
            for point in ordered
            if abs(float(point[0]) - float(np.polyval(previous_fit, point[1])))
            <= fit_outlier_px
        ]
        if len(fit_consistent) >= max(2, min(4, len(ordered) // 2)):
            ordered = fit_consistent

    segments = [[ordered[0]]]
    for point in ordered[1:]:
        previous_point = segments[-1][-1]
        x_gap = abs(float(point[0]) - float(previous_point[0]))
        y_gap = abs(float(point[1]) - float(previous_point[1]))
        if x_gap <= jump_px and y_gap <= max_y_gap_px:
            segments[-1].append(point)
        else:
            segments.append([point])

    best_segment = max(
        segments,
        key=lambda segment: (len(segment), float(np.mean([point[1] for point in segment]))),
    )
    return sorted(best_segment, key=lambda point: point[1])


def filter_selected_windows(windows, left_points, right_points):
    left_keep = {(int(x), int(y)) for x, y in left_points}
    right_keep = {(int(x), int(y)) for x, y in right_points}
    filtered = []

    for x1, y1, x2, y2, side in windows:
        center_x = int((x1 + x2) * 0.5)
        center_y = int((y1 + y2) * 0.5)
        keep = left_keep if side == "left" else right_keep
        if (center_x, center_y) in keep:
            filtered.append((x1, y1, x2, y2, side))

    return filtered


def line_route_residuals(points_xy, first_index, second_index):
    first = points_xy[first_index]
    second = points_xy[second_index]
    direction = second - first
    length = float(np.hypot(direction[0], direction[1]))
    if length < 1e-6:
        return None
    return np.abs(direction[1] * (points_xy[:, 0] - first[0]) - direction[0] * (points_xy[:, 1] - first[1])) / length


def circle_from_three_points(first, second, third):
    matrix = 2.0 * np.array(
        [
            [second[0] - first[0], second[1] - first[1]],
            [third[0] - first[0], third[1] - first[1]],
        ],
        dtype=np.float64,
    )
    values = np.array(
        [
            second[0] ** 2 + second[1] ** 2 - first[0] ** 2 - first[1] ** 2,
            third[0] ** 2 + third[1] ** 2 - first[0] ** 2 - first[1] ** 2,
        ],
        dtype=np.float64,
    )

    if abs(float(np.linalg.det(matrix))) < 1e-5:
        return None

    center = np.linalg.solve(matrix, values)
    radius = float(np.hypot(first[0] - center[0], first[1] - center[1]))
    if not np.isfinite(radius):
        return None
    return center, radius


def circle_route_residuals(points_xy, center, radius):
    distances = np.hypot(points_xy[:, 0] - center[0], points_xy[:, 1] - center[1])
    return np.abs(distances - radius)


def circular_angle_span(points_xy, center):
    angles = np.mod(np.arctan2(points_xy[:, 1] - center[1], points_xy[:, 0] - center[0]), 2.0 * np.pi)
    if len(angles) <= 1:
        return 0.0
    angles = np.sort(angles)
    gaps = np.diff(np.concatenate([angles, [angles[0] + 2.0 * np.pi]]))
    return float(2.0 * np.pi - np.max(gaps))


def center_points_to_xy(center_points):
    return np.asarray([(float(point[0]), float(point[1])) for point in center_points], dtype=np.float64)


def better_route_candidate(candidate, best_candidate):
    if candidate is None:
        return False
    if best_candidate is None:
        return True

    candidate_count = len(candidate["indices"])
    best_count = len(best_candidate["indices"])
    if candidate_count > best_count + 1:
        return True
    if candidate_count + 1 < best_count:
        return False
    return candidate["median_residual"] < best_candidate["median_residual"]


def best_line_route(points_xy, tolerance_px):
    best_candidate = None
    point_count = len(points_xy)
    for first_index in range(point_count - 1):
        for second_index in range(first_index + 1, point_count):
            residuals = line_route_residuals(points_xy, first_index, second_index)
            if residuals is None:
                continue
            first = points_xy[first_index]
            second = points_xy[second_index]
            direction = second - first
            length = float(np.hypot(direction[0], direction[1]))
            indices = np.where(residuals <= tolerance_px)[0]
            if len(indices) < 4:
                continue
            candidate = {
                "kind": "straight",
                "indices": set(int(index) for index in indices),
                "median_residual": float(np.median(residuals[indices])),
                "point": first.copy(),
                "direction": direction / max(length, 1e-6),
            }
            if better_route_candidate(candidate, best_candidate):
                best_candidate = candidate
    return best_candidate


def best_arc_route(points_xy, tolerance_px):
    best_candidate = None
    point_count = len(points_xy)
    for first_index in range(point_count - 2):
        for second_index in range(first_index + 1, point_count - 1):
            for third_index in range(second_index + 1, point_count):
                circle = circle_from_three_points(
                    points_xy[first_index],
                    points_xy[second_index],
                    points_xy[third_index],
                )
                if circle is None:
                    continue
                center, radius = circle
                if radius < Config.route_arc_min_radius_px or radius > Config.route_arc_max_radius_px:
                    continue
                residuals = circle_route_residuals(points_xy, center, radius)
                indices = np.where(residuals <= tolerance_px)[0]
                if len(indices) < 4:
                    continue
                inlier_points = points_xy[indices]
                angle_span = circular_angle_span(inlier_points, center)
                if (
                    angle_span < Config.route_arc_min_span_rad
                    or angle_span > Config.route_arc_max_span_rad
                ):
                    continue
                candidate = {
                    "kind": "arc",
                    "indices": set(int(index) for index in indices),
                    "median_residual": float(np.median(residuals[indices])),
                    "center": center.astype(np.float64),
                    "radius": float(radius),
                    "angle_span": angle_span,
                }
                if better_route_candidate(candidate, best_candidate):
                    best_candidate = candidate
    return best_candidate


def select_route_candidate(points_xy, recovery_mode=False):
    tolerance_scale = 1.65 if recovery_mode else 1.0
    line_candidate = best_line_route(points_xy, Config.route_straight_tolerance_px * tolerance_scale)
    arc_candidate = best_arc_route(points_xy, Config.route_arc_tolerance_px * tolerance_scale)

    if line_candidate is not None and arc_candidate is not None:
        if len(line_candidate["indices"]) > len(arc_candidate["indices"]) + 1:
            route_candidate = line_candidate
        elif len(arc_candidate["indices"]) > len(line_candidate["indices"]) + 1:
            route_candidate = arc_candidate
        elif arc_candidate["median_residual"] + 4.0 < line_candidate["median_residual"]:
            route_candidate = arc_candidate
        else:
            # Esit veya cok yakin durumda duz rota daha kararli sonuc verir.
            route_candidate = line_candidate
    else:
        route_candidate = line_candidate if line_candidate is not None else arc_candidate

    return route_candidate


def filter_route_compatible_center_points(center_points, recovery_mode=False, return_route=False):
    if len(center_points) < Config.route_filter_min_points:
        return (center_points, None) if return_route else center_points

    points_xy = center_points_to_xy(center_points)
    route_candidate = select_route_candidate(points_xy, recovery_mode)

    if route_candidate is None or len(route_candidate["indices"]) >= len(center_points):
        return (center_points, route_candidate) if return_route else center_points

    filtered = [
        point
        for index, point in enumerate(center_points)
        if index in route_candidate["indices"]
    ]
    if len(filtered) < 4:
        filtered = center_points
        route_candidate = None
    return (filtered, route_candidate) if return_route else filtered


def filter_initial_trend_break_center_point(center_points):
    if len(center_points) < 3:
        return center_points

    first, second = center_points[:2]
    trend_points = center_points[1:5] if len(center_points) >= 5 else center_points[1:3]
    x1, y1 = float(first[0]), float(first[1])
    x2, y2 = float(second[0]), float(second[1])
    dy12 = y2 - y1
    if dy12 <= 0.0:
        return center_points

    trend_xy = center_points_to_xy(trend_points)
    trend_y = trend_xy[:, 1]
    trend_x = trend_xy[:, 0]
    if len(np.unique(trend_y)) < 2:
        return center_points

    trend_fit = np.polyfit(trend_y, trend_x, 1)
    expected_x1 = float(np.polyval(trend_fit, y1))
    residual_px = abs(x1 - expected_x1)

    trend_top_y = float(np.min(trend_y))
    trend_bottom_y = float(np.max(trend_y))
    trend_top_x = float(np.polyval(trend_fit, trend_top_y))
    trend_bottom_x = float(np.polyval(trend_fit, trend_bottom_y))
    dy_trend = trend_bottom_y - trend_top_y
    if dy_trend <= 0.0:
        return center_points

    dx12 = x2 - x1
    distance12 = float(np.hypot(dx12, dy12))
    trend_distances = [
        float(
            np.hypot(
                float(next_point[0]) - float(point[0]),
                float(next_point[1]) - float(point[1]),
            )
        )
        for point, next_point in zip(trend_points[:-1], trend_points[1:])
    ]
    trend_distance = float(np.mean(trend_distances)) if trend_distances else distance12
    distance_ratio = max(distance12, trend_distance) / max(1.0, min(distance12, trend_distance))
    angle12 = float(np.arctan2(dx12, dy12))
    angle_trend = float(np.arctan2(trend_bottom_x - trend_top_x, dy_trend))
    angle_delta = abs(angle12 - angle_trend)
    angle_delta = min(angle_delta, (2.0 * np.pi) - angle_delta)

    first_is_pair = bool(first[3])
    residual_limit = (
        Config.initial_trend_pair_residual_px
        if first_is_pair
        else Config.initial_trend_single_residual_px
    )
    angle_break = angle_delta >= np.deg2rad(Config.initial_trend_angle_deg)
    distance_break = distance_ratio >= Config.initial_trend_distance_ratio
    source_break = not first_is_pair and any(bool(point[3]) for point in trend_points)

    # Ilk nokta, 2-5 merkez trendinden kopuyorsa ustteki sahte merkezi fit'e sokma.
    if residual_px >= residual_limit and (angle_break or distance_break or source_break):
        return center_points[1:]
    return center_points


def polyfit_as_quadratic(y_values, x_values, degree=2):
    if len(y_values) < 2:
        return None
    degree = min(degree, len(y_values) - 1)
    fit = np.polyfit(y_values, x_values, degree).astype(np.float64)
    if len(fit) == 3:
        return fit
    if len(fit) == 2:
        return np.array([0.0, fit[0], fit[1]], dtype=np.float64)
    return np.array([0.0, 0.0, fit[0]], dtype=np.float64)


def least_squares_circle(points_xy):
    if len(points_xy) < 3:
        return None

    x_values = points_xy[:, 0]
    y_values = points_xy[:, 1]
    matrix = np.column_stack((2.0 * x_values, 2.0 * y_values, np.ones_like(x_values)))
    values = x_values * x_values + y_values * y_values

    try:
        solution, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)
    except np.linalg.LinAlgError:
        return None

    center = np.asarray([solution[0], solution[1]], dtype=np.float64)
    radius_sq = float(solution[2] + center[0] ** 2 + center[1] ** 2)
    if radius_sq <= 0.0 or not np.isfinite(radius_sq):
        return None

    radius = float(np.sqrt(radius_sq))
    if not np.isfinite(radius):
        return None
    return center, radius


def fit_arc_center_points(points_xy, route_candidate):
    circle = least_squares_circle(points_xy)
    if circle is None and route_candidate is not None:
        circle = (route_candidate.get("center"), route_candidate.get("radius"))
    if circle is None or circle[0] is None or circle[1] is None:
        return polyfit_as_quadratic(points_xy[:, 1], points_xy[:, 0], 2)

    center, radius = circle
    radius = float(radius)
    if radius < Config.route_arc_min_radius_px or radius > Config.route_arc_max_radius_px:
        return polyfit_as_quadratic(points_xy[:, 1], points_xy[:, 0], 2)

    y_min = float(np.min(points_xy[:, 1]))
    y_max = float(np.max(points_xy[:, 1]))
    arc_y_min = max(y_min, float(center[1] - radius))
    arc_y_max = min(y_max, float(center[1] + radius))
    if arc_y_max <= arc_y_min:
        return polyfit_as_quadratic(points_xy[:, 1], points_xy[:, 0], 2)

    branch_sign = 1.0 if float(np.median(points_xy[:, 0] - center[0])) >= 0.0 else -1.0
    sample_count = int(np.clip(round(arc_y_max - arc_y_min) + 1, 8, 96))
    sample_y = np.linspace(arc_y_min, arc_y_max, sample_count)
    inside = radius * radius - (sample_y - center[1]) ** 2
    valid = inside >= -1e-6
    if np.count_nonzero(valid) < 4:
        return polyfit_as_quadratic(points_xy[:, 1], points_xy[:, 0], 2)

    sample_y = sample_y[valid]
    sample_x = center[0] + branch_sign * np.sqrt(np.maximum(inside[valid], 0.0))
    return polyfit_as_quadratic(sample_y, sample_x, 2)


def fit_center_points(center_points, route_candidate=None):
    if len(center_points) < 4:
        return None

    points_xy = center_points_to_xy(center_points)
    y_values = points_xy[:, 1]
    x_values = points_xy[:, 0]

    if route_candidate is not None and route_candidate.get("kind") == "straight":
        return polyfit_as_quadratic(y_values, x_values, 1)
    if route_candidate is not None and route_candidate.get("kind") == "arc":
        return fit_arc_center_points(points_xy, route_candidate)

    return polyfit_as_quadratic(y_values, x_values, 2)


def fit_conflicts_with_direction(fit, direction, y_min, y_max):
    if fit is None or direction is None:
        return False

    shift = fit_lateral_shift(fit, y_min, y_max)
    if shift is None:
        return False

    tolerance = float(Config.curve_bottom_fit_conflict_px)
    if direction == "right":
        return shift < -tolerance
    return shift > tolerance


def align_left_fit_to_bottom_red_points(left_fit, left_points, y_min, y_max):
    direction, _shift, _point_count = bottom_red_curve_direction(left_points)
    if direction is None or not fit_conflicts_with_direction(left_fit, direction, y_min, y_max):
        return left_fit

    bottom_points = sorted(
        left_points,
        key=lambda point: point[1],
        reverse=True,
    )[: Config.curve_bottom_red_point_count]
    if len(bottom_points) < 2:
        return left_fit

    # Alt kirmizi noktalar tersine donen polinomu yakalarsa yerel ve kararli bir fit kullan.
    return polyfit_as_quadratic(
        [point[1] for point in bottom_points],
        [point[0] for point in bottom_points],
        1,
    )


def shift_fit_x(fit, offset_x):
    if fit is None:
        return None
    shifted = np.asarray(fit, dtype=np.float64).copy()
    shifted[-1] += float(offset_x)
    return shifted


def sample_fit_range(y_min, y_max):
    start_y = float(y_min)
    end_y = float(y_max)
    if end_y <= start_y:
        return None
    sample_count = int(np.clip(round(end_y - start_y) + 1, 8, 96))
    return np.linspace(start_y, end_y, sample_count)


def lane_fits_are_ordered(left_fit, right_fit, center_fit, y_min, y_max, min_gap):
    ploty = sample_fit_range(y_min, y_max)
    if ploty is None:
        return True

    leftx = np.polyval(left_fit, ploty)
    rightx = np.polyval(right_fit, ploty)
    if not np.all(np.isfinite(leftx)) or not np.all(np.isfinite(rightx)):
        return False
    if np.any((rightx - leftx) <= min_gap):
        return False

    if center_fit is not None:
        centerx = np.polyval(center_fit, ploty)
        if not np.all(np.isfinite(centerx)):
            return False
        if np.any(leftx >= centerx - min_gap) or np.any(rightx <= centerx + min_gap):
            return False

    return True


def enforce_non_crossing_lane_fits(left_fit, right_fit, center_fit, lane_width, y_min, y_max):
    if center_fit is None:
        return left_fit, right_fit

    safe_width = float(np.clip(lane_width, Config.min_lane_width, Config.max_lane_width))
    half_width = safe_width * 0.5
    fallback_left = shift_fit_x(center_fit, -half_width)
    fallback_right = shift_fit_x(center_fit, half_width)

    left_fit = fallback_left if left_fit is None else np.asarray(left_fit, dtype=np.float64)
    right_fit = fallback_right if right_fit is None else np.asarray(right_fit, dtype=np.float64)
    min_gap = float(Config.lane_boundary_gap_px)

    if lane_fits_are_ordered(left_fit, right_fit, center_fit, y_min, y_max, min_gap):
        return left_fit, right_fit

    # Sol ve sag cizgiler merkez cizginin tarafini bozarsa guvenli paralel sinirlara don.
    return fallback_left, fallback_right


def fit_lateral_shift(fit, y_min, y_max):
    if fit is None or y_max <= y_min:
        return None
    top_x = float(np.polyval(fit, y_min))
    bottom_x = float(np.polyval(fit, y_max))
    if not np.isfinite(top_x) or not np.isfinite(bottom_x):
        return None
    return top_x - bottom_x


def curve_point_support(direction, left_count, right_count):
    if direction == "right":
        inner_count = right_count
        outer_count = left_count
    else:
        inner_count = left_count
        outer_count = right_count

    if inner_count < Config.curve_inner_min_points:
        return False, inner_count, outer_count

    if inner_count <= Config.curve_sparse_inner_max_points:
        required_outer = max(
            Config.curve_outer_min_points,
            inner_count + Config.curve_outer_point_margin,
        )
    else:
        required_outer = max(Config.curve_outer_min_points, inner_count)

    return outer_count >= required_outer, inner_count, outer_count


def right_sparse_inner_support(outer_count, inner_count):
    outer_in_expected_range = (
        Config.curve_right_outer_sparse_min_points
        <= outer_count
        <= Config.curve_right_outer_sparse_max_points
    )
    inner_is_sparse = 0 <= inner_count <= Config.curve_right_inner_max_points
    outer_has_margin = outer_count >= max(
        Config.curve_right_outer_sparse_min_points,
        inner_count + Config.curve_outer_point_margin,
    )
    return outer_in_expected_range and inner_is_sparse and outer_has_margin


def point_lateral_shift(points):
    if len(points) < 2:
        return None

    ordered = sorted(points, key=lambda point: point[1])
    top_x = float(ordered[0][0])
    bottom_x = float(ordered[-1][0])
    shift = top_x - bottom_x
    return shift if np.isfinite(shift) else None


def bottom_point_lateral_shift(points, point_count):
    if len(points) < point_count:
        return None

    bottom_points = sorted(points, key=lambda point: point[1], reverse=True)[:point_count]
    y_values = np.asarray([float(point[1]) for point in bottom_points], dtype=np.float64)
    x_values = np.asarray([float(point[0]) for point in bottom_points], dtype=np.float64)
    if len(y_values) < 2:
        return None

    fit = np.polyfit(y_values, x_values, 1)
    top_y = float(np.min(y_values))
    bottom_y = float(np.max(y_values))
    top_x = float(np.polyval(fit, top_y))
    bottom_x = float(np.polyval(fit, bottom_y))
    shift = top_x - bottom_x
    return shift if np.isfinite(shift) else None


def bottom_red_curve_direction(left_points):
    shift = bottom_point_lateral_shift(left_points, Config.curve_bottom_red_point_count)
    if shift is None:
        return None, None, len(left_points)

    min_shift = float(Config.curve_bottom_red_min_shift_px)
    if shift >= min_shift:
        return "right", shift, len(left_points)
    if shift <= -min_shift:
        return "left", shift, len(left_points)
    return None, shift, len(left_points)


def bottom_blue_curve_direction(right_points):
    shift = bottom_point_lateral_shift(right_points, Config.curve_bottom_red_point_count)
    if shift is None:
        return None, None, len(right_points)

    min_shift = float(Config.curve_bottom_red_min_shift_px)
    if shift <= -min_shift:
        return "left", shift, len(right_points)
    if shift >= min_shift:
        return "right", shift, len(right_points)
    return None, shift, len(right_points)


def decisive_outer_point_direction(left_points, right_points):
    red_direction, red_shift, red_count = bottom_red_curve_direction(left_points)
    blue_direction, blue_shift, blue_count = bottom_blue_curve_direction(right_points)

    # Sag virajda dis serit kirmizi, sol virajda dis serit mavi daha belirleyici kabul edilir.
    candidates = []
    if red_direction == "right":
        candidates.append(("right", "red", red_shift, red_count))
    if blue_direction == "left":
        candidates.append(("left", "blue", blue_shift, blue_count))

    if not candidates:
        return None, None, None, 0

    return max(candidates, key=lambda candidate: abs(float(candidate[2] or 0.0)))


def outer_points_look_like_straight_perspective(
    red_direction,
    blue_direction,
    center_shift,
    red_shift=None,
    blue_shift=None,
):
    if red_direction != "right" or blue_direction != "left":
        return False
    if center_shift is None:
        return True

    edge_shift = max(
        abs(float(red_shift or 0.0)),
        abs(float(blue_shift or 0.0)),
    )
    center_abs = abs(float(center_shift))
    weak_center_limit = max(
        float(Config.curve_center_min_shift_px),
        edge_shift * 0.80,
    )
    return center_abs < weak_center_limit



def point_gap_trend(points):
    if len(points) < 3:
        return None

    ordered = sorted(points, key=lambda point: point[1], reverse=True)
    gaps = []
    for first, second in zip(ordered[:-1], ordered[1:]):
        gap = float(np.hypot(float(second[0]) - float(first[0]), float(second[1]) - float(first[1])))
        if np.isfinite(gap):
            gaps.append(gap)

    if len(gaps) < 2:
        return None

    half = max(1, len(gaps) // 2)
    bottom_gap = float(np.mean(gaps[:half]))
    top_gap = float(np.mean(gaps[-half:]))
    return top_gap - bottom_gap


def point_mean_gap(points):
    if len(points) < 2:
        return None

    ordered = sorted(points, key=lambda point: point[1], reverse=True)
    gaps = []
    for first, second in zip(ordered[:-1], ordered[1:]):
        gap = float(np.hypot(float(second[0]) - float(first[0]), float(second[1]) - float(first[1])))
        if np.isfinite(gap):
            gaps.append(gap)

    return float(np.mean(gaps)) if gaps else None


def curve_fit_direction(left_shift, right_shift, center_shift):
    shifts = [left_shift, right_shift, center_shift]
    min_shift = float(Config.curve_min_shift_px)
    right_votes = sum(shift is not None and shift >= min_shift for shift in shifts)
    left_votes = sum(shift is not None and shift <= -min_shift for shift in shifts)

    # Viraj icindeki serit perspektiften kisa/dik gorunebilir; dis serit ve merkez daha guvenilir kanittir.
    if right_votes >= 2 and not any(shift is not None and shift <= -min_shift for shift in [left_shift, center_shift]):
        return "right"
    if left_votes >= 2 and not any(shift is not None and shift >= min_shift for shift in [right_shift, center_shift]):
        return "left"
    return None


def curve_point_pattern(direction, left_points, right_points):
    if direction == "right":
        outer_points = left_points
        inner_points = right_points
        sign = 1.0
    else:
        outer_points = right_points
        inner_points = left_points
        sign = -1.0

    outer_count = len(outer_points)
    inner_count = len(inner_points)
    count_supported, _, _ = curve_point_support(direction, len(left_points), len(right_points))
    sparse_inner_count_supported = direction == "right" and right_sparse_inner_support(outer_count, inner_count)
    outer_shift = point_lateral_shift(outer_points)
    inner_shift = point_lateral_shift(inner_points)
    outer_gap = point_gap_trend(outer_points)
    inner_gap = point_gap_trend(inner_points)
    outer_mean_gap = point_mean_gap(outer_points)
    inner_mean_gap = point_mean_gap(inner_points)
    outer_gap_is_larger = (
        outer_mean_gap is not None
        and inner_mean_gap is not None
        and outer_mean_gap >= inner_mean_gap + Config.curve_outer_inner_gap_delta_px
        and outer_mean_gap >= inner_mean_gap * Config.curve_outer_inner_gap_ratio
    )
    sparse_inner_supported = sparse_inner_count_supported and (
        inner_count < 2
        or outer_gap_is_larger
        or (inner_gap is not None and inner_gap <= Config.curve_inner_gap_close_px)
    )

    outer_turns = (
        outer_shift is not None
        and sign * outer_shift >= Config.curve_point_shift_px
    ) or (
        outer_gap is not None
        and outer_gap >= Config.curve_outer_gap_open_px
    )
    inner_follows = (
        inner_shift is not None
        and sign * inner_shift >= Config.curve_point_shift_px * 0.45
    ) or (
        inner_gap is not None
        and inner_gap <= Config.curve_inner_gap_close_px
    ) or outer_gap_is_larger or sparse_inner_supported or inner_count <= Config.curve_sparse_inner_max_points

    supported = (count_supported or sparse_inner_supported) and outer_turns and inner_follows
    return {
        "supported": supported,
        "inner_count": inner_count,
        "outer_count": outer_count,
        "sparse_inner_supported": sparse_inner_supported,
        "outer_shift": outer_shift,
        "inner_shift": inner_shift,
        "outer_gap": outer_gap,
        "inner_gap": inner_gap,
        "outer_mean_gap": outer_mean_gap,
        "inner_mean_gap": inner_mean_gap,
    }


def curve_point_direction(left_points, right_points):
    right_pattern = curve_point_pattern("right", left_points, right_points)
    left_pattern = curve_point_pattern("left", left_points, right_points)

    if right_pattern["supported"] and not left_pattern["supported"]:
        return "right", right_pattern
    if left_pattern["supported"] and not right_pattern["supported"]:
        return "left", left_pattern
    if right_pattern["supported"] and left_pattern["supported"]:
        right_score = abs(float(right_pattern["outer_shift"] or 0.0)) + abs(float(right_pattern["outer_gap"] or 0.0))
        left_score = abs(float(left_pattern["outer_shift"] or 0.0)) + abs(float(left_pattern["outer_gap"] or 0.0))
        return ("right", right_pattern) if right_score >= left_score else ("left", left_pattern)

    return None, right_pattern


def point_direction_conflicts_with_fits(direction, left_shift, right_shift, center_shift):
    if direction is None:
        return False

    min_shift = float(Config.curve_min_shift_px)
    if direction == "right":
        checked_shifts = [left_shift, center_shift]
        return any(shift is not None and shift <= -min_shift for shift in checked_shifts)

    checked_shifts = [right_shift, center_shift]
    return any(shift is not None and shift >= min_shift for shift in checked_shifts)


def straight_perspective_blocks_curve(direction, left_shift, right_shift, center_shift, route_kind):
    if direction is None or route_kind == "arc":
        return False
    if left_shift is None or right_shift is None or center_shift is None:
        return False

    min_shift = float(Config.curve_min_shift_px)
    if not (left_shift >= min_shift and right_shift <= -min_shift):
        return False

    center_abs = abs(float(center_shift))
    max_inner_opposite = max(
        float(Config.curve_inner_opposite_min_px),
        center_abs * float(Config.curve_inner_opposite_center_ratio),
    )

    if direction == "right":
        return abs(float(right_shift)) > max_inner_opposite
    return abs(float(left_shift)) > max_inner_opposite


def classify_curve_state(
    left_fit,
    right_fit,
    center_fit,
    left_points,
    right_points,
    y_min,
    y_max,
    route_kind="polynomial",
    synthetic_right_points=None,
):
    synthetic_right_y = {int(point[1]) for point in (synthetic_right_points or [])}
    real_right_points = [
        point for point in right_points if int(point[1]) not in synthetic_right_y
    ]
    left_shift = fit_lateral_shift(left_fit, y_min, y_max)
    right_shift = fit_lateral_shift(right_fit, y_min, y_max)
    center_shift = fit_lateral_shift(center_fit, y_min, y_max)
    point_direction, point_pattern = curve_point_direction(left_points, right_points)
    bottom_red_direction, bottom_red_shift, bottom_red_point_count = bottom_red_curve_direction(left_points)
    bottom_blue_direction, bottom_blue_shift, bottom_blue_point_count = bottom_blue_curve_direction(real_right_points)
    decisive_direction, decisive_color, decisive_shift, decisive_point_count = decisive_outer_point_direction(
        left_points,
        real_right_points,
    )
    route_is_arc = route_kind == "arc"
    perspective_straight = outer_points_look_like_straight_perspective(
        bottom_red_direction,
        bottom_blue_direction,
        center_shift,
        bottom_red_shift,
        bottom_blue_shift,
    )
    decisive_candidate = decisive_direction is not None and not perspective_straight
    straight_state = {
        "label": "DUZ",
        "direction": "straight",
        "inner_points": 0,
        "outer_points": 0,
        "left_shift": left_shift,
        "right_shift": right_shift,
        "center_shift": center_shift,
        "outer_gap": point_pattern.get("outer_gap"),
        "inner_gap": point_pattern.get("inner_gap"),
        "outer_mean_gap": point_pattern.get("outer_mean_gap"),
        "inner_mean_gap": point_pattern.get("inner_mean_gap"),
        "sparse_inner_supported": point_pattern.get("sparse_inner_supported"),
        "bottom_red_direction": bottom_red_direction,
        "bottom_red_shift": bottom_red_shift,
        "bottom_red_point_count": bottom_red_point_count,
        "bottom_blue_direction": bottom_blue_direction,
        "bottom_blue_shift": bottom_blue_shift,
        "bottom_blue_point_count": bottom_blue_point_count,
        "decisive_point_direction": decisive_direction,
        "decisive_point_color": decisive_color,
        "decisive_point_shift": decisive_shift,
        "decisive_point_count": decisive_point_count,
        "perspective_straight": perspective_straight,
        "clear_straight": not route_is_arc and not decisive_candidate,
    }

    # Kirmizi-sag ve mavi-sol dis serit kaniti gucluyse rota filtresinin duz vetosunu asar.
    if not route_is_arc and not decisive_candidate:
        return straight_state

    sparse_right_candidate = (
        point_direction == "right"
        and point_pattern.get("sparse_inner_supported")
    )
    bottom_outer_candidate = decisive_candidate

    if (
        not bottom_outer_candidate
        and not sparse_right_candidate
        and (center_shift is None or abs(float(center_shift)) < Config.curve_center_min_shift_px)
    ):
        return straight_state

    direction = None
    if bottom_outer_candidate and not point_direction_conflicts_with_fits(
        decisive_direction,
        left_shift,
        right_shift,
        center_shift,
    ):
        direction = decisive_direction

    if direction is None:
        direction = curve_fit_direction(left_shift, right_shift, center_shift)
    if direction is None:
        if not point_direction_conflicts_with_fits(
            point_direction,
            left_shift,
            right_shift,
            center_shift,
        ):
            direction = point_direction

    if direction is None:
        return straight_state

    if (
        not bottom_outer_candidate
        and straight_perspective_blocks_curve(direction, left_shift, right_shift, center_shift, route_kind)
    ):
        straight_state["clear_straight"] = True
        return straight_state

    point_pattern = curve_point_pattern(direction, left_points, right_points)
    supported, inner_count, outer_count = curve_point_support(
        direction,
        len(left_points),
        len(right_points),
    )
    if not supported:
        supported = point_pattern["supported"]
        inner_count = point_pattern["inner_count"]
        outer_count = point_pattern["outer_count"]

    if not supported and bottom_outer_candidate and direction == decisive_direction:
        supported = True
        inner_count = point_pattern["inner_count"]
        outer_count = max(point_pattern["outer_count"], decisive_point_count)

    if not supported:
        return straight_state

    return {
        "label": "SAGA VIRAJ" if direction == "right" else "SOLA VIRAJ",
        "direction": direction,
        "inner_points": inner_count,
        "outer_points": outer_count,
        "left_shift": left_shift,
        "right_shift": right_shift,
        "center_shift": center_shift,
        "outer_gap": point_pattern.get("outer_gap"),
        "inner_gap": point_pattern.get("inner_gap"),
        "outer_mean_gap": point_pattern.get("outer_mean_gap"),
        "inner_mean_gap": point_pattern.get("inner_mean_gap"),
        "sparse_inner_supported": point_pattern.get("sparse_inner_supported"),
        "bottom_red_direction": bottom_red_direction,
        "bottom_red_shift": bottom_red_shift,
        "bottom_red_point_count": bottom_red_point_count,
        "bottom_blue_direction": bottom_blue_direction,
        "bottom_blue_shift": bottom_blue_shift,
        "bottom_blue_point_count": bottom_blue_point_count,
        "decisive_point_direction": decisive_direction,
        "decisive_point_color": decisive_color,
        "decisive_point_shift": decisive_shift,
        "decisive_point_count": decisive_point_count,
    }


def synthesize_right_points_from_left_profile(
    left_points,
    right_points,
    center_points,
    state,
    scan_y,
    recovery_mode=False,
):
    if recovery_mode or not Config.synthetic_inner_enabled:
        return right_points, center_points, []
    if len(left_points) < Config.synthetic_inner_min_outer_points:
        return right_points, center_points, []
    if len(right_points) > Config.synthetic_inner_max_real_inner_points:
        return right_points, center_points, []

    red_direction, _red_shift, _red_count = bottom_red_curve_direction(left_points)
    if red_direction != "right":
        return right_points, center_points, []

    scan_index_by_y = {int(y): index for index, y in enumerate(scan_y)}
    center_y_keep = {int(point[1]) for point in center_points}
    real_right_y = {int(point[1]) for point in right_points}
    synthetic_right_points = []
    synthetic_mid_by_y = {}

    for left_x, y in left_points:
        y_key = int(y)
        if y_key not in center_y_keep or y_key in real_right_y:
            continue

        if y_key in scan_index_by_y:
            anchor_index = scan_index_by_y[y_key]
        else:
            anchor_index = int(np.argmin(np.abs(np.asarray(scan_y, dtype=np.int32) - y_key)))

        rb_width = rb_width_for_anchor(state, anchor_index)
        synthetic_x = float(left_x) + rb_width
        synthetic_right_points.append((synthetic_x, y))
        synthetic_mid_by_y[y_key] = int(round((float(left_x) + synthetic_x) * 0.5))

    if not synthetic_right_points:
        return right_points, center_points, []

    updated_center_points = []
    for point in center_points:
        y_key = int(point[1])
        if y_key in synthetic_mid_by_y:
            updated_center_points.append(
                (synthetic_mid_by_y[y_key], point[1], Config.synthetic_inner_score, False)
            )
        else:
            updated_center_points.append(point)

    return right_points + synthetic_right_points, updated_center_points, synthetic_right_points


def decision_points_without_bottom(center_points):
    # Uzaktaki (kucuk y) ankorlar tercih edilir - erken viraj tepkisi icin.
    # Ama toplam ankor azken hepsi atilirsa tek bir uzak nokta kalabilir;
    # ufka yakin tek nokta piksel gurultusune asiri duyarli olup savrulmaya
    # yol acar (2026-09-04, gozlemlendi). Yeterli sayida ankor kalana kadar
    # ne kadar yakin ankorun atilacagini azaltiyoruz.
    if len(center_points) <= Config.decision_ignore_bottom_anchors:
        return list(center_points)
    ignore = min(
        Config.decision_ignore_bottom_anchors,
        max(0, len(center_points) - Config.decision_min_points),
    )
    if ignore <= 0:
        return sorted(center_points, key=lambda point: point[1])
    return sorted(center_points, key=lambda point: point[1])[:-ignore]


def points_on_decision_anchors(points, decision_points):
    decision_y = {int(point[1]) for point in decision_points}
    return [point for point in points if int(point[1]) in decision_y]


def fit_lane(binary_mask, state, road_mask=None, blind_top_y=0):
    h, w = binary_mask.shape
    tracking_mask = road_mask if road_mask is not None else binary_mask
    top_y, bottom_y = scan_bounds(h, blind_top_y)
    scan_y = np.linspace(top_y, bottom_y, Config.scanline_count, dtype=int)
    if state.missing_frames >= Config.recovery_after_misses:
        state.recovery_frames = max(state.recovery_frames, Config.recovery_hold_frames)
    recovery_mode = (
        state.recovery_frames > 0
        or state.missing_frames >= Config.recovery_after_misses
        or state.confidence_ema < Config.min_confidence * 0.5
    )
    left_points = []
    right_points = []
    synthetic_right_points = []
    center_points = []
    windows = []
    candidate_runs = []

    for idx, y in enumerate(scan_y):
        row = tracking_mask[y, :]
        raw_runs = find_runs(row)
        runs = [
            run
            for run in raw_runs
            if (Config.min_lane_width <= run[2] <= Config.max_lane_width)
            or (Config.run_min_width <= run[2] <= Config.run_max_width)
        ]
        for run in runs:
            candidate_runs.append((run[0], y - 9, run[1], y + 9, "candidate"))

        prior = w * 0.5 if recovery_mode else state.center_samples_ema[idx]
        if state.center_fit is not None and not recovery_mode:
            prior = 0.45 * prior + 0.55 * float(np.polyval(state.center_fit, y))

        selected = select_road_run(raw_runs, w, prior, state) if road_mask is not None else None
        if selected is None:
            white_row = binary_mask[y, :]
            white_runs = [
                run
                for run in find_runs(white_row)
                if Config.run_min_width <= run[2] <= Config.run_max_width
            ]
            selected = select_lane_pair(white_runs, y, h, w, prior, state, blind_top_y)
        if selected is None:
            continue

        left_x, right_x, mid_x, pair_width, score, is_pair = selected
        if (
            not recovery_mode
            and abs(mid_x - state.prev_center_x) > Config.outlier_px
            and len(center_points) < 3
        ):
            continue

        if recovery_mode:
            state.center_samples_ema[idx] = float(mid_x)
        else:
            state.center_samples_ema[idx] += Config.ema_alpha * (mid_x - state.center_samples_ema[idx])
            mid_x = int(state.center_samples_ema[idx])
        center_points.append((mid_x, y, score, is_pair))
        if left_x is not None:
            left_points.append((left_x, y))
            windows.append((left_x - Config.margin, y - 13, left_x + Config.margin, y + 13, "left"))
        if right_x is not None:
            right_points.append((right_x, y))
            windows.append((right_x - Config.margin, y - 13, right_x + Config.margin, y + 13, "right"))
        if is_pair:
            state.width_ema += Config.ema_alpha * (pair_width - state.width_ema)
            update_rb_width_profile(state, idx, pair_width)

    if center_points:
        median_x = float(np.median([p[0] for p in center_points]))
        center_outlier_px = Config.recovery_center_outlier_px if recovery_mode else Config.outlier_px
        center_points = [p for p in center_points if abs(p[0] - median_x) <= center_outlier_px]
        center_points = filter_initial_trend_break_center_point(center_points)
        center_y_keep = {int(point[1]) for point in center_points}
        left_points_for_synthesis = [
            point for point in left_points if int(point[1]) in center_y_keep
        ]
        right_points_for_synthesis = [
            point for point in right_points if int(point[1]) in center_y_keep
        ]
        right_points, center_points, synthetic_right_points = synthesize_right_points_from_left_profile(
            left_points_for_synthesis,
            right_points_for_synthesis,
            center_points,
            state,
            scan_y,
            recovery_mode,
        )

    center_points, route_candidate = filter_route_compatible_center_points(
        center_points,
        recovery_mode,
        return_route=True,
    )
    center_y_keep = {int(point[1]) for point in center_points}
    if center_y_keep:
        left_points = [point for point in left_points if int(point[1]) in center_y_keep]
        right_points = [point for point in right_points if int(point[1]) in center_y_keep]
        synthetic_right_points = [
            point for point in synthetic_right_points if int(point[1]) in center_y_keep
        ]

    lane_jump_px = Config.recovery_lane_point_jump_px if recovery_mode else Config.lane_point_jump_px
    lane_y_gap_px = Config.recovery_lane_point_gap_px if recovery_mode else Config.lane_point_gap_px
    previous_left_fit = None if recovery_mode else state.left_fit
    previous_right_fit = None if recovery_mode else state.right_fit
    left_points = filter_lane_points(left_points, previous_left_fit, lane_jump_px, max_y_gap_px=lane_y_gap_px)
    right_points = filter_lane_points(right_points, previous_right_fit, lane_jump_px, max_y_gap_px=lane_y_gap_px)
    windows = filter_selected_windows(windows, left_points, right_points)

    y_values = [point[1] for point in center_points]
    fit_y_min = min(y_values) if y_values else top_y
    fit_y_max = max(y_values) if y_values else bottom_y

    left_fit = polyfit_as_quadratic([p[1] for p in left_points], [p[0] for p in left_points], 2) if len(left_points) >= 4 else None
    right_fit = polyfit_as_quadratic([p[1] for p in right_points], [p[0] for p in right_points], 2) if len(right_points) >= 4 else None
    center_fit = fit_center_points(center_points, route_candidate)
    left_fit = align_left_fit_to_bottom_red_points(left_fit, left_points, fit_y_min, fit_y_max)

    if center_fit is not None:
        if left_fit is None:
            left_fit = center_fit.copy()
            left_fit[2] -= state.width_ema * 0.5
        if right_fit is None:
            right_fit = center_fit.copy()
            right_fit[2] += state.width_ema * 0.5
        left_fit, right_fit = enforce_non_crossing_lane_fits(
            left_fit,
            right_fit,
            center_fit,
            state.width_ema,
            fit_y_min,
            fit_y_max,
        )

    if recovery_mode and center_fit is not None:
        state.left_fit = left_fit.astype(np.float64) if left_fit is not None else None
        state.right_fit = right_fit.astype(np.float64) if right_fit is not None else None
        state.center_fit = center_fit.astype(np.float64)
    else:
        state.left_fit = state.smooth_fit(state.left_fit, left_fit)
        state.right_fit = state.smooth_fit(state.right_fit, right_fit)
        state.center_fit = state.smooth_fit(state.center_fit, center_fit)

    state.left_fit, state.right_fit = enforce_non_crossing_lane_fits(
        state.left_fit,
        state.right_fit,
        state.center_fit,
        state.width_ema,
        fit_y_min,
        fit_y_max,
    )
    state.left_fit = align_left_fit_to_bottom_red_points(
        state.left_fit,
        left_points,
        fit_y_min,
        fit_y_max,
    )
    state.left_fit, state.right_fit = enforce_non_crossing_lane_fits(
        state.left_fit,
        state.right_fit,
        state.center_fit,
        state.width_ema,
        fit_y_min,
        fit_y_max,
    )
    decision_points = decision_points_without_bottom(center_points)
    curve_center_points, curve_route_candidate = filter_route_compatible_center_points(
        decision_points,
        recovery_mode,
        return_route=True,
    )
    curve_left_points = points_on_decision_anchors(left_points, curve_center_points)
    curve_right_points = points_on_decision_anchors(right_points, curve_center_points)
    curve_synthetic_right_points = points_on_decision_anchors(
        synthetic_right_points,
        curve_center_points,
    )
    curve_y_values = [point[1] for point in curve_center_points]
    curve_fit_y_min = min(curve_y_values) if curve_y_values else fit_y_min
    curve_fit_y_max = max(curve_y_values) if curve_y_values else fit_y_max
    curve_left_fit = (
        polyfit_as_quadratic([p[1] for p in curve_left_points], [p[0] for p in curve_left_points], 2)
        if len(curve_left_points) >= 4 else None
    )
    curve_right_fit = (
        polyfit_as_quadratic([p[1] for p in curve_right_points], [p[0] for p in curve_right_points], 2)
        if len(curve_right_points) >= 4 else None
    )
    curve_center_fit = fit_center_points(curve_center_points, curve_route_candidate)
    if curve_center_fit is not None:
        if curve_left_fit is None:
            curve_left_fit = curve_center_fit.copy()
            curve_left_fit[2] -= state.width_ema * 0.5
        if curve_right_fit is None:
            curve_right_fit = curve_center_fit.copy()
            curve_right_fit[2] += state.width_ema * 0.5
        curve_left_fit, curve_right_fit = enforce_non_crossing_lane_fits(
            curve_left_fit,
            curve_right_fit,
            curve_center_fit,
            state.width_ema,
            curve_fit_y_min,
            curve_fit_y_max,
        )

    curve_state = classify_curve_state(
        curve_left_fit,
        curve_right_fit,
        curve_center_fit,
        curve_left_points,
        curve_right_points,
        curve_fit_y_min,
        curve_fit_y_max,
        curve_route_candidate["kind"] if curve_route_candidate is not None else "polynomial",
        curve_synthetic_right_points,
    )
    curve_state = state.stabilize_curve_state(curve_state)

    if center_fit is not None and state.center_fit is not None:
        bottom_center = float(np.polyval(state.center_fit, bottom_y))
        state.prev_center_x += Config.ema_alpha * (bottom_center - state.prev_center_x)
        if decision_points:
            decision_center = float(np.mean([point[0] for point in decision_points]))
        else:
            decision_center = state.prev_center_x
        raw_error = (w * 0.5) - decision_center
        state.error_ema += Config.ema_alpha * (raw_error - state.error_ema)
        confidence = min(1.0, len(center_points) / Config.scanline_count)
        state.confidence_ema += Config.ema_alpha * (confidence - state.confidence_ema)
        state.missing_frames = 0
        if recovery_mode and state.recovery_frames > 0:
            state.recovery_frames -= 1
        elif not recovery_mode:
            state.recovery_frames = 0
    else:
        state.missing_frames += 1
        state.recovery_frames = Config.recovery_hold_frames
        state.error_ema *= Config.miss_decay
        state.confidence_ema *= Config.miss_decay
        if state.missing_frames >= Config.lost_reset_frames:
            state.left_fit = None
            state.right_fit = None
            state.center_fit = None
            state.prev_center_x = w * 0.5
            state.center_samples_ema = [w * 0.5] * Config.scanline_count
            state.curve_label = "DUZ"
            state.curve_hold_frames = 0

    return {
        "left_fit": state.left_fit,
        "right_fit": state.right_fit,
        "center_fit": state.center_fit,
        "lane_width": state.width_ema,
        "left_points": left_points,
        "right_points": right_points,
        "synthetic_right_points": synthetic_right_points,
        "center_points": center_points,
        "decision_points": decision_points_without_bottom(center_points),
        "candidate_runs": candidate_runs,
        "windows": windows,
        "route_kind": route_candidate["kind"] if route_candidate is not None else "polynomial",
        "curve_state": curve_state,
        "curve_label": curve_state["label"],
        "confidence": state.confidence_ema,
        "error": state.error_ema,
        "recovery": recovery_mode,
    }


def draw_polyline(image, fit, color, thickness=5, y_min=None, y_max=None):
    if fit is None:
        return
    h = image.shape[0]
    start_y = 0 if y_min is None else int(np.clip(y_min, 0, h - 1))
    end_y = h - 1 if y_max is None else int(np.clip(y_max, 0, h - 1))
    if end_y <= start_y:
        return
    ploty = np.linspace(start_y, end_y, end_y - start_y + 1)
    fitx = np.polyval(fit, ploty)
    pts = np.vstack((fitx, ploty)).T.astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, image.shape[1] - 1)
    cv2.polylines(image, [pts], False, color, thickness, cv2.LINE_AA)


def draw_ghost_vehicle(image, ghost_result, draw_status=True):
    if not Config.ghost_enabled or ghost_result is None:
        return

    h, w = image.shape[:2]
    vehicle_x = int(np.clip(ghost_result["vehicle_x"], 0, w - 1))
    vehicle_y = int(np.clip(ghost_result["vehicle_y"], 0, h - 1))
    lane_center_x = int(np.clip(ghost_result["lane_center_x"], 0, w - 1))
    steering = float(ghost_result["steering"])

    cv2.line(
        image,
        (lane_center_x, max(0, vehicle_y - 34)),
        (lane_center_x, min(h - 1, vehicle_y + 34)),
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(image, (vehicle_x, vehicle_y), 12, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(image, (vehicle_x, vehicle_y), 14, (255, 255, 255), 2, cv2.LINE_AA)

    arrow_dx = int(np.clip(steering * Config.ghost_arrow_scale, -85, 85))
    arrow_end = (
        int(np.clip(vehicle_x + arrow_dx, 0, w - 1)),
        max(0, vehicle_y - 45),
    )
    cv2.arrowedLine(
        image,
        (vehicle_x, vehicle_y - 12),
        arrow_end,
        (0, 255, 255),
        3,
        cv2.LINE_AA,
        tipLength=0.28,
    )

    if draw_status:
        status_color = (0, 255, 0) if ghost_result["status"] == "TRACKING OK" else (0, 0, 255)
        cv2.putText(
            image,
            ghost_result["status"],
            (max(12, vehicle_x - 72), max(24, vehicle_y - 62)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2,
            cv2.LINE_AA,
        )


def draw_curve_badge(image, fit_result):
    curve_label = fit_result.get("curve_label", "DUZ")
    color = (0, 180, 255) if curve_label != "DUZ" else (200, 200, 200)
    cv2.rectangle(image, (14, 42), (225, 72), (0, 0, 0), -1)
    cv2.rectangle(image, (14, 42), (225, 72), (80, 80, 80), 1)
    cv2.putText(
        image,
        f"Viraj: {curve_label}",
        (24, 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )


def lane_fit_view(binary_warped, fit_result, ghost_result=None, base_view=None, blind_top_y=0):
    if base_view is None:
        out = np.zeros((binary_warped.shape[0], binary_warped.shape[1], 3), dtype=np.uint8)
    else:
        out = base_view.copy()
        if out.shape[:2] != binary_warped.shape[:2]:
            out = cv2.resize(out, (binary_warped.shape[1], binary_warped.shape[0]))
    out[binary_warped > 0] = (255, 255, 255)

    for x1, y1, x2, y2, _side in fit_result["candidate_runs"]:
        cv2.rectangle(out, (x1, y1), (x2, y2), (35, 80, 35), 1)

    for x1, y1, x2, y2, _side in fit_result["windows"]:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 0), 2)

    for x, y in fit_result["left_points"]:
        cv2.circle(out, (int(x), int(y)), 5, (0, 0, 255), -1, cv2.LINE_AA)
    for x, y in fit_result["right_points"]:
        cv2.circle(out, (int(x), int(y)), 5, (255, 0, 0), -1, cv2.LINE_AA)
    for x, y in fit_result.get("synthetic_right_points", []):
        cv2.circle(out, (int(x), int(y)), 7, (255, 180, 0), 2, cv2.LINE_AA)
    for x, y, _score, is_pair in fit_result["center_points"]:
        color = (0, 255, 0) if is_pair else (0, 180, 255)
        cv2.circle(out, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
    for point in fit_result.get("decision_points", []):
        cv2.circle(out, (int(point[0]), int(point[1])), 8, (0, 255, 255), 2, cv2.LINE_AA)

    y_values = [p[1] for p in fit_result["center_points"]]
    fallback_y_min, fallback_y_max = scan_bounds(binary_warped.shape[0], blind_top_y)
    y_min = min(y_values) if y_values else fallback_y_min
    y_max = max(y_values) if y_values else fallback_y_max
    draw_polyline(out, fit_result["left_fit"], (0, 0, 255), 3, y_min, y_max)
    draw_polyline(out, fit_result["right_fit"], (255, 0, 0), 3, y_min, y_max)
    draw_polyline(out, fit_result["center_fit"], (0, 255, 0), 5, y_min, y_max)
    draw_center_point_trace(out, fit_result["center_points"])
    draw_ghost_vehicle(out, ghost_result, draw_status=False)
    return out


def warp_and_overlay(original, binary_warped, fit_result, inverse_matrix=None, ghost_result=None, blind_top_y=0):
    h, w = binary_warped.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    left_fit = fit_result["left_fit"]
    right_fit = fit_result["right_fit"]
    center_fit = fit_result["center_fit"]

    if left_fit is not None and right_fit is not None:
        y_values = [p[1] for p in fit_result["center_points"]]
        fallback_y_min, fallback_y_max = scan_bounds(h, blind_top_y)
        y_min = min(y_values) if y_values else fallback_y_min
        y_max = max(y_values) if y_values else fallback_y_max
        ploty = np.linspace(y_min, y_max, max(2, y_max - y_min + 1))
        leftx = np.polyval(left_fit, ploty)
        rightx = np.polyval(right_fit, ploty)
        valid = rightx > leftx
        if np.count_nonzero(valid) > 8:
            pts_left = np.vstack((leftx[valid], ploty[valid])).T
            pts_right = np.flipud(np.vstack((rightx[valid], ploty[valid])).T)
            polygon = np.vstack((pts_left, pts_right)).astype(np.int32)
            cv2.fillPoly(overlay, [polygon], (0, 120, 0))
        draw_polyline(overlay, left_fit, (0, 0, 255), 6, y_min, y_max)
        draw_polyline(overlay, right_fit, (255, 0, 0), 6, y_min, y_max)
        draw_polyline(overlay, center_fit, (0, 255, 0), 8, y_min, y_max)
    else:
        fallback_y_min, fallback_y_max = scan_bounds(h, blind_top_y)
        draw_polyline(overlay, center_fit, (0, 255, 0), 8, fallback_y_min, fallback_y_max)

    out = cv2.addWeighted(original, 1.0, overlay, 0.55, 0)
    draw_ghost_vehicle(out, ghost_result)
    return out


def put_label(image, text):
    cv2.putText(
        image,
        text,
        (image.shape[1] // 2 - 140, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        Config.title_color,
        2,
        cv2.LINE_AA,
    )


def turn_decision_from_error(error):
    if error > 18:
        return "SOLA DON"
    if error < -18:
        return "SAGA DON"
    return "DUZ"


def draw_info_box(image, lines, x=12, y=48, font_scale=0.58, line_height=27, thickness=2):
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    padding_x = 12
    padding_y = 10
    max_width = max(
        cv2.getTextSize(text, font, font_scale, thickness)[0][0]
        for text, _color in lines
    )
    text_height = cv2.getTextSize("Ag", font, font_scale, thickness)[0][1]
    line_height = max(line_height, text_height + 8)
    box_right = min(image.shape[1] - 4, x + max_width + padding_x * 2)
    box_bottom = min(image.shape[0] - 4, y + padding_y * 2 + line_height * len(lines))
    cv2.rectangle(image, (x, y), (box_right, box_bottom), (0, 0, 0), -1)
    cv2.rectangle(image, (x, y), (box_right, box_bottom), (120, 120, 120), 1)

    text_y = y + padding_y + text_height
    for text, color in lines:
        if text_y > box_bottom - padding_y:
            break
        cv2.putText(
            image,
            text,
            (x + padding_x, text_y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        text_y += line_height


def draw_fit_hud(image, fit_result, fps, threshold_value, blind_top_y, ghost_result=None):
    error = fit_result["error"]
    confidence = fit_result["confidence"]
    anchor_count = len(fit_result.get("center_points", []))
    curve_label = fit_result.get("curve_label", "DUZ")
    curve_color = (0, 180, 255) if curve_label != "DUZ" else (200, 200, 200)
    status = ghost_result["status"] if ghost_result is not None else "-"
    status_color = (0, 255, 0) if status == "TRACKING OK" else (0, 0, 255)
    lines = [
        (f"Viraj: {curve_label}", curve_color),
        (f"FPS: {fps:4.1f}", (255, 255, 255)),
        (f"Sapma: {error:+6.1f} px", (80, 255, 80)),
        (f"Karar: {turn_decision_from_error(error)}", (0, 255, 255)),
        (f"Guven: %{int(confidence * 100):02d}", (255, 220, 80)),
        (f"Ankor: {anchor_count:02d}/{Config.scanline_count}", (180, 255, 180)),
        (f"Durum: {status}", status_color),
        (f"Thresh: {int(threshold_value)}", (0, 255, 255)),
        (f"Alpha: {Config.ema_alpha:.2f}", (0, 255, 255)),
        (f"Kor Ust: {int(blind_top_y)}px", (0, 255, 255)),
    ]
    draw_info_box(image, lines)


def draw_hud(image, fit_result, fps, ghost_result=None):
    h, w = image.shape[:2]
    error = fit_result["error"]
    confidence = fit_result["confidence"]
    anchor_count = len(fit_result.get("center_points", []))
    curve_label = fit_result.get("curve_label", "DUZ")
    direction = turn_decision_from_error(error)
    curve_color = (0, 180, 255) if curve_label != "DUZ" else (200, 200, 200)
    status = ghost_result["status"] if ghost_result is not None else "-"
    status_color = (0, 255, 0) if status == "TRACKING OK" else (0, 0, 255)
    lines = [
        (f"Viraj : {curve_label}", curve_color),
        (f"FPS   : {fps:4.1f}", (255, 255, 255)),
        (f"Karar : {direction}", (0, 255, 255)),
        (f"Sapma : {error:+5.1f}px", (80, 255, 80)),
        (f"Guven : %{int(confidence * 100):02d}", (255, 220, 80)),
        (f"Ankor : {anchor_count:02d}/{Config.scanline_count}", (180, 255, 180)),
        (f"Durum : {status}", status_color),
    ]

    draw_info_box(image, lines, font_scale=0.58, line_height=28, thickness=2)

    center_x = w // 2
    cv2.line(image, (center_x, h - 80), (center_x, h - 10), (0, 0, 255), 2)


def draw_top_blind_zone(image, blind_top_y):
    blind_top_y = clamp_blind_top_y(blind_top_y, image.shape[0])
    if blind_top_y > 0:
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (image.shape[1] - 1, blind_top_y), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.38, image, 0.62, 0, dst=image)
    cv2.line(image, (0, blind_top_y), (image.shape[1] - 1, blind_top_y), (0, 255, 255), 2, cv2.LINE_AA)


def draw_threshold_value(image, threshold_value, blind_top_y):
    # Bilgi kutucuguna esik, EMA ve ust kor alan degerlerini yazdiriyoruz.
    text = f"Thresh: {int(threshold_value)} | Alpha: {Config.ema_alpha:.2f} | Kor Ust: {int(blind_top_y)}px"
    cv2.rectangle(image, (12, image.shape[0] - 42), (405, image.shape[0] - 12), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (22, image.shape[0] - 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_frame_number(image, frame_no, total_frames):
    # Ilk panelde kaynak videodaki kare numarasini gorunur tutuyoruz.
    if total_frames > 0:
        text = f"Frame: {frame_no:06d}/{total_frames:06d}"
    else:
        text = f"Frame: {frame_no:06d}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.56
    thickness = 2
    text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = image.shape[1] - text_size[0] - 22
    y = 50
    cv2.rectangle(
        image,
        (x - 10, y - text_size[1] - 10),
        (image.shape[1] - 12, y + baseline + 7),
        (0, 0, 0),
        -1,
    )
    cv2.rectangle(
        image,
        (x - 10, y - text_size[1] - 10),
        (image.shape[1] - 12, y + baseline + 7),
        (120, 120, 120),
        1,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        font,
        font_scale,
        (0, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def make_mosaic(
    original,
    color_view,
    shape_view,
    fit_view,
    fit_result,
    fps,
    threshold_value,
    blind_top_y,
    frame_no,
    total_frames,
    ghost_result=None,
):
    panels = []
    active_panels = []
    for view in (original, color_view, None, shape_view, fit_view, None):
        if view is None:
            panels.append(np.zeros((Config.panel_h, Config.panel_w, 3), dtype=np.uint8))
            active_panels.append(False)
            continue
        if view.ndim == 2:
            view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        panels.append(cv2.resize(view, (Config.panel_w, Config.panel_h)))
        active_panels.append(True)

    panel_blind_top_y = int(round(clamp_blind_top_y(blind_top_y, Config.height) * Config.panel_h / Config.height))
    for panel, is_active in zip(panels, active_panels):
        if is_active:
            draw_top_blind_zone(panel, panel_blind_top_y)

    put_label(panels[0], "1. Original Video")
    put_label(panels[1], "2. Color Transform")
    put_label(panels[3], "3. Lane Pair Selection")
    put_label(panels[4], "4. Lane Lines and Polynomial Fit")
    draw_frame_number(panels[0], frame_no, total_frames)
    draw_hud(panels[0], fit_result, fps, ghost_result)
    draw_threshold_value(panels[1], threshold_value, blind_top_y)

    top = np.hstack((panels[0], panels[1], panels[2]))
    bottom = np.hstack((panels[3], panels[4], panels[5]))
    mosaic = np.vstack((top, bottom))
    cv2.line(mosaic, (Config.panel_w, 0), (Config.panel_w, mosaic.shape[0]), Config.grid_color, 3)
    cv2.line(mosaic, (Config.panel_w * 2, 0), (Config.panel_w * 2, mosaic.shape[0]), Config.grid_color, 3)
    cv2.line(mosaic, (0, Config.panel_h), (mosaic.shape[1], Config.panel_h), Config.grid_color, 3)
    return mosaic


def ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def main():
    args = parse_args()
    video_path = os.path.abspath(args.video)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    state = LaneState()
    ghost_state = GhostVehicleState()
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    playback_delay = max(1, int(1000 / source_fps))
    writer = None
    if args.output:
        ensure_parent(args.output)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output,
            fourcc,
            source_fps,
            (Config.panel_w * 3, Config.panel_h * 2),
        )

    window_name = "MEBotonom Arac Simulasyon"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.createTrackbar(
            "Threshold",
            window_name,
            int(np.clip(args.threshold, 60, 255)),
            255,
            lambda _value: None,
        )
        # YENI: EMA Alpha icin 0-100 arasi bir Trackbar tanimlandi (Varsayilan %22 yani 0.22)
        cv2.createTrackbar(
            "EMA Alpha (%)",
            window_name,
            int(Config.ema_alpha * 100),
            100,
            lambda _value: None,
        )
        cv2.createTrackbar(
            "Kor Ust Y",
            window_name,
            clamp_blind_top_y(args.blind_top, Config.height),
            Config.height - 1,
            lambda _value: None,
        )

    os.makedirs(args.snapshot_dir, exist_ok=True)
    last = time.time()
    frame_no = 0
    paused = False
    last_mosaic = None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            source_frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            frame = normalize_frame_bgr(frame, rgb_input=args.rgb_input)
            frame = cv2.resize(frame, (Config.width, Config.height))
            threshold_value = args.threshold
            blind_top_y = clamp_blind_top_y(args.blind_top, frame.shape[0])
            if not args.no_display:
                threshold_value = cv2.getTrackbarPos("Threshold", window_name)
                # YENI: Bardan gelen 0-100 arasi tamsayi deger dinamik olarak okunup 100'e bolunerek Config'e esitleniyor
                alpha_pos = cv2.getTrackbarPos("EMA Alpha (%)", window_name)
                Config.ema_alpha = alpha_pos / 100.0
                blind_top_y = clamp_blind_top_y(cv2.getTrackbarPos("Kor Ust Y", window_name), frame.shape[0])

            mask, edges = threshold_frame(frame, threshold_value)
            road_mask = road_mask_frame(frame)
            mask = apply_top_blind_zone(mask, blind_top_y)
            edges = apply_top_blind_zone(edges, blind_top_y)
            road_mask = apply_top_blind_zone(road_mask, blind_top_y)
            mask = cv2.bitwise_or(mask, road_boundary_lane_mask(road_mask, blind_top_y))
            mask = apply_top_blind_zone(mask, blind_top_y)
            fit_result = fit_lane(mask, state, road_mask, blind_top_y)
            ghost_result = ghost_state.update(fit_result, frame.shape)
            now = time.time()
            fps = 1.0 / max(now - last, 1e-6)
            last = now
            state.fps_history.append(fps)
            fps_avg = float(np.mean(state.fps_history))

            original_debug = frame.copy()
            original_debug = warp_and_overlay(
                original_debug,
                mask,
                fit_result,
                ghost_result=ghost_result,
                blind_top_y=blind_top_y,
            )
            base_color_view = grayscale_threshold_view(frame, threshold_value, blind_top_y)
            color_view = draw_tracked_pair_on_color_view(base_color_view, fit_result, blind_top_y)
            shape_view = lane_pair_selection_view(frame, fit_result, blind_top_y)
            fit_view = lane_fit_view(mask, fit_result, ghost_result, base_color_view, blind_top_y)
            last_mosaic = make_mosaic(
                original_debug,
                color_view,
                shape_view,
                fit_view,
                fit_result,
                fps_avg,
                threshold_value,
                blind_top_y,
                source_frame_no,
                total_frames,
                ghost_result,
            )
            frame_no += 1

        if last_mosaic is None:
            continue

        if writer is not None and not paused:
            writer.write(last_mosaic)

        if not args.no_display:
            cv2.imshow(window_name, last_mosaic)
            key = cv2.waitKey(playback_delay if not paused else 0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("p"), ord(" ")):
                paused = not paused
            if key == ord("s"):
                path = os.path.join(args.snapshot_dir, f"mebotonom_{frame_no:06d}.png")
                cv2.imwrite(path, last_mosaic)
                print(f"Snapshot saved: {path}")

        if args.max_frames and frame_no >= args.max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Processed frames: {frame_no}")


if __name__ == "__main__":
    main()

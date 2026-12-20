#!/usr/bin/env python3
"""Live ROS2 Fly-Brain Water Bottle Detector + Bottle-Focused Binocular Distance Viewer.

Pipeline (100% connectome-constrained ONNX models):
  1. FlyBottleConnectomeNet (exports/fly_bottle_connectome.onnx) detects and localizes
     a water bottle on the 18x32 retinotopic Lobula/LPTC map.
  2. When detected, both stereo views perform a virtual foveal saccade to center the
     bottle and FlyStereoDepthV3 (exports/fly_stereo_depth_v3.onnx) computes the
     bottle's binocular distance.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.extend(['/opt/ros/jazzy/lib/python3.12/site-packages', '/usr/lib/python3/dist-packages'])

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32

ROOT = Path(__file__).resolve().parent.parent


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate image by (dx, dy) pixels with border replication (preserves stereo disparity)."""
    h, w = img.shape[:2]
    M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class FlyBottleLiveNode(Node):
    def __init__(self, bottle_onnx: Path, depth_onnx: Path, threshold: float, display: bool = True):
        super().__init__('fly_bottle_depth_node')
        self.pending = {}
        self.count = 0
        self.threshold = float(threshold)
        self.smooth_box = None
        self.smooth_dist = None
        self.hold_frames = 0

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.det_sess = ort.InferenceSession(str(bottle_onnx), sess_options=opts, providers=['CPUExecutionProvider'])
        self.dep_sess = ort.InferenceSession(str(depth_onnx), sess_options=opts, providers=['CPUExecutionProvider'])

        det_shape = self.det_sess.get_inputs()[0].shape
        self.det_h, self.det_w = int(det_shape[2]), int(det_shape[3])
        dep_shape = self.dep_sess.get_inputs()[0].shape
        self.dep_h, self.dep_w = int(dep_shape[2]), int(dep_shape[3])

        self.pub_det = self.create_publisher(Bool, '/fly_brain/bottle_detected', 10)
        self.pub_dist = self.create_publisher(Float32, '/fly_brain/bottle_distance_m', 10)

        self.player = None
        if display:
            self.player = subprocess.Popen(
                [
                    'ffplay',
                    '-loglevel', 'error',
                    '-window_title', 'Sinek Beyni - Su Sisesi Tespiti & Mesafe',
                    '-f', 'rawvideo',
                    '-pixel_format', 'bgr24',
                    '-video_size', '768x432',
                    '-framerate', '8',
                    '-i', '-',
                ],
                stdin=subprocess.PIPE,
            )

        for name in ('left_rect', 'right_rect', 'depth'):
            self.create_subscription(
                Image,
                '/gemstone/stereo/' + name,
                lambda msg, n=name: self.receive(n, msg),
                10,
            )
        self.get_logger().info(
            f'Loaded {bottle_onnx.name} ({self.det_w}x{self.det_h}, thr={self.threshold:.2f}) + '
            f'{depth_onnx.name} ({self.dep_w}x{self.dep_h})'
        )

    @staticmethod
    def _prep_rgb(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
        im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb.transpose(2, 0, 1)[None]

    def _detect_bottle(self, left_bgr: np.ndarray) -> tuple[float, tuple[float, float, float, float]]:
        inp = self._prep_rgb(left_bgr, self.det_w, self.det_h)
        obj_logits, box_wh = self.det_sess.run(None, {'rgb': inp})
        probs = 1.0 / (1.0 + np.exp(-np.clip(obj_logits[0, 0], -20.0, 20.0)))
        mh, mw = probs.shape
        idx = int(np.argmax(probs))
        iy, ix = divmod(idx, mw)
        score = float(probs[iy, ix])
        cx = (ix + 0.5) / mw
        cy = (iy + 0.5) / mh
        bw = float(np.clip(box_wh[0, 0, iy, ix], 0.05, 0.85))
        bh = float(np.clip(box_wh[0, 1, iy, ix], 0.10, 0.95))
        return score, (cx, cy, bw, bh)

    def _estimate_distance_at(self, left_bgr: np.ndarray, right_bgr: np.ndarray, cx: float, cy: float) -> float:
        # Virtual foveal saccade: shift both eyes equally to center the bottle on the binocular fovea
        l_small = cv2.resize(left_bgr, (self.dep_w, self.dep_h), interpolation=cv2.INTER_AREA)
        r_small = cv2.resize(right_bgr, (self.dep_w, self.dep_h), interpolation=cv2.INTER_AREA)

        dx = int(np.clip(round((0.5 - cx) * self.dep_w), -int(self.dep_w * 0.25), int(self.dep_w * 0.25)))
        dy = int(np.clip(round((0.5 - cy) * self.dep_h), -int(self.dep_h * 0.30), int(self.dep_h * 0.30)))
        if dx != 0 or dy != 0:
            l_small = shift_image(l_small, dx, dy)
            r_small = shift_image(r_small, dx, dy)

        l_in = cv2.cvtColor(l_small, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        r_in = cv2.cvtColor(r_small, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        log_d = float(self.dep_sess.run(None, {'left': l_in, 'right': r_in})[0][0])
        return float(np.exp(log_d))

    def receive(self, name: str, msg: Image):
        k = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        batch = self.pending.setdefault(k, {})
        if name == 'depth':
            batch[name] = np.frombuffer(msg.data, dtype='<f4').reshape(432, 768).copy()
        else:
            batch[name] = np.frombuffer(msg.data, dtype=np.uint8).reshape(432, 768, 3).copy()
        if len(self.pending) > 20:
            for key in sorted(self.pending)[:-10]:
                self.pending.pop(key, None)
        if len(batch) != 3:
            return

        left = batch['left_rect']
        right = batch['right_rect']
        depth = batch['depth']

        t0 = time.perf_counter()
        score, raw_box = self._detect_bottle(left)
        detected = score >= self.threshold

        if detected:
            if self.smooth_box is None:
                self.smooth_box = np.array(raw_box, dtype=np.float32)
            else:
                self.smooth_box = 0.55 * np.array(raw_box, dtype=np.float32) + 0.45 * self.smooth_box
            self.hold_frames = 3
        elif self.hold_frames > 0 and self.smooth_box is not None:
            self.hold_frames -= 1
            detected = True
        else:
            self.smooth_box = None
            self.smooth_dist = None

        frame = left.copy()
        bottle_dist = None
        sgbm_dist = None

        if detected and self.smooth_box is not None:
            cx, cy, bw, bh = [float(v) for v in self.smooth_box]
            raw_dist = self._estimate_distance_at(left, right, cx, cy)
            if np.isfinite(raw_dist):
                self.smooth_dist = raw_dist if self.smooth_dist is None else (0.6 * raw_dist + 0.4 * self.smooth_dist)
                bottle_dist = float(self.smooth_dist)

            x1 = int(np.clip((cx - bw * 0.5) * 768, 0, 767))
            y1 = int(np.clip((cy - bh * 0.5) * 432, 0, 431))
            x2 = int(np.clip((cx + bw * 0.5) * 768, 1, 767))
            y2 = int(np.clip((cy + bh * 0.5) * 432, 1, 431))

            # SGBM reference inside the inner 60% of the bottle box
            ix1 = int(x1 + (x2 - x1) * 0.2)
            ix2 = int(x2 - (x2 - x1) * 0.2)
            iy1 = int(y1 + (y2 - y1) * 0.2)
            iy2 = int(y2 - (y2 - y1) * 0.2)
            roi = depth[max(iy1, 0) : max(iy2, iy1 + 1), max(ix1, 0) : max(ix2, ix1 + 1)]
            valid = roi[np.isfinite(roi) & (roi > 0.2) & (roi < 7.5)]
            if len(valid) >= 40:
                sgbm_dist = float(np.median(valid))

            total_ms = (time.perf_counter() - t0) * 1000.0
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 80), 2)
            tag = f'SU SISESI %{score*100:.0f} | {bottle_dist:.2f} m' if bottle_dist is not None else f'SU SISESI %{score*100:.0f}'
            cv2.putText(frame, tag, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 80), 2)
            hud1 = f'SINEK: SU SISESI %{score*100:.0f} | MESAFE: {bottle_dist:.2f} m ({total_ms:.1f} ms)' if bottle_dist is not None else f'SINEK: SU SISESI %{score*100:.0f}'
            hud2 = f'SGBM REFERANS (sise): {sgbm_dist:.2f} m' if sgbm_dist is not None else 'SGBM REFERANS: yetersiz veri'
            cv2.putText(frame, hud1, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 80), 2)
            cv2.putText(frame, hud2, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            self.pub_det.publish(Bool(data=True))
            if bottle_dist is not None:
                self.pub_dist.publish(Float32(data=bottle_dist))
        else:
            total_ms = (time.perf_counter() - t0) * 1000.0
            cv2.putText(
                frame,
                f'SINEK: SU SISESI YOK (en yuksek %{score*100:.0f} | {total_ms:.1f} ms)',
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (0, 220, 255),
                2,
            )
            self.pub_det.publish(Bool(data=False))

        if self.player is not None and self.player.stdin is not None:
            try:
                self.player.stdin.write(frame.tobytes())
            except BrokenPipeError:
                self.player = None

        self.count += 1
        if self.count % 20 == 0:
            if detected and bottle_dist is not None:
                self.get_logger().info(f'BOTTLE %{score*100:.0f} | Fly: {bottle_dist:.2f}m | SGBM: {sgbm_dist}')
            else:
                self.get_logger().info(f'No bottle (max %{score*100:.0f})')
        self.pending.pop(k, None)

    def close(self):
        if self.player is not None:
            try:
                if self.player.stdin is not None:
                    self.player.stdin.close()
                self.player.wait(timeout=3)
            except Exception:
                self.player.kill()
            self.player = None


def main():
    default_thr = 0.25
    metrics_path = ROOT / 'docs/fly_bottle_metrics.json'
    if metrics_path.exists():
        try:
            m = json.loads(metrics_path.read_text(encoding='utf-8'))
            default_thr = float(m.get('validation', {}).get('thr', default_thr))
        except Exception:
            pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bottle-model', type=Path, default=ROOT / 'model/fly_bottle_connectome.onnx')
    p.add_argument('--depth-model', type=Path, default=ROOT / 'model/fly_stereo_depth_v3.onnx')
    p.add_argument('--threshold', type=float, default=default_thr)
    p.add_argument('--no-display', action='store_true')
    args = p.parse_args()

    rclpy.init()
    node = FlyBottleLiveNode(args.bottle_model, args.depth_model, args.threshold, display=not args.no_display)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

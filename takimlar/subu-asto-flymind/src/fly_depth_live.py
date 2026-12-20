#!/usr/bin/env python3
"""Compare binocular fly depth model (v3 ONNX) to live StereoSGBM reference."""

import argparse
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
from std_msgs.msg import Float32


class LiveDepth(Node):
    def __init__(self, model_path: Path, display: bool = True):
        super().__init__('fly_binocular_distance')
        self.pending = {}
        self.count = 0

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
        inp_shape = self.model.get_inputs()[0].shape  # [1, 3, H, W]
        self.in_h = int(inp_shape[2])
        self.in_w = int(inp_shape[3])
        self.model_label = model_path.stem

        self.pub = self.create_publisher(Float32, '/fly_brain/experimental_distance_m', 10)
        self.player = None
        if display:
            self.player = subprocess.Popen(
                [
                    'ffplay',
                    '-loglevel', 'error',
                    '-window_title', f'Sinek Beyni v3 - Canli Uzaklik ({self.in_w}x{self.in_h})',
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
        self.get_logger().info(f'Loaded {model_path.name} ({self.in_w}x{self.in_h})')

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(bgr, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb.transpose(2, 0, 1)[None]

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

        t0 = time.perf_counter()
        out = self.model.run(None, {'left': self._prep(batch['left_rect']), 'right': self._prep(batch['right_rect'])})
        infer_ms = (time.perf_counter() - t0) * 1000.0
        pred = float(np.exp(out[0][0]))
        if not np.isfinite(pred):
            self.pending.pop(k, None)
            return

        # Always publish fly-brain prediction independently of SGBM validity
        self.pub.publish(Float32(data=pred))

        roi = batch['depth'][186:246, 354:414]
        v = roi[np.isfinite(roi) & (roi > 0.2) & (roi < 7.5)]
        reference = float(np.median(v)) if len(v) >= 80 else None
        if reference is not None and float(np.median(np.abs(v - reference))) > 0.2 * reference:
            reference = None

        frame = batch['left_rect'].copy()
        cv2.rectangle(frame, (354, 186), (414, 246), (0, 255, 255), 2)
        net_text = f'SINEK v3: {pred:.2f} m ({infer_ms:.1f} ms)'
        cv2.putText(frame, net_text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        ref_text = f'STEREO SGBM: {reference:.2f} m' if reference is not None else 'STEREO SGBM: yetersiz veri'
        cv2.putText(frame, ref_text, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

        if self.player is not None and self.player.stdin is not None:
            try:
                self.player.stdin.write(frame.tobytes())
            except BrokenPipeError:
                self.player = None

        self.count += 1
        if self.count % 20 == 0:
            ref_str = f'{reference:.2f}m' if reference is not None else 'None'
            self.get_logger().info(f'Fly v3: {pred:.2f}m ({infer_ms:.1f}ms) | SGBM: {ref_str}')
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--model',
        type=Path,
        default=Path(__file__).resolve().parent.parent / 'model/fly_stereo_depth_v3.onnx',
    )
    p.add_argument('--no-display', action='store_true')
    args = p.parse_args()

    rclpy.init()
    n = LiveDepth(args.model, display=not args.no_display)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.close()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

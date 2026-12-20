#!/usr/bin/env python3
"""Collect synchronized stereo frames + depth while moving a water bottle in front of the camera."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

WIDTH, HEIGHT = 768, 432
SAVE_W, SAVE_H = 256, 144


class BottleCollector(Node):
    def __init__(self, out_dir: Path, interval: float, max_samples: int):
        super().__init__('fly_bottle_sample_collector')
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.max = max_samples
        self.cache = {}
        self.count = 0
        self.last = 0.0
        for name in ('left_rect', 'right_rect', 'depth'):
            self.create_subscription(
                Image,
                '/gemstone/stereo/' + name,
                lambda msg, n=name: self.receive(n, msg),
                10,
            )

    def receive(self, name: str, msg: Image):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        batch = self.cache.setdefault(key, {})
        if name == 'depth':
            batch[name] = np.frombuffer(msg.data, dtype='<f4').reshape(msg.height, msg.width).copy()
        else:
            batch[name] = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if len(self.cache) > 30:
            for k in sorted(self.cache)[:-15]:
                self.cache.pop(k, None)
        if len(batch) != 3 or time.monotonic() - self.last < self.interval:
            return

        self.count += 1
        self.last = time.monotonic()
        left_s = cv2.resize(batch['left_rect'], (SAVE_W, SAVE_H), interpolation=cv2.INTER_AREA)
        right_s = cv2.resize(batch['right_rect'], (SAVE_W, SAVE_H), interpolation=cv2.INTER_AREA)
        depth_s = cv2.resize(batch['depth'], (SAVE_W, SAVE_H), interpolation=cv2.INTER_NEAREST).astype(np.float32)

        valid = depth_s[np.isfinite(depth_s) & (depth_s > 0.2) & (depth_s < 7.5)]
        near_p15 = float(np.percentile(valid, 15)) if len(valid) > 50 else float('nan')

        np.savez_compressed(
            self.out / f'{time.time_ns()}.npz',
            left=left_s,
            right=right_s,
            depth=depth_s,
        )
        print(f'bottle sample {self.count}/{self.max} | near15%={near_p15:.2f}m', flush=True)
        if self.count >= self.max:
            rclpy.shutdown()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('outputs/bottle_real_samples'))
    p.add_argument('--interval', type=float, default=0.65)
    p.add_argument('--max-samples', type=int, default=60)
    a = p.parse_args()

    rclpy.init()
    node = BottleCollector(a.output, a.interval, a.max_samples)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

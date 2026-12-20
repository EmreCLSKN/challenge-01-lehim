#!/usr/bin/env python3
"""Display one Gemstone raw camera stream with provisional orange-ball detection."""
import argparse
import subprocess
import sys
import cv2
import numpy as np


def detect(frame, hue_min=3, hue_max=28, min_area=120):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (hue_min, 90, 55), (hue_max, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < min_area or perimeter == 0:
            continue
        circularity = 4 * np.pi * area / perimeter ** 2
        (_, _), radius = cv2.minEnclosingCircle(contour)
        if circularity >= 0.42 and area / (np.pi * radius * radius) >= 0.48:
            candidates.append((area, contour))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def render_bayer(raw):
    # The sensor's red test pattern measured red at the top-left photosite.
    # OpenCV's four-letter RGGB constant produces BGR output in that case.
    linear = np.maximum(raw.astype(np.int32) - 64, 0).astype(np.uint16)
    rgb = cv2.cvtColor(linear, cv2.COLOR_BayerRGGB2BGR).astype(np.float32) / 959.0
    rgb = cv2.resize(rgb, (768, 432), interpolation=cv2.INTER_AREA)
    sample = rgb[::4, ::4]
    valid = (sample.max(axis=2) < 0.92) & (sample.min(axis=2) > 0.005)
    if valid.sum() >= 64:
        means = np.mean(sample[valid], axis=0)
        gains = np.clip(means[1] / np.maximum(means, 0.01), 0.5, 3.0)
        rgb *= gains
    # A fixed tone curve avoids chasing brightly colored objects frame by frame.
    rgb = np.clip(rgb * 2.0, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / 2.2)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--socket', required=True)
    p.add_argument('--video', type=int, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--hue-min', type=int, default=3)
    p.add_argument('--hue-max', type=int, default=28)
    args = p.parse_args()
    cmd = ['ssh', '-S', args.socket, 'gemstone@192.168.7.2',
           'export LD_LIBRARY_PATH=$HOME/fly-brain-vision/v4l/usr/lib/aarch64-linux-gnu; '
           f'exec $HOME/fly-brain-vision/v4l/usr/bin/v4l2-ctl -d /dev/video{args.video} --stream-mmap --stream-to=-']
    camera = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    player = subprocess.Popen(['ffplay', '-loglevel', 'error', '-window_title', args.name,
        '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '768x432',
        '-framerate', '8', '-i', '-'], stdin=subprocess.PIPE)
    frame_size = 1536 * 864 * 2
    try:
        while player.poll() is None:
            data = camera.stdout.read(frame_size)
            if len(data) != frame_size:
                raise EOFError('Camera stream ended')
            raw = np.frombuffer(data, dtype='<u2').reshape(864, 1536)
            frame = render_bayer(raw)
            contour = detect(frame, args.hue_min, args.hue_max)
            if contour is not None:
                (x, y), radius = cv2.minEnclosingCircle(contour)
                cv2.circle(frame, (round(x), round(y)), round(radius), (0, 255, 0), 2)
                cv2.putText(frame, 'TURUNCU ADAY', (max(0, round(x-radius)), max(20, round(y-radius)-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, 'TURUNCU ARANIYOR', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)
            player.stdin.write(frame.tobytes())
    except (EOFError, BrokenPipeError, KeyboardInterrupt) as exc:
        print(str(exc), file=sys.stderr)
    finally:
        camera.terminate()
        if player.stdin:
            player.stdin.close()
        player.wait(timeout=5)


if __name__ == '__main__':
    main()

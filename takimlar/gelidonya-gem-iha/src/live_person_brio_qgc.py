"""Logitech BRIO -> TIDL YOLOX person detector -> QGroundControl RTP/H.264."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def decode_detections(dets, labels, width: int, height: int, threshold: float):
    """Convert the exported YOLOX [x1,y1,x2,y2,score] boxes to camera pixels."""
    import numpy as np

    boxes = np.asarray(dets)[0]
    classes = np.asarray(labels)[0]
    if boxes.ndim != 2 or boxes.shape[1] != 5 or len(classes) != len(boxes):
        raise ValueError(f"Unexpected model outputs: {np.shape(dets)}, {np.shape(labels)}")
    sx, sy = width / 640.0, height / 640.0
    found = []
    for box, label in zip(boxes, classes):
        score = float(box[4])
        if int(label) != 0 or score < threshold or not np.isfinite(box).all():
            continue
        x1 = max(0, min(width - 1, round(float(box[0]) * sx)))
        y1 = max(0, min(height - 1, round(float(box[1]) * sy)))
        x2 = max(0, min(width - 1, round(float(box[2]) * sx)))
        y2 = max(0, min(height - 1, round(float(box[3]) * sy)))
        if x2 > x1 and y2 > y1:
            found.append(((x1, y1, x2, y2), score))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/home/gemstone/person_yolox_s_lite_sdk11"))
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--host", required=True, help="Windows Wi-Fi IPv4 address")
    parser.add_argument("--port", type=int, default=5602)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--preprocess", choices=("opencv-dnn", "original"),
                        default="opencv-dnn",
                        help="Fused OpenCV BGR resize/cast/layout or original NumPy path")
    parser.add_argument("--cpus", default="2,3", help="Linux CPU cores reserved for the host process")
    parser.add_argument("--cv-threads", type=int, default=1,
                        help="OpenCV worker threads for resize (default: 1)")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 1 <= args.port <= 65535:
        parser.error("Invalid confidence or UDP port")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        parser.error("Width, height, and fps must be positive")
    if args.cv_threads < 1:
        parser.error("--cv-threads must be positive")
    if args.cpus:
        os.sched_setaffinity(0, {int(core) for core in args.cpus.split(",")})

    import cv2
    import gi
    import numpy as np
    import onnxruntime as ort

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    model = args.model.resolve()
    onnx = model / "model/person_yolox_s_lite.onnx"
    prototxt = model / "model/person_yolox_s_lite.prototxt"
    artifacts = model / "artifacts"
    for path in (onnx, prototxt, artifacts / "subgraph_0_tidl_net.bin"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(args.device).exists():
        raise FileNotFoundError(f"Camera device missing: {args.device}")
    if "TIDLExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("TIDLExecutionProvider missing; load /opt/t3-edgeai-env")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx), sess_options=options,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{
            "artifacts_folder": str(artifacts),
            "object_detection:meta_layers_names_list": str(prototxt),
            "object_detection:meta_arch_type": "6",
        }, {}],
    )
    if [out.name for out in session.get_outputs()] != ["dets", "labels"]:
        raise RuntimeError("Expected YOLOX dets/labels outputs")
    inp = session.get_inputs()[0]
    if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)":
        raise RuntimeError(f"Unexpected model input: {inp.name} {inp.shape} {inp.type}")
    print("TIDL session ready; opening BRIO camera", flush=True)

    cv2.setNumThreads(args.cv_threads)
    print(f"OpenCV threads={cv2.getNumThreads()} CPU affinity={sorted(os.sched_getaffinity(0))}", flush=True)
    Gst.init(None)
    w, h, fps = args.width, args.height, args.fps
    capture_desc = (
        f"v4l2src device={args.device} io-mode=mmap ! "
        f"video/x-raw,format=NV12,width={w},height={h},framerate={fps}/1,colorimetry=2:4:5:1 ! "
        "queue max-size-buffers=2 leaky=downstream ! videoconvert ! "
        f"video/x-raw,format=BGR,width={w},height={h} ! "
        "appsink name=frames emit-signals=false max-buffers=1 drop=true sync=false"
    )
    output_desc = (
        "appsrc name=annotated is-live=true format=time block=false ! "
        "queue max-size-buffers=2 leaky=downstream ! videoconvert ! "
        f"video/x-raw,format=NV12,width={w},height={h} ! "
        "v4l2h264enc extra-controls=\"controls, frame_level_rate_control_enable=1, "
        "video_bitrate=4000000, video_gop_size=30\" ! "
        "h264parse ! rtph264pay config-interval=1 pt=96 ! "
        f"udpsink host={args.host} port={args.port} sync=false"
    )
    capture = Gst.parse_launch(capture_desc)
    output = Gst.parse_launch(output_desc)
    sink = capture.get_by_name("frames")
    source = output.get_by_name("annotated")
    source.set_property("caps", Gst.Caps.from_string(
        f"video/x-raw,format=BGR,width={w},height={h},framerate={fps}/1"
    ))
    started = time.monotonic()
    count = 0
    window_started = started
    stage_ms = {name: 0.0 for name in ("capture", "preprocess", "resize", "tensor", "tidl", "draw", "send")}
    try:
        if capture.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Camera pipeline failed to start")
        if output.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Video output pipeline failed to start")
        while True:
            for pipeline, name in ((capture, "camera"), (output, "encoder")):
                message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if message:
                    if message.type == Gst.MessageType.ERROR:
                        error, detail = message.parse_error()
                        raise RuntimeError(f"{name}: {error}; {detail}")
                    raise RuntimeError(f"{name}: unexpected end of stream")
            stage_start = time.monotonic()
            sample = sink.emit("try-pull-sample", Gst.SECOND)
            if sample is None:
                continue
            buffer = sample.get_buffer()
            ok, mapped = buffer.map(Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError("Cannot read camera frame")
            try:
                expected = w * h * 3
                if mapped.size != expected:
                    raise RuntimeError(f"BGR frame has {mapped.size} bytes; expected {expected}")
                frame = np.frombuffer(mapped.data, dtype=np.uint8).reshape(h, w, 3).copy()
            finally:
                buffer.unmap(mapped)
            stage_ms["capture"] += (time.monotonic() - stage_start) * 1000

            # BGR 0..255, direct 640x640 resize, float32 NCHW.
            stage_start = time.monotonic()
            if args.preprocess == "opencv-dnn":
                tensor = cv2.dnn.blobFromImage(
                    frame, scalefactor=1.0, size=(640, 640), mean=(0, 0, 0),
                    swapRB=False, crop=False, ddepth=cv2.CV_32F,
                )
            else:
                part_start = time.monotonic()
                resized = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)
                stage_ms["resize"] += (time.monotonic() - part_start) * 1000
                part_start = time.monotonic()
                tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
                stage_ms["tensor"] += (time.monotonic() - part_start) * 1000
            stage_ms["preprocess"] += (time.monotonic() - stage_start) * 1000
            stage_start = time.monotonic()
            dets, labels = session.run(None, {inp.name: tensor})
            stage_ms["tidl"] += (time.monotonic() - stage_start) * 1000
            stage_start = time.monotonic()
            predictions = decode_detections(dets, labels, w, h, args.confidence)
            for (x1, y1, x2, y2), score in predictions:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"person {score:.2f}", (x1, max(20, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            stage_ms["draw"] += (time.monotonic() - stage_start) * 1000
            stage_start = time.monotonic()
            data = frame.tobytes()
            outgoing = Gst.Buffer.new_allocate(None, len(data), None)
            outgoing.fill(0, data)
            outgoing.pts = int((time.monotonic() - started) * Gst.SECOND)
            outgoing.duration = Gst.util_uint64_scale(1, Gst.SECOND, fps)
            if source.emit("push-buffer", outgoing) != Gst.FlowReturn.OK:
                raise RuntimeError("H.264 encoder rejected frame")
            stage_ms["send"] += (time.monotonic() - stage_start) * 1000
            count += 1
            if count % 30 == 0:
                now = time.monotonic()
                summary = " ".join(f"{name}_ms={total / 30:.0f}"
                                   for name, total in stage_ms.items())
                print(f"frames={count} current_fps={30 / (now - window_started):.1f} "
                      f"{summary} last_frame_persons={len(predictions)}", flush=True)
                window_started = now
                stage_ms = dict.fromkeys(stage_ms, 0.0)
    except KeyboardInterrupt:
        print("Stopping stream", flush=True)
    finally:
        capture.set_state(Gst.State.NULL)
        output.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()

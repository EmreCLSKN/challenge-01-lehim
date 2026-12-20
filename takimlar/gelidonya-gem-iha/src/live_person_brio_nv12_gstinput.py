"""NV12 video stream with the proven GStreamer BGR model conversion."""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def check_bus(pipeline, name, Gst):
    message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
    if message is None:
        return
    if message.type == Gst.MessageType.ERROR:
        error, details = message.parse_error()
        raise RuntimeError(f"{name}: {error}; {details}")
    raise RuntimeError(f"{name}: unexpected end of stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=5602)
    parser.add_argument("--device", default="/dev/video2")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent.parent / "model/person_yolox_s_lite_sdk11")
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--cpus", default="0,1", help="Linux CPU affinity; ArduCopter uses 2,3")
    parser.add_argument("--cv-threads", type=int, default=2)
    parser.add_argument("--max-box-age", type=float, default=0.4,
                        help="Maximum age in seconds of boxes drawn on a live frame")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 <= args.confidence <= 1:
        parser.error("Invalid port or confidence")
    if args.cv_threads < 1 or args.max_box_age <= 0:
        parser.error("Invalid thread count or box age")
    try:
        cores = {int(item) for item in args.cpus.split(",")}
    except ValueError:
        parser.error("CPU affinity must contain numeric core IDs")
    if not cores or not cores.issubset({0, 1}):
        parser.error("Only cores 0 and 1 are available; ArduCopter uses 2 and 3")
    os.sched_setaffinity(0, cores)

    import cv2
    import gi
    import numpy as np
    import onnxruntime as ort
    from live_person_brio_qgc import decode_detections

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    model = args.model.resolve()
    onnx = model / "model/person_yolox_s_lite.onnx"
    proto = model / "model/person_yolox_s_lite.prototxt"
    artifacts = model / "artifacts"
    for path in (onnx, proto, artifacts / "subgraph_0_tidl_net.bin"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(args.device).exists():
        raise FileNotFoundError(args.device)
    if "TIDLExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("TIDLExecutionProvider missing")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx), sess_options=options,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{
            "artifacts_folder": str(artifacts),
            "object_detection:meta_layers_names_list": str(proto),
            "object_detection:meta_arch_type": "6",
        }, {}],
    )
    inp = session.get_inputs()[0]
    if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)":
        raise RuntimeError(f"Unexpected model input: {inp.name} {inp.shape} {inp.type}")
    if [item.name for item in session.get_outputs()] != ["dets", "labels"]:
        raise RuntimeError("Unexpected model outputs")

    cv2.setNumThreads(args.cv_threads)
    print(f"TIDL ready; OpenCV threads={cv2.getNumThreads()} "
          f"CPU affinity={sorted(os.sched_getaffinity(0))}", flush=True)
    Gst.init(None)
    width, height, fps = 1280, 720, 30
    capture = Gst.parse_launch(
        f"v4l2src device={args.device} io-mode=mmap ! "
        f"video/x-raw,format=NV12,width={width},height={height},"
        "framerate=30/1,colorimetry=2:4:5:1 ! "
        "queue max-size-buffers=2 leaky=downstream ! "
        "appsink name=frames emit-signals=false max-buffers=1 drop=true sync=false"
    )
    output = Gst.parse_launch(
        "appsrc name=annotated is-live=true format=time block=false ! "
        "queue max-size-buffers=2 leaky=downstream ! videoconvert ! "
        f"video/x-raw,format=NV12,width={width},height={height} ! "
        "v4l2h264enc extra-controls=\"controls, frame_level_rate_control_enable=1, "
        "video_bitrate=4000000, video_gop_size=30\" ! "
        "h264parse name=encoded_parser ! rtph264pay config-interval=1 pt=96 ! "
        f"udpsink host={args.host} port={args.port} sync=false"
    )
    sink = capture.get_by_name("frames")
    source = output.get_by_name("annotated")
    source.set_property("caps", Gst.Caps.from_string(
        f"video/x-raw,format=NV12,width={width},height={height},"
        f"framerate={fps}/1,colorimetry=2:4:5:1"
    ))
    encoded_count = [0]

    def count_encoded(_pad, _info):
        encoded_count[0] += 1
        return Gst.PadProbeReturn.OK

    output.get_by_name("encoded_parser").get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, count_encoded
    )

    condition = threading.Condition()
    stop = threading.Event()
    state = {
        "frame": None, "frame_seq": 0, "boxes": [], "boxes_at": 0.0,
        "infer_count": 0, "pre_ms": 0.0, "tidl_ms": 0.0, "error": None,
    }

    def inference_worker():
        seen_seq = 0
        converter = Gst.parse_launch(
            "appsrc name=raw format=time is-live=false block=true "
            f"caps=video/x-raw,format=NV12,width={width},height={height},"
            "framerate=30/1,colorimetry=2:4:5:1 ! "
            "videoconvert ! "
            f"video/x-raw,format=BGR,width={width},height={height} ! "
            "appsink name=converted emit-signals=false max-buffers=1 sync=false"
        )
        try:
            if converter.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                check_bus(converter, "model color converter", Gst)
                raise RuntimeError("Model color converter did not start")
            raw_source = converter.get_by_name("raw")
            bgr_sink = converter.get_by_name("converted")
            while not stop.is_set():
                with condition:
                    condition.wait_for(lambda: stop.is_set() or state["frame_seq"] != seen_seq)
                    if stop.is_set():
                        return
                    frame = state["frame"]
                    seen_seq = state["frame_seq"]
                tick = time.monotonic()
                payload = frame.tobytes()
                raw = Gst.Buffer.new_allocate(None, len(payload), None)
                raw.fill(0, payload)
                raw.pts = seen_seq * Gst.SECOND // fps
                raw.duration = Gst.SECOND // fps
                if raw_source.emit("push-buffer", raw) != Gst.FlowReturn.OK:
                    check_bus(converter, "model color converter", Gst)
                    raise RuntimeError("Model color converter rejected a frame")
                bgr_sample = bgr_sink.emit("try-pull-sample", 2 * Gst.SECOND)
                if bgr_sample is None:
                    check_bus(converter, "model color converter", Gst)
                    raise RuntimeError("Model color converter produced no BGR frame")
                bgr_buffer = bgr_sample.get_buffer()
                ok, mapped = bgr_buffer.map(Gst.MapFlags.READ)
                if not ok:
                    raise RuntimeError("Cannot map model BGR frame")
                try:
                    expected = width * height * 3
                    if mapped.size != expected:
                        raise RuntimeError(f"BGR frame has {mapped.size} bytes; expected {expected}")
                    bgr = np.frombuffer(mapped.data, dtype=np.uint8).reshape(height, width, 3).copy()
                finally:
                    bgr_buffer.unmap(mapped)
                resized = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
                tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
                pre_ms = (time.monotonic() - tick) * 1000
                tick = time.monotonic()
                dets, labels = session.run(None, {inp.name: tensor})
                tidl_ms = (time.monotonic() - tick) * 1000
                boxes = decode_detections(dets, labels, width, height, args.confidence)
                with condition:
                    state["boxes"] = boxes
                    state["boxes_at"] = time.monotonic()
                    state["infer_count"] += 1
                    state["pre_ms"] += pre_ms
                    state["tidl_ms"] += tidl_ms
        except Exception as error:
            with condition:
                state["error"] = error
            stop.set()
        finally:
            converter.set_state(Gst.State.NULL)

    worker = threading.Thread(target=inference_worker, name="tidl-inference", daemon=True)
    started = window_started = time.monotonic()
    video_count = previous_infer_count = previous_encoded_count = 0
    send_ms = capture_ms = 0.0
    try:
        if capture.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Camera pipeline did not start")
        if output.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("H.264 pipeline did not start")
        worker.start()
        while True:
            check_bus(capture, "camera", Gst)
            check_bus(output, "encoder", Gst)
            with condition:
                if state["error"] is not None:
                    raise RuntimeError("Inference worker failed") from state["error"]
            tick = time.monotonic()
            sample = sink.emit("try-pull-sample", Gst.SECOND)
            if sample is None:
                continue
            buffer = sample.get_buffer()
            ok, mapped = buffer.map(Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError("Cannot map NV12 camera frame")
            try:
                expected = width * height * 3 // 2
                if mapped.size != expected:
                    raise RuntimeError(f"NV12 frame has {mapped.size} bytes; expected {expected}")
                frame = np.frombuffer(mapped.data, dtype=np.uint8).reshape(height * 3 // 2, width).copy()
            finally:
                buffer.unmap(mapped)
            capture_ms += (time.monotonic() - tick) * 1000

            with condition:
                state["frame"] = frame
                state["frame_seq"] += 1
                condition.notify()
                boxes = state["boxes"]
                age = time.monotonic() - state["boxes_at"]
            if age > args.max_box_age:
                boxes = []
            if boxes:
                frame = frame.copy()  # Keep the worker's raw frame unchanged.
                luma = frame[:height]
                for (x1, y1, x2, y2), score in boxes:
                    cv2.rectangle(luma, (x1, y1), (x2, y2), 235, 2)
                    cv2.putText(luma, f"person {score:.2f}", (x1, max(20, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, 235, 2)
            tick = time.monotonic()
            data = frame.tobytes()
            outgoing = Gst.Buffer.new_allocate(None, len(data), None)
            outgoing.fill(0, data)
            outgoing.pts = int((time.monotonic() - started) * Gst.SECOND)
            outgoing.duration = Gst.util_uint64_scale(1, Gst.SECOND, fps)
            if source.emit("push-buffer", outgoing) != Gst.FlowReturn.OK:
                raise RuntimeError("Encoder rejected frame")
            send_ms += (time.monotonic() - tick) * 1000
            video_count += 1
            if video_count % 60 == 0:
                now = time.monotonic()
                with condition:
                    infer_count = state["infer_count"]
                    pre_ms = state["pre_ms"]
                    tidl_ms = state["tidl_ms"]
                    state["pre_ms"] = state["tidl_ms"] = 0.0
                inferred = infer_count - previous_infer_count
                encoded = encoded_count[0] - previous_encoded_count
                elapsed = now - window_started
                print(f"video_push_fps={60 / elapsed:.1f} encoded_fps={encoded / elapsed:.1f} "
                      f"detection_fps={inferred / elapsed:.1f} "
                      f"capture_ms={capture_ms / 60:.0f} pre_ms={pre_ms / max(inferred, 1):.0f} "
                      f"tidl_ms={tidl_ms / max(inferred, 1):.0f} "
                      f"send_ms={send_ms / 60:.0f} persons={len(boxes)} "
                      f"box_age_ms={age * 1000:.0f}", flush=True)
                window_started = now
                previous_infer_count = infer_count
                previous_encoded_count = encoded_count[0]
                capture_ms = send_ms = 0.0
    except KeyboardInterrupt:
        print("Stopping stream", flush=True)
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        if worker.is_alive():
            worker.join(timeout=2)
        capture.set_state(Gst.State.NULL)
        output.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()

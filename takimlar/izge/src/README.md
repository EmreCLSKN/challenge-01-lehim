# Frame processing

1. yolox.py places RGB content at the top left of a 640×640 input with padding 114. COCO class 19 uses score 0.40 and NMS IoU 0.65.
2. center_detector.py decodes local maxima at 0.35 from a 24×48 grid for a 384×192 grayscale input.
3. a0.py retains center boxes only below 0.50 IoU against all YOLOX boxes. Coordinates follow left, top, right, bottom.
4. preprocessing.py centers aspect-preserving grayscale crops on an 80×80 canvas padded with 127. Float32 normalization uses (pixel − 127.5) / 127.5.
5. posture.py maps logits to standing and lying probabilities in that order. evaluate.py runs the jury subtask.

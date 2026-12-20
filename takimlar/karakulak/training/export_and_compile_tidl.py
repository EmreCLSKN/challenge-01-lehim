"""Export KarakulakRetinexNet to static ONNX and compile/emulate with TI TIDL 11.0 (AM67A/J722S).

Each TIDL compile and host-emulation invocation runs in an isolated subprocess so TI's TIOVX/C7x
shared memory initializes cleanly once per process (matching TI edgeai-tidl-tools onnxrt_ep.py).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TEAM_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TEAM_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def export_onnx(onnx_path: Path, height: int, width: int, checkpoint: Path | None) -> None:
    import onnx
    import torch
    from karakulak_retinex import KarakulakRetinexNet, count_parameters

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = KarakulakRetinexNet().eval()
    if checkpoint is not None:
        ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"[EXPORT] Loaded trained checkpoint: {checkpoint}", flush=True)

    dummy = torch.rand(1, 3, height, width, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    onnx.shape_inference.infer_shapes_path(str(onnx_path), str(onnx_path))

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    op_counts: dict[str, int] = {}
    for node in m.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    print(f"[EXPORT] Saved static ONNX: {onnx_path}", flush=True)
    print(f"[EXPORT] Trainable params: {count_parameters(model):,}", flush=True)
    print(f"[EXPORT] Input shape: [1, 3, {height}, {width}] | Total ONNX nodes: {len(m.graph.node)}", flush=True)
    print(f"[EXPORT] Op breakdown: {dict(sorted(op_counts.items()))}", flush=True)


def find_16bit_candidates(onnx_path: Path) -> tuple[str, str]:
    """Select post-fusion Conv output tensors (not immediately followed by Relu) for 16-bit mixed precision."""
    import onnx

    m = onnx.load(str(onnx_path))
    relu_inputs = {inp for n in m.graph.node if n.op_type == "Relu" for inp in n.input}
    non_fused_conv_outs = [
        n.output[0]
        for n in m.graph.node
        if n.op_type == "Conv" and n.output and n.output[0] not in relu_inputs
    ]

    preferred_substrings = ["gain_head_2", "res_head_2", "out_conv", "hf_out", "fuse.3"]
    selected: list[str] = []
    for sub in preferred_substrings:
        for name in non_fused_conv_outs:
            if sub in name and name not in selected:
                selected.append(name)
                break

    if not selected:
        selected = non_fused_conv_outs[-3:]

    # Join with NO spaces so TIDL parses every tensor name cleanly
    return ",".join(selected), ",".join(selected)


def load_image_nchw(path: Path, height: int, width: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])


def make_calib_images(num_frames: int, height: int, width: int, calib_dir: Path | None, seed: int = 42) -> list[np.ndarray]:
    if calib_dir is not None and calib_dir.is_dir():
        files = sorted(p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if files:
            idx = np.linspace(0, len(files) - 1, min(num_frames, len(files)), dtype=int)
            return [load_image_nchw(files[int(i)], height, width) for i in idx]

    rng = np.random.default_rng(seed)
    frames = []
    for i in range(num_frames):
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, height, dtype=np.float32),
            np.linspace(0.0, 1.0, width, dtype=np.float32),
            indexing="ij",
        )
        base = 0.03 + 0.14 * np.stack(
            [
                0.5 + 0.5 * np.sin(6.0 * xx + i),
                0.5 + 0.5 * np.cos(5.0 * yy + i),
                0.5 * (xx + yy),
            ],
            axis=0,
        )
        noise = rng.normal(0.0, 0.015, size=base.shape).astype(np.float32)
        frames.append(np.clip(base + noise, 0.0, 1.0)[None, ...].astype(np.float32))
    return frames


def load_val_pairs(val_dir: Path | None, height: int, width: int, max_samples: int = 20) -> list[tuple[np.ndarray, np.ndarray]]:
    if val_dir is None or not val_dir.is_dir():
        return []
    inp_dir = val_dir / "Input"
    gt_dir = val_dir / "GT"
    if not inp_dir.is_dir() or not gt_dir.is_dir():
        return []
    files = sorted(p for p in inp_dir.iterdir() if p.is_file() and (gt_dir / p.name).is_file())
    if not files:
        return []
    idx = np.linspace(0, len(files) - 1, min(max_samples, len(files)), dtype=int)
    pairs = []
    for i in idx:
        p = files[int(i)]
        pairs.append((load_image_nchw(p, height, width), load_image_nchw(gt_dir / p.name, height, width)))
    return pairs


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def _gaussian_blur_2d(img: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Separable 2D reflection-padded convolution for pure-NumPy SSIM."""
    pad = len(kernel_1d) // 2
    tmp = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    horiz = np.apply_along_axis(lambda m: np.convolve(m, kernel_1d, mode="valid"), axis=1, arr=tmp)
    tmp2 = np.pad(horiz, ((pad, pad), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda m: np.convolve(m, kernel_1d, mode="valid"), axis=0, arr=tmp2)


def compute_ssim(pred_nchw: np.ndarray, gt_nchw: np.ndarray) -> float:
    coords = np.arange(11, dtype=np.float32) - 5.0
    k1d = np.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    k1d = (k1d / k1d.sum()).astype(np.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    vals = []
    for c in range(3):
        x = pred_nchw[0, c]
        y = gt_nchw[0, c]
        mu_x = _gaussian_blur_2d(x, k1d)
        mu_y = _gaussian_blur_2d(y, k1d)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x_sq = _gaussian_blur_2d(x * x, k1d) - mu_x_sq
        sig_y_sq = _gaussian_blur_2d(y * y, k1d) - mu_y_sq
        sig_xy = _gaussian_blur_2d(x * y, k1d) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x_sq + mu_y_sq + c1) * (sig_x_sq + sig_y_sq + c2)
        vals.append(float(np.mean(num / (den + 1e-8))))
    return float(np.mean(vals))


def get_input_hw(onnx_path: Path) -> tuple[int, int]:
    import onnx

    m = onnx.load(str(onnx_path))
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    return int(dims[2]), int(dims[3])


def compile_one(
    onnx_path: Path,
    artifacts_dir: Path,
    mode_name: str,
    tensor_bits: int,
    out16: str,
    param16: str,
    calib_dir: Path | None,
    calib_frames_count: int = 16,
    debug_level: int = 1,
) -> None:
    import onnxruntime as ort

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH", "")
    if not tidl_tools_path or not Path(tidl_tools_path).is_dir():
        raise RuntimeError(f"TIDL_TOOLS_PATH is not set or invalid: {tidl_tools_path!r}")

    h, w = get_input_hw(onnx_path)
    calib_frames = make_calib_images(num_frames=calib_frames_count, height=h, width=w, calib_dir=calib_dir)

    if artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    so = ort.SessionOptions()
    so.log_severity_level = 2

    compile_opts = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(artifacts_dir),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": tensor_bits,
        "debug_level": debug_level,
        "max_num_subgraphs": 16,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib_frames),
        "advanced_options:calibration_iterations": 10,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:inference_mode": 0,
        "advanced_options:num_cores": 1,
    }
    if out16:
        compile_opts["advanced_options:output_feature_16bit_names_list"] = out16
    if param16:
        compile_opts["advanced_options:params_16bit_names_list"] = param16

    print(
        f"\n=== [{mode_name}] Compiling ONNX -> TIDL (tensor_bits={tensor_bits}, calib_frames={len(calib_frames)}) ===",
        flush=True,
    )
    sess_comp = ort.InferenceSession(
        str(onnx_path),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_opts, {}],
        sess_options=so,
    )
    in_name = sess_comp.get_inputs()[0].name
    for frame in calib_frames:
        sess_comp.run(None, {in_name: frame})

    subgraph_bins = sorted(artifacts_dir.glob("*tidl_net.bin"))
    all_files = sorted(p.name for p in artifacts_dir.iterdir())
    print(
        f"[{mode_name}] Artifacts count: {len(all_files)} | TIDL subgraphs (*tidl_net.bin): {len(subgraph_bins)}",
        flush=True,
    )
    for b in subgraph_bins:
        print(f"  - {b.name} ({b.stat().st_size / 1024:.1f} KiB)", flush=True)


def infer_one(onnx_path: Path, artifacts_dir: Path, mode_name: str, val_dir: Path | None, val_limit: int) -> None:
    import onnxruntime as ort

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH", "")
    if not tidl_tools_path or not Path(tidl_tools_path).is_dir():
        raise RuntimeError(f"TIDL_TOOLS_PATH is not set or invalid: {tidl_tools_path!r}")

    h, w = get_input_hw(onnx_path)
    pairs = load_val_pairs(val_dir, h, w, max_samples=val_limit)

    so = ort.SessionOptions()
    so.log_severity_level = 2

    if not pairs:
        test_input = make_calib_images(num_frames=1, height=h, width=w, calib_dir=None, seed=99)[0]
        sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess_cpu.get_inputs()[0].name
        ref_out = sess_cpu.run(None, {in_name: test_input})[0]
        del sess_cpu

        sess_run = ort.InferenceSession(
            str(onnx_path),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"tidl_tools_path": tidl_tools_path, "artifacts_folder": str(artifacts_dir), "platform": "J7", "version": "7.2", "debug_level": 0}, {}],
            sess_options=so,
        )
        tidl_out = sess_run.run(None, {in_name: test_input})[0]
        abs_err = np.abs(ref_out - tidl_out)
        print(
            f"[{mode_name}] Synthetic Host-Emulation vs FP32 -> MeanAbsErr: {abs_err.mean():.5f} | Quant PSNR: {compute_psnr(tidl_out, ref_out):.2f} dB",
            flush=True,
        )
        return

    # Evaluate FP32 CPU reference + Raw baseline
    sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess_cpu.get_inputs()[0].name
    fp32_outs = [np.clip(sess_cpu.run(None, {in_name: inp})[0], 0.0, 1.0) for inp, _ in pairs]
    del sess_cpu

    raw_psnrs = [compute_psnr(inp, gt) for inp, gt in pairs]
    raw_ssims = [compute_ssim(inp, gt) for inp, gt in pairs]
    fp32_psnrs = [compute_psnr(out, gt) for out, (_, gt) in zip(fp32_outs, pairs)]
    fp32_ssims = [compute_ssim(out, gt) for out, (_, gt) in zip(fp32_outs, pairs)]

    # Evaluate TIDL host emulation
    sess_run = ort.InferenceSession(
        str(onnx_path),
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[
            {
                "tidl_tools_path": tidl_tools_path,
                "artifacts_folder": str(artifacts_dir),
                "platform": "J7",
                "version": "7.2",
                "debug_level": 0,
            },
            {},
        ],
        sess_options=so,
    )
    tidl_psnrs, tidl_ssims, quant_psnrs, maes = [], [], [], []
    for (inp, gt), fp_out in zip(pairs, fp32_outs):
        tidl_out = np.clip(sess_run.run(None, {in_name: inp})[0], 0.0, 1.0)
        tidl_psnrs.append(compute_psnr(tidl_out, gt))
        tidl_ssims.append(compute_ssim(tidl_out, gt))
        quant_psnrs.append(compute_psnr(tidl_out, fp_out))
        maes.append(float(np.mean(np.abs(tidl_out - fp_out))))

    print(
        f"\n=== [{mode_name}] Validation Summary ({len(pairs)} images @ {h}x{w}) ===\n"
        f"  Raw Dark Input : PSNR={np.mean(raw_psnrs):.2f} dB | SSIM={np.mean(raw_ssims):.4f}\n"
        f"  FP32 ONNX CPU  : PSNR={np.mean(fp32_psnrs):.2f} dB | SSIM={np.mean(fp32_ssims):.4f}\n"
        f"  TIDL {mode_name:11s}: PSNR={np.mean(tidl_psnrs):.2f} dB | SSIM={np.mean(tidl_ssims):.4f} "
        f"(vs FP32 MAE={np.mean(maes):.5f}, QuantPSNR={np.mean(quant_psnrs):.2f} dB)",
        flush=True,
    )


def run_step_subprocess(args_list: list[str]) -> None:
    subprocess.run([sys.executable, __file__, *args_list], check=True)


def compile_main(
    onnx_path: Path,
    artifacts_root: Path,
    calib_dir: Path | None,
    val_dir: Path | None,
    val_limit: int,
    calib_frames: int,
    skip_existing: bool,
    include_full16: bool,
) -> None:
    import onnx
    import onnxruntime as ort

    print("[TIDL] Available ORT providers:", ort.get_available_providers(), flush=True)
    m = onnx.load(str(onnx_path))
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    print(f"[TIDL] Loaded ONNX: {onnx_path} | Input: {dims} | Nodes: {len(m.graph.node)}", flush=True)

    out16, param16 = find_16bit_candidates(onnx_path)
    print(f"[MIXED] 16-bit candidate tensors: {out16}", flush=True)

    runs = [
        ("INT8", artifacts_root / "int8", 8, "", ""),
        ("MIXED_INT16", artifacts_root / "mixed_int16", 8, out16, param16),
    ]
    if include_full16:
        runs.append(("FULL_INT16", artifacts_root / "int16", 16, "", ""))

    for mode_name, art_dir, bits, o16, p16 in runs:
        has_bins = art_dir.is_dir() and any(art_dir.glob("*tidl_net.bin"))
        if skip_existing and has_bins:
            print(f"\n=== [{mode_name}] Reusing existing compiled artifacts in {art_dir} ===", flush=True)
        else:
            cmd = [
                "--mode", "compile",
                "--subcmd", "compile-one",
                "--onnx", str(onnx_path),
                "--artifacts-dir", str(art_dir),
                "--mode-name", mode_name,
                "--tensor-bits", str(bits),
                "--out16", o16,
                "--param16", p16,
                "--calib-frames", str(calib_frames),
            ]
            if calib_dir is not None:
                cmd.extend(["--calib-dir", str(calib_dir)])
            run_step_subprocess(cmd)

        infer_cmd = [
            "--mode", "compile",
            "--subcmd", "infer-one",
            "--onnx", str(onnx_path),
            "--artifacts-dir", str(art_dir),
            "--mode-name", mode_name,
            "--val-limit", str(val_limit),
        ]
        if val_dir is not None:
            infer_cmd.extend(["--val-dir", str(val_dir)])
        run_step_subprocess(infer_cmd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["export", "compile", "all"], required=True)
    parser.add_argument("--subcmd", choices=["orchestrate", "compile-one", "infer-one"], default="orchestrate")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--artifacts-root", type=Path, default=Path("/tmp/karakulak_core0_artifacts"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--calib-dir", type=Path, default=None)
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--calib-frames", type=int, default=16)
    parser.add_argument("--val-limit", type=int, default=20)
    parser.add_argument("--mode-name", type=str, default="INT8")
    parser.add_argument("--tensor-bits", type=int, default=8)
    parser.add_argument("--out16", type=str, default="")
    parser.add_argument("--param16", type=str, default="")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--include-full16", action="store_true")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=512)
    args = parser.parse_args()

    if args.subcmd == "compile-one":
        assert args.artifacts_dir is not None
        compile_one(
            args.onnx, args.artifacts_dir, args.mode_name, args.tensor_bits,
            args.out16, args.param16, args.calib_dir, args.calib_frames,
        )
        return
    if args.subcmd == "infer-one":
        assert args.artifacts_dir is not None
        infer_one(args.onnx, args.artifacts_dir, args.mode_name, args.val_dir, args.val_limit)
        return

    if args.mode in ("export", "all"):
        export_onnx(args.onnx, args.height, args.width, args.checkpoint)
    if args.mode in ("compile", "all"):
        compile_main(
            args.onnx, args.artifacts_root, args.calib_dir, args.val_dir,
            args.val_limit, args.calib_frames, args.skip_existing, args.include_full16,
        )


if __name__ == "__main__":
    main()

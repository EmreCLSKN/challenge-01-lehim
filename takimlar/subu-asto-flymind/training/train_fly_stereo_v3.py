#!/usr/bin/env python3
"""Train and export connectome-constrained FlyStereoDepthV3 on all collected stereo sessions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fly_stereo_depth_v3 import (
    FB_PX,
    FlyStereoDepthV3,
    FoldedFlyStereoDepthV3Edge,
    GRID_H,
    GRID_W,
    IN_H,
    IN_W,
)

FB_PX_128 = FB_PX


def load_files(files: list[Path]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lefts, rights, depths = [], [], []
    for f in files:
        a = np.load(f)
        for key, out in (("left", lefts), ("right", rights)):
            im = a[key]
            if im.shape[:2] != (IN_H, IN_W):
                im = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            out.append(rgb.transpose(2, 0, 1))
        depths.append(float(a["depth_m"]))
    return (
        torch.tensor(np.stack(lefts), dtype=torch.float32),
        torch.tensor(np.stack(rights), dtype=torch.float32),
        torch.tensor(depths, dtype=torch.float32),
    )


def compute_sample_weights(depths: torch.Tensor) -> torch.Tensor:
    """Balance sampling across log-depth bins so static-scene clusters do not dominate."""
    log_z = depths.log().numpy()
    edges = np.linspace(np.log(0.45), np.log(7.5), 11)
    bin_ids = np.clip(np.digitize(log_z, edges) - 1, 0, len(edges) - 2)
    counts = np.bincount(bin_ids, minlength=len(edges) - 1).astype(np.float64)
    w = 1.0 / np.maximum(counts[bin_ids], 1.0)
    w = w / w.sum()
    return torch.tensor(w, dtype=torch.float32)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    s1 = sorted((ROOT / "outputs/stereo_depth_samples").glob("*.npz"))
    s2 = sorted((ROOT / "outputs/stereo_depth_samples_v2").glob("*.npz"))
    sf = sorted((ROOT / "outputs/stereo_depth_samples_far").glob("*.npz"))

    # Contiguous block holdouts across all three sessions (near, mid, and far)
    val_files = s1[45:] + s2[:15] + sf[25:45]
    train_files = s1[:45] + s2[15:] + sf[:25] + sf[45:]

    if not train_files or not val_files:
        raise SystemExit("Stereo eğitim/doğrulama kayıtları eksik. training/README.md dosyasına bakın.")
    (ROOT / "exports").mkdir(exist_ok=True)
    tr_l, tr_r, tr_z = load_files(train_files)
    va_l, va_r, va_z = load_files(val_files)
    tr_probs = compute_sample_weights(tr_z)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | train={len(train_files)}, val={len(val_files)}", flush=True)

    init_path = ROOT / "outputs/fly_connectome.pt"
    if not init_path.is_file():
        print("fly_connectome.pt bulunamadı. Eğitim rastgele başlangıçla yapılacak.")
    net = FlyStereoDepthV3(pretrained=str(init_path) if init_path.is_file() else None).to(dev)
    tr_l, tr_r, tr_z = tr_l.to(dev), tr_r.to(dev), tr_z.to(dev)
    va_l, va_r, va_z = va_l.to(dev), va_r.to(dev), va_z.to(dev)

    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, IN_H, device=dev),
        torch.linspace(-1.0, 1.0, IN_W, device=dev),
        indexing="ij",
    )
    base_grid = torch.stack([grid_x, grid_y], dim=-1)[None]  # (1, H, W, 2)

    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=3e-4)
    total_steps = 1600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    best_val_mae = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for step in range(total_steps):
        net.train()
        # Half batch balanced real stereo pairs, half batch synthetic planar shifts covering 0.45..7.5m
        n_real = 16
        n_syn = 16

        real_idx = torch.multinomial(tr_probs, n_real, replacement=True).to(dev)
        a_real = tr_l[real_idx]
        b_real = tr_r[real_idx]
        t_real = tr_z[real_idx]

        # Random horizontal flip? NO (flips stereo disparity sign). Vertical flip preserves stereo!
        vflip = torch.rand(n_real, device=dev) < 0.5
        a_real = torch.where(vflip[:, None, None, None], a_real.flip(-2), a_real)
        b_real = torch.where(vflip[:, None, None, None], b_real.flip(-2), b_real)

        # Synthetic stereo pairs with log-uniform depth in [0.45, 7.5] m
        syn_idx = torch.randint(len(tr_l), (n_syn,), device=dev)
        src = tr_l[syn_idx]
        if step % 2 == 0:
            src = torch.where(
                (torch.rand(n_syn, device=dev) < 0.5)[:, None, None, None],
                src.flip(-1),  # Safe to hflip BEFORE synthesizing stereo shift
                src,
            )
        log_d = torch.empty(n_syn, device=dev).uniform_(float(np.log(0.45)), float(np.log(7.5)))
        t_syn = log_d.exp()
        shift_px = FB_PX_128 / t_syn  # positive shift in 128px coordinates
        dy_px = torch.empty(n_syn, device=dev).uniform_(-0.7, 0.7)  # mild rectification jitter

        grid = base_grid.expand(n_syn, -1, -1, -1).clone()
        grid[:, :, :, 0] -= shift_px[:, None, None] * (2.0 / (IN_W - 1))
        grid[:, :, :, 1] += dy_px[:, None, None] * (2.0 / (IN_H - 1))
        b_syn = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)

        a = torch.cat([a_real, src], dim=0)
        b = torch.cat([b_real, b_syn], dim=0)
        t = torch.cat([t_real, t_syn], dim=0)

        # Photometric jitter (shared + slight inter-camera gain mismatch)
        gain_l = torch.empty((len(a), 1, 1, 1), device=dev).uniform_(0.82, 1.18)
        gain_r = gain_l * torch.empty((len(a), 1, 1, 1), device=dev).uniform_(0.94, 1.06)
        noise_l = torch.randn_like(a) * 0.015
        noise_r = torch.randn_like(b) * 0.015
        a_aug = (a * gain_l + noise_l).clamp(0.0, 1.0)
        b_aug = (b * gain_r + noise_r).clamp(0.0, 1.0)

        pred = net(a_aug, b_aug)
        loss = F.smooth_l1_loss(pred, t.log(), beta=0.15)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if (step + 1) % 200 == 0:
            net.eval()
            with torch.no_grad():
                vpred = net(va_l, va_r).exp()
                vmae = float((vpred - va_z).abs().mean().item())
                vrel = float(((vpred - va_z).abs() / va_z).mean().item())
            if vmae < best_val_mae:
                best_val_mae = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"step {step+1:4d}/{total_steps} | loss={loss.item():.4f} | val_MAE={vmae:.3f}m | val_AbsRel={vrel*100:.1f}%",
                flush=True,
            )

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval().cpu()

    # Verify connectome & Dale's Law preservation
    r2l_w = net.retina_to_lamina.effective_weight().detach()
    l2m_w = net.lamina_to_medulla.effective_weight().detach()
    r2l_zero_max = float(r2l_w[net.retina_to_lamina.conn_mask.expand_as(r2l_w) == 0].abs().max().item())
    l2m_zero_max = float(l2m_w[net.lamina_to_medulla.conn_mask.expand_as(l2m_w) == 0].abs().max().item())
    r2l_dale_viol = float(((r2l_w * net.retina_to_lamina.dale_sign) < -1e-7).float().mean().item())
    l2m_dale_viol = float(((l2m_w * net.lamina_to_medulla.dale_sign) < -1e-7).float().mean().item())

    # Evaluate on holdout, per-band, and synthetic shift sweep
    va_l_cpu, va_r_cpu, va_z_cpu = va_l.cpu(), va_r.cpu(), va_z.cpu()
    with torch.no_grad():
        val_pred = net(va_l_cpu, va_r_cpu).exp().numpy()
        val_mono = net(va_l_cpu, va_l_cpu).exp().numpy()
    val_truth = va_z_cpu.numpy()

    val_mae = float(np.mean(np.abs(val_pred - val_truth)))
    val_abs_rel = float(np.mean(np.abs(val_pred - val_truth) / val_truth))
    val_corr = float(np.corrcoef(val_pred, val_truth)[0, 1])
    base_mae = float(np.mean(np.abs(tr_z.cpu().numpy().mean() - val_truth)))

    bands = [(0.4, 1.2), (1.2, 2.5), (2.5, 4.5), (4.5, 7.5)]
    band_report = {}
    for lo, hi in bands:
        m = (val_truth >= lo) & (val_truth < hi)
        if m.any():
            band_report[f"{lo:.1f}-{hi:.1f}m"] = {
                "count": int(m.sum()),
                "truth_mean_m": round(float(val_truth[m].mean()), 3),
                "pred_mean_m": round(float(val_pred[m].mean()), 3),
                "mae_m": round(float(np.abs(val_pred[m] - val_truth[m]).mean()), 3),
                "abs_rel_pct": round(float((np.abs(val_pred[m] - val_truth[m]) / val_truth[m]).mean() * 100), 1),
            }

    # Synthetic shift sweep
    gy_c, gx_c = torch.meshgrid(
        torch.linspace(-1.0, 1.0, IN_H),
        torch.linspace(-1.0, 1.0, IN_W),
        indexing="ij",
    )
    bg_c = torch.stack([gx_c, gy_c], dim=-1)[None]
    syn_sweep = {}
    sample_a = va_l_cpu[:12]
    with torch.no_grad():
        for gt_m in [0.55, 0.80, 1.20, 1.80, 2.50, 3.50, 5.00, 6.50]:
            sh = FB_PX_128 / gt_m
            g = bg_c.expand(len(sample_a), -1, -1, -1).clone()
            g[:, :, :, 0] -= sh * (2.0 / (IN_W - 1))
            sb = F.grid_sample(sample_a, g, mode="bilinear", padding_mode="border", align_corners=True)
            sp = float(net(sample_a, sb).exp().mean().item())
            syn_sweep[f"{gt_m:.2f}m"] = round(sp, 3)

    # Fold & export ONNX
    pt_path = ROOT / "outputs/fly_stereo_depth_v3.pt"
    torch.save(net.state_dict(), pt_path)

    edge_net = FoldedFlyStereoDepthV3Edge(net).eval()
    dummy_l = torch.rand(1, 3, IN_H, IN_W)
    dummy_r = torch.rand(1, 3, IN_H, IN_W)
    with torch.no_grad():
        fold_diff = float((net(dummy_l, dummy_r) - edge_net(dummy_l, dummy_r)).abs().max().item())

    onnx_path = ROOT / "exports/fly_stereo_depth_v3.onnx"
    torch.onnx.export(
        edge_net,
        (dummy_l, dummy_r),
        str(onnx_path),
        input_names=["left", "right"],
        output_names=["log_depth_m"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = sorted({n.op_type for n in onnx_model.graph.node})
    onnx_kb = onnx_path.stat().st_size / 1024.0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    dl_np, dr_np = dummy_l.numpy(), dummy_r.numpy()
    for _ in range(20):
        sess.run(None, {"left": dl_np, "right": dr_np})
    t0 = time.perf_counter()
    iters = 300
    for _ in range(iters):
        ort_out = sess.run(None, {"left": dl_np, "right": dr_np})[0]
    lat_ms = (time.perf_counter() - t0) * 1000.0 / iters
    with torch.no_grad():
        ort_diff = float(np.abs(edge_net(dummy_l, dummy_r).numpy() - ort_out).max())

    total_params = sum(p.numel() for p in edge_net.parameters())
    report = {
        "train_time_sec": round(time.perf_counter() - t_start, 2),
        "input_hw": [IN_H, IN_W],
        "ommatidia_grid_hw": [GRID_H, GRID_W],
        "edge_params": int(total_params),
        "onnx_size_kb": round(onnx_kb, 2),
        "onnx_ops": op_types,
        "cpu_1thread_latency_ms": round(lat_ms, 3),
        "cpu_1thread_fps": round(1000.0 / lat_ms, 1),
        "folded_max_diff": fold_diff,
        "ort_max_diff": ort_diff,
        "connectome_zero_leak_max": max(r2l_zero_max, l2m_zero_max),
        "dale_law_violation_ratio": max(r2l_dale_viol, l2m_dale_viol),
        "training_samples": len(train_files),
        "holdout_samples": len(val_files),
        "holdout_mae_m": round(val_mae, 4),
        "holdout_abs_rel_pct": round(val_abs_rel * 100.0, 2),
        "holdout_pearson_r": round(val_corr, 4),
        "constant_mean_baseline_mae_m": round(base_mae, 4),
        "mono_shift_diff_m": round(float(np.mean(np.abs(val_pred - val_mono))), 4),
        "bands": band_report,
        "synthetic_sweep": syn_sweep,
        "truth_source": "StereoSGBM pseudo-label across 3 live capture sessions",
    }
    metrics_path = ROOT / "outputs/fly_stereo_depth_v3_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

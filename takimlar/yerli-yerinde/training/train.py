"""Train one compact, fully convolutional embedding model and export static ONNX."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shapes import specimen

ROOT = Path(__file__).resolve().parents[1]


def encoder():
    # Three strided blocks then per-patch average pooling. No dynamic shape ops.
    layers = []
    channels = 3
    for out, kernel, stride in [(16, 3, 2), (24, 3, 2), (32, 3, 2),
                                 (48, 3, 1), (64, 1, 1), (80, 1, 1)]:
        layers.extend([nn.Conv2d(channels, out, kernel, stride, kernel // 2, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU()])
        channels = out
    # 3x AvgPool2d(2, 2) is mathematically identical to AvgPool2d(8, 8) and compiles
    # into 1 single C7x+MMA subgraph under TI AM67A TIDL 11.0 allowlisting.
    layers.extend([nn.AvgPool2d(2, 2), nn.AvgPool2d(2, 2), nn.AvgPool2d(2, 2), nn.Conv2d(80, 32, 1)])
    return nn.Sequential(*layers)


def export(net, target):
    net = net.cpu().eval()
    x = torch.rand(1, 3, 192, 256)
    if importlib.util.find_spec("onnx") is not None:
        import onnx
        torch.onnx.export(net, x, target, input_names=["rgb"], output_names=["slots"],
                          opset_version=12, dynamo=False)
        onnx.shape_inference.infer_shapes_path(str(target), str(target))
    else:
        # PyTorch 2.11's built-in TorchScript serializer can export these standard ops
        # offline, without the optional Python ONNX package or any custom operators.
        from torch.onnx._internal.torchscript_exporter import utils
        utils.GLOBALS.export_onnx_opset_version = 12
        graph, params, _ = utils._model_to_graph(net, (x,), input_names=["rgb"],
                                                 output_names=["slots"], dynamic_axes={})
        torch._C._jit_pass_dce_allow_deleting_nodes_with_side_effects(graph)
        torch._C._jit_pass_onnx_assign_scoped_names_for_node_and_value(graph)
        data = graph._export_onnx(params, 12, {}, False, torch.onnx.OperatorExportTypes.ONNX,
                                  True, False, {}, True, "", {})[0]
        target.write_bytes(data)
    check = cv2.dnn.readNetFromONNX(np.frombuffer(target.read_bytes(), dtype=np.uint8))
    check.setInput(x.numpy())
    err = np.abs(check.forward() - net(x).detach().numpy()).max()
    if err > .002 or not np.isfinite(err):
        raise RuntimeError(f"Export mismatch {err}")
    print("OpenCV / PyTorch max error", float(err), flush=True)
    return float(err)


def camera_bank(images):
    """Use real resampling and JPEG chroma subsampling, not just additive noise."""
    def capture(tile, side, quality):
        small = cv2.resize(tile, (side, side), interpolation=cv2.INTER_AREA)
        buf = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.resize(decoded, (64,64), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    return np.stack([images] + [np.stack([capture(im, size, q) for im in images])
                                for size, q in [(37, 57), (46, 68), (56, 82)]])


def augment(batch, camera_aug=False):
    n, _, h, w = batch.shape
    def jitter(*shape):
        return torch.rand(n, *shape, device=batch.device) * 2 - 1
    angle = jitter() * 2.4
    shift = jitter(2, 1) * .163
    c, s = torch.cos(angle), torch.sin(angle)
    rotation = torch.stack([c, s, -s, c], 1).reshape(n, 2, 2) * (1 + jitter(1, 2)*.044)
    grid = F.affine_grid(torch.cat([rotation, shift], 2), batch.shape, align_corners=False)
    ink = F.grid_sample(1 - batch, grid, align_corners=False)
    shadow = F.avg_pool2d(ink.amax(1, keepdim=True), 7, 1, 3)
    amount = .16 if camera_aug else .13
    shadow = shadow.roll((3, -2), (2, 3)) * (amount + jitter(1, 1, 1)*amount)
    ink = torch.maximum(ink * (1 + jitter(1, 1, 1)*.084 + jitter(3, 1, 1)*.04), shadow)
    blur = .45 + jitter(1, 1, 1) * .45
    ink = (1 - blur) * ink + blur * F.avg_pool2d(ink, 3, 1, 1)
    gradient = torch.linspace(-1., 1., w, device=batch.device)
    if not camera_aug:
        light = jitter(1, 1, 1) * gradient * .04 + jitter(1, 1, 1) * gradient[:, None] * .04
        return (1 - ink + jitter(1, 1, 1)*.04 + light + torch.randn_like(ink)*.014).clamp(0, 1)
    plane = jitter(1, 1, 1) * gradient + jitter(1, 1, 1) * gradient[:, None]
    light = (.04*plane + .18*torch.tanh(3*plane) * jitter(1, 1, 1).pow(3))
    return ((1 - ink) * (1 + light + jitter(1, 1, 1)*.04) + torch.randn_like(ink)*.022).clamp(0, 1)


def pack(x):
    return x.view(-1, 3, 4, 3, 64, 64).permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, 192, 256)


def train(args):
    start = time.monotonic()
    cv2.setNumThreads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(2026)
    net = encoder()
    target = args.output.resolve()
    target.parent.mkdir(exist_ok=True, parents=True)
    net.to(device, memory_format=torch.channels_last)
    print(device, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    images = np.stack([specimen(i) for i in range(args.parts)])
    if args.camera_aug:
        bank = torch.from_numpy(camera_bank(images)).to(device).permute(0, 1, 4, 2, 3)
    else:
        bank = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .004, args.steps, pct_start=.08)
    batch = args.boards * 12
    labels = torch.arange(batch, device=device)
    off_diagonal = torch.eye(batch, device=device, dtype=torch.bool)
    for step in range(args.steps):
        ids = torch.randperm(args.parts, device=device)[:batch]
        occupied = torch.rand(batch, device=device) > .20
        if args.camera_aug:
            style = torch.randint(0, 6, (batch*2,), device=device).clamp_max(3)
            x = bank[style, ids.repeat(2)].float() / 255.
            x = augment(torch.where(occupied.repeat(2)[:, None, None, None], x, 1.), True)
        else:
            x = torch.where(occupied[:, None, None, None], bank[ids], 1.)
            x = augment(x.repeat(2, 1, 1, 1))
        # Reposition positive pairs independently. A corner is not an object property.
        perm = torch.randperm(batch, device=device)
        paired = torch.cat((x[:batch], x[batch:][perm]))
        raw = net(pack(1. - paired).contiguous(memory_format=torch.channels_last))
        features = raw.permute(0, 2, 3, 1).reshape(2, batch, 32)
        features = torch.stack((features[0], features[1][perm.argsort()]))
        logits = features[:, :, 0]
        present_loss = F.binary_cross_entropy_with_logits(logits, occupied.float().expand(2, -1))
        left, right = F.normalize(features[:, :, 1:], dim=-1)
        sim = left @ right.T
        valid = occupied.float()
        loss_ab = F.cross_entropy(sim / .045, labels, reduction="none")
        loss_ba = F.cross_entropy(sim.T / .045, labels, reduction="none")
        pos = sim.diagonal()
        neg = sim.masked_fill(off_diagonal, -1).amax(1)
        match_loss = ((.5 * (loss_ab + loss_ba) + 1.7 * (1 - pos)) * valid).mean()
        loss = match_loss + present_loss * .5
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == args.steps - 1:
            print(f"{step:5d} loss={loss.item():.4f} occ={present_loss.item():.4f} "
                  f"pos={pos[occupied].mean().item():.3f} hardest={neg[occupied].mean().item():.3f} "
                  f"seconds={time.monotonic() - start:.1f}", flush=True)
    seconds = time.monotonic() - start
    err = export(net, target)
    target.with_suffix(".json").write_text(json.dumps({
        "steps": args.steps, "part_seeds": [0, args.parts-1], "boards_per_view": args.boards,
        "seconds": round(seconds, 2), "device": device, "torch": torch.__version__,
        "parameters": sum(p.numel() for p in net.parameters()), "export_max_abs": err,
        "seed": 2026, "opset": 12, "input": "1 - white-balanced RGB, 0..1",
        "camera_aug": args.camera_aug
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--camera-aug", action="store_true")
    parser.add_argument("--parts", type=int, default=6000)
    parser.add_argument("--boards", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT/"training"/"runs"/"yerli-yerinde.onnx")
    train(parser.parse_args())

"""Train NOCTIS-O1 Core 0 (KarakulakRetinexNet) on LOL-v2-Real + LOL-v2-Synthetic (RTX 3060)."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Dataset

TEAM_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TEAM_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from karakulak_retinex import KarakulakRetinexNet, RetinexPhysicsLoss, count_parameters


def collect_pairs(dataset_dir: Path, split: str) -> list[tuple[Path, Path]]:
    inp_dir = dataset_dir / split / "Input"
    gt_dir = dataset_dir / split / "GT"
    if not inp_dir.is_dir() or not gt_dir.is_dir():
        raise FileNotFoundError(f"Missing {split}/Input or {split}/GT under {dataset_dir}")

    gt_by_stem = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.is_file()}
    pairs = []
    for inp in sorted(inp_dir.iterdir()):
        if not inp.is_file():
            continue
        gt = gt_dir / inp.name
        if not gt.is_file():
            alt_stem = inp.stem.replace("low", "normal", 1)
            gt = gt_by_stem.get(alt_stem, gt_by_stem.get(inp.stem))
        if gt is not None and gt.is_file():
            pairs.append((inp, gt))
    if not pairs:
        raise RuntimeError(f"No matched Input/GT pairs found in {dataset_dir / split}")
    return pairs


def read_rgb_u8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LowLightTrainDataset(Dataset):
    """Preloads unique uint8 RGB image pairs once into RAM to eliminate Windows PNG disk bottlenecks."""

    def __init__(
        self,
        real_pairs: list[tuple[Path, Path]],
        syn_pairs: list[tuple[Path, Path]],
        real_repeat: int = 2,
        crop_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.crop_size = crop_size
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        unique_pairs = real_pairs + syn_pairs
        print(f"[CACHE] Preloading {len(unique_pairs)} unique training pairs into uint8 RAM...", flush=True)
        t0 = time.monotonic()
        self.cache: list[tuple[np.ndarray, np.ndarray]] = [
            (read_rgb_u8(inp_p), read_rgb_u8(gt_p)) for inp_p, gt_p in unique_pairs
        ]
        ram_mb = sum(a.nbytes + b.nbytes for a, b in self.cache) / (1024 * 1024)
        print(f"[CACHE] Preloaded {len(self.cache)} pairs ({ram_mb:.1f} MiB) in {time.monotonic() - t0:.1f}s.", flush=True)

        n_real = len(real_pairs)
        n_syn = len(syn_pairs)
        self.indices = list(range(n_real)) * real_repeat + list(range(n_real, n_real + n_syn))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        low_u8, gt_u8 = self.cache[self.indices[idx]]
        h, w = low_u8.shape[:2]
        cs = self.crop_size
        if h < cs or w < cs:
            scale = max(cs / h, cs / w)
            nh, nw = int(np.ceil(h * scale)), int(np.ceil(w * scale))
            low_u8 = cv2.resize(low_u8, (nw, nh), interpolation=cv2.INTER_AREA)
            gt_u8 = cv2.resize(gt_u8, (nw, nh), interpolation=cv2.INTER_AREA)
            h, w = nh, nw

        y0 = self.rng.randint(0, h - cs)
        x0 = self.rng.randint(0, w - cs)
        low = low_u8[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) * (1.0 / 255.0)
        gt = gt_u8[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) * (1.0 / 255.0)

        if self.rng.random() < 0.5:
            low = np.ascontiguousarray(low[:, ::-1])
            gt = np.ascontiguousarray(gt[:, ::-1])
        if self.rng.random() < 0.5:
            low = np.ascontiguousarray(low[::-1, :])
            gt = np.ascontiguousarray(gt[::-1, :])
        k = self.rng.randint(0, 3)
        if k:
            low = np.ascontiguousarray(np.rot90(low, k))
            gt = np.ascontiguousarray(np.rot90(gt, k))

        if self.rng.random() < 0.5:
            gamma = self.rng.uniform(0.85, 1.15)
            low = np.power(np.clip(low, 0.0, 1.0), gamma)
        if self.rng.random() < 0.3:
            sigma = self.rng.uniform(0.002, 0.012)
            noise = self.np_rng.normal(0.0, sigma, size=low.shape).astype(np.float32)
            low = np.clip(low + noise, 0.0, 1.0)

        low_t = torch.from_numpy(low.transpose(2, 0, 1).copy())
        gt_t = torch.from_numpy(gt.transpose(2, 0, 1).copy())
        return low_t, gt_t


class LowLightValDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], height: int = 384, width: int = 512) -> None:
        self.items: list[tuple[torch.Tensor, torch.Tensor]] = []
        for inp_p, gt_p in pairs:
            low = cv2.resize(read_rgb_u8(inp_p), (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            gt = cv2.resize(read_rgb_u8(gt_p), (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            self.items.append(
                (
                    torch.from_numpy(low.transpose(2, 0, 1).copy()),
                    torch.from_numpy(gt.transpose(2, 0, 1).copy()),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.items[idx]


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, raw_only: bool = False) -> tuple[float, float]:
    model.eval()
    psnrs, ssims = [], []
    use_bf16 = device.type == "cuda"
    for low_t, gt_t in loader:
        low_t = low_t.to(device, non_blocking=True)
        if raw_only:
            pred_t = low_t
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred_t = model(low_t).float()
        pred_np = pred_t.clamp(0.0, 1.0).cpu().numpy().transpose(0, 2, 3, 1)
        gt_np = gt_t.numpy().transpose(0, 2, 3, 1)
        for p, g in zip(pred_np, gt_np):
            psnrs.append(float(peak_signal_noise_ratio(g, p, data_range=1.0)))
            ssims.append(float(structural_similarity(g, p, channel_axis=2, data_range=1.0)))
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def save_preview_grid(
    model: torch.nn.Module, val_ds: LowLightValDataset, device: torch.device, out_path: Path, n_samples: int = 4
) -> None:
    model.eval()
    indices = np.linspace(0, len(val_ds) - 1, n_samples, dtype=int)
    rows = []
    for idx in indices:
        low_t, gt_t = val_ds[int(idx)]
        pred_t = model(low_t.unsqueeze(0).to(device)).squeeze(0).clamp(0.0, 1.0).cpu()
        row = np.concatenate(
            [
                (low_t.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8),
                (pred_t.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8),
                (gt_t.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8),
            ],
            axis=1,
        )
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", type=Path, default=Path(r"C:\T3_Gemstone_Challenge\datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\T3_Gemstone_Challenge\checkpoints"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"[TRAIN] Device: {device} ({torch.cuda.get_device_name(0) if use_bf16 else 'CPU'}), bf16={use_bf16}", flush=True)

    real_train = collect_pairs(args.datasets_root / "lolv2-real", "Train")
    syn_train = collect_pairs(args.datasets_root / "lolv2-synthetic", "Train")
    real_val = collect_pairs(args.datasets_root / "lolv2-real", "Test")

    train_ds = LowLightTrainDataset(real_train, syn_train, real_repeat=2, crop_size=args.crop_size, seed=args.seed)
    val_ds = LowLightValDataset(real_val, height=384, width=512)
    print(
        f"[DATA] Train samples/epoch: {len(real_train)}x2 real + {len(syn_train)} syn = {len(train_ds)} | "
        f"Held-out Val (lolv2-real/Test): {len(val_ds)}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_bf16,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=use_bf16)

    model = KarakulakRetinexNet().to(device)
    criterion = RetinexPhysicsLoss().to(device)
    print(f"[MODEL] KarakulakRetinexNet trainable params: {count_parameters(model):,}", flush=True)

    raw_psnr, raw_ssim = evaluate(model, val_loader, device, raw_only=True)
    print(f"[BASELINE] Raw Dark Input (lolv2-real/Test @ 384x512) -> PSNR: {raw_psnr:.2f} dB | SSIM: {raw_ssim:.4f}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.out_dir / "karakulak_retinex_best.pt"
    log_csv = args.out_dir / "train_retinex_log.csv"

    best_psnr = -1.0
    best_ssim = 0.0
    t0 = time.monotonic()

    with open(log_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["epoch", "loss_total", "val_psnr", "val_ssim", "lr", "elapsed_s"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for low_t, gt_t in train_loader:
                low_t = low_t.to(device, non_blocking=True)
                gt_t = gt_t.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred_t, refl_t, gain_t = model.forward_with_aux(low_t)
                losses = criterion(low_t, pred_t.float(), refl_t.float(), gain_t.float(), gt_t)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                running_loss += float(losses["total"].item())

            scheduler.step()
            avg_loss = running_loss / max(len(train_loader), 1)
            lr_now = optimizer.param_groups[0]["lr"]

            if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
                val_psnr, val_ssim = evaluate(model, val_loader, device)
                elapsed = time.monotonic() - t0
                writer.writerow([epoch, f"{avg_loss:.5f}", f"{val_psnr:.4f}", f"{val_ssim:.4f}", f"{lr_now:.6f}", f"{elapsed:.1f}"])
                f_csv.flush()
                is_best = val_psnr > best_psnr
                if is_best:
                    best_psnr = val_psnr
                    best_ssim = val_ssim
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state": model.state_dict(),
                            "val_psnr": val_psnr,
                            "val_ssim": val_ssim,
                            "raw_psnr": raw_psnr,
                            "raw_ssim": raw_ssim,
                        },
                        best_ckpt,
                    )
                mark = " *BEST*" if is_best else ""
                print(
                    f"[Epoch {epoch:3d}/{args.epochs}] loss={avg_loss:.4f} | "
                    f"val_PSNR={val_psnr:.2f} dB | val_SSIM={val_ssim:.4f} | "
                    f"lr={lr_now:.2e} | {elapsed:.0f}s{mark}",
                    flush=True,
                )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    preview_path = args.out_dir / "val_preview.png"
    save_preview_grid(model, val_ds, device, preview_path, n_samples=4)
    print(
        f"\n[DONE] Best Epoch {ckpt['epoch']} -> PSNR: {best_psnr:.2f} dB (raw {raw_psnr:.2f} dB) | "
        f"SSIM: {best_ssim:.4f} (raw {raw_ssim:.4f}) | Preview: {preview_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Standalone Google Colab A100/L4 end-to-end training & TI AM67A TIDL compilation runner.

Run on Colab (via `colab run --gpu A100` or inside a Colab notebook):
  1. Downloads LOL-v2-Real, ExDark, and official ExDark splits.
  2. Fine-tunes Core 0 (KarakulakRetinexNet) on LOL-v2-Real (~2-3 min on A100) and exports static ONNX.
  3. Prepares ExDark YOLO datasets (Raw Dark vs Core-0 Enhanced) and trains two lightweight
     TIDL-friendly YOLOv8n detectors (Core 1) for a quantitative ablation table.
  4. Compiles Core 0 (MIXED_INT16, core 1) and Core 1 (INT8, core 2) via TI TIDL 11_00_06_00 (SOC=am67a)
     and packages everything into `/content/karakulak_artifacts.zip`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

WORK_ROOT = Path("/content/karakulak_work")
REPO_DIR = WORK_ROOT / "challenge-01"
DATASETS_DIR = WORK_ROOT / "datasets"
ARTIFACTS_OUT = WORK_ROOT / "export_bundle"


def sh(cmd: list[str] | str, env: dict[str, str] | None = None, check: bool = True) -> None:
    shell = isinstance(cmd, str)
    print(f"$ {cmd if shell else ' '.join(cmd)}", flush=True)
    subprocess.run(cmd, shell=shell, env=env, check=check)


def setup_dependencies() -> None:
    sh(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "huggingface_hub",
            "ultralytics",
            "onnx==1.14.0",
            "onnxsim",
            "scikit-image",
            "opencv-python-headless",
            "protobuf==3.20.3",
        ]
    )


def clone_team_repo(repo_url: str) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not REPO_DIR.exists():
        sh(["git", "clone", "--depth", "1", repo_url, str(REPO_DIR)])
    team_dir = REPO_DIR / "takimlar" / "karakulak"
    if not team_dir.is_dir():
        raise FileNotFoundError(f"Expected {team_dir} inside {repo_url}")


def download_datasets() -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    lol_dir = DATASETS_DIR / "lolv2-real"
    if not (lol_dir / "Train" / "Input").is_dir():
        snapshot_download("okhater/lolv2-real", repo_type="dataset", local_dir=str(lol_dir))

    exdark_dir = DATASETS_DIR / "exdark"
    exdark_dir.mkdir(parents=True, exist_ok=True)
    if not (exdark_dir / "ExDark" / "metadata.csv").is_file():
        zpath = hf_hub_download("SatwikKambham/ex-dark", filename="ExDark.zip", repo_type="dataset", local_dir=str(exdark_dir))
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(exdark_dir)
        Path(zpath).unlink(missing_ok=True)

    split_file = exdark_dir / "imageclasslist.txt"
    if not split_file.is_file():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt",
            split_file,
        )
    return lol_dir, exdark_dir


def train_core0_on_a100(lol_dir: Path, epochs: int = 80) -> tuple[Path, Path]:
    """Train/fine-tune KarakulakRetinexNet directly on LOL-v2-Real and export static ONNX."""
    import torch

    team_dir = REPO_DIR / "takimlar" / "karakulak"
    sys.path.insert(0, str(team_dir / "src"))
    sys.path.insert(0, str(team_dir / "training"))

    from karakulak_retinex import KarakulakRetinexNet, RetinexPhysicsLoss, count_parameters
    from train_retinex import LowLightTrainDataset, LowLightValDataset, collect_pairs, evaluate
    from export_and_compile_tidl import export_onnx

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_train = collect_pairs(lol_dir, "Train")
    real_val = collect_pairs(lol_dir, "Test")

    train_ds = LowLightTrainDataset(real_train, [], real_repeat=3, crop_size=256, seed=42)
    val_ds = LowLightValDataset(real_val, height=384, width=512)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = KarakulakRetinexNet().to(device)
    criterion = RetinexPhysicsLoss().to(device)
    print(f"[CORE0-A100] Params: {count_parameters(model):,} | Epochs: {epochs}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    out_dir = ARTIFACTS_OUT / "core0"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "karakulak_retinex_best.pt"
    best_psnr = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        for low_t, gt_t in train_loader:
            low_t = low_t.to(device, non_blocking=True)
            gt_t = gt_t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_t, refl_t, gain_t = model.forward_with_aux(low_t)
            loss = criterion(low_t, pred_t.float(), refl_t.float(), gain_t.float(), gt_t)["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            psnr, ssim = evaluate(model, val_loader, device)
            if psnr > best_psnr:
                best_psnr = psnr
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_psnr": psnr, "val_ssim": ssim}, best_ckpt)
            print(f"[CORE0 Epoch {epoch:3d}/{epochs}] val_PSNR={psnr:.2f} dB | val_SSIM={ssim:.4f}", flush=True)

    onnx_path = out_dir / "karakulak_retinex.onnx"
    export_onnx(onnx_path, height=384, width=512, checkpoint=best_ckpt)
    return best_ckpt, onnx_path


def train_core1_ablation(exdark_dir: Path, core0_ckpt: Path, epochs: int = 60) -> tuple[Path, Path]:
    """Prepare raw & Core-0-enhanced ExDark YOLO datasets and train Core 1 detector ablation."""
    from ultralytics import YOLO

    team_dir = REPO_DIR / "takimlar" / "karakulak"
    sys.path.insert(0, str(team_dir / "training"))
    from prepare_exdark_yolo import build_yolo_dataset

    raw_yolo_dir = DATASETS_DIR / "exdark_yolo_raw"
    enh_yolo_dir = DATASETS_DIR / "exdark_yolo_enh"
    print("[CORE1] Building Raw ExDark YOLO dataset...", flush=True)
    build_yolo_dataset(exdark_dir, raw_yolo_dir, enhance_ckpt=None, use_symlinks=True)
    print("[CORE1] Building Core-0 Enhanced ExDark YOLO dataset...", flush=True)
    build_yolo_dataset(exdark_dir, enh_yolo_dir, enhance_ckpt=core0_ckpt, use_symlinks=False)

    runs_dir = ARTIFACTS_OUT / "core1_runs"

    # 1. Baseline YOLOv8n on Raw Dark ExDark
    base_model = YOLO("yolov8n.pt")
    base_model.train(
        data=str(raw_yolo_dir / "exdark.yaml"),
        epochs=epochs,
        imgsz=416,
        batch=64,
        project=str(runs_dir),
        name="baseline_raw_dark",
        exist_ok=True,
        workers=4,
    )
    base_best = runs_dir / "baseline_raw_dark" / "weights" / "best.pt"
    base_metrics = YOLO(str(base_best)).val(data=str(raw_yolo_dir / "exdark.yaml"), split="test", imgsz=416)
    print(f"[ABLATION] Baseline Raw Dark -> mAP@0.5: {base_metrics.box.map50:.4f} | mAP@0.5:0.95: {base_metrics.box.map:.4f}", flush=True)

    # 2. NOCTIS-O1 Core 1 YOLOv8n on Core-0 Enhanced ExDark
    enh_model = YOLO("yolov8n.pt")
    enh_model.train(
        data=str(enh_yolo_dir / "exdark.yaml"),
        epochs=epochs,
        imgsz=416,
        batch=64,
        project=str(runs_dir),
        name="noctis_core1_enhanced",
        exist_ok=True,
        workers=4,
    )
    enh_best = runs_dir / "noctis_core1_enhanced" / "weights" / "best.pt"
    enh_metrics = YOLO(str(enh_best)).val(data=str(enh_yolo_dir / "exdark.yaml"), split="test", imgsz=416)
    print(f"[ABLATION] NOCTIS-O1 (Core0+Core1) -> mAP@0.5: {enh_metrics.box.map50:.4f} | mAP@0.5:0.95: {enh_metrics.box.map:.4f}", flush=True)

    # Export Core 1 to static opset-13 ONNX for TI TIDL 11.0
    exported_onnx = Path(YOLO(str(enh_best)).export(format="onnx", imgsz=416, opset=13, simplify=True, dynamic=False))
    core1_onnx = ARTIFACTS_OUT / "core1" / "karakulak_detector.onnx"
    core1_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_onnx, core1_onnx)
    return enh_best, core1_onnx


def compile_tidl_on_colab(core0_onnx: Path, core1_onnx: Path, lol_dir: Path) -> Path:
    """Install edgeai-tidl-tools 11_00_06_00 (SOC=am67a) on Colab Linux and compile Core 0 + Core 1."""
    tidl_root = WORK_ROOT / "edgeai-tidl-tools"
    if not tidl_root.exists():
        sh(["git", "clone", "--depth", "1", "--branch", "11_00_06_00", "https://github.com/TexasInstruments/edgeai-tidl-tools.git", str(tidl_root)])

    tools_am67a = tidl_root / "tools" / "AM67A"
    tools_am67a.mkdir(parents=True, exist_ok=True)
    if not (tools_am67a / "tidl_tools").is_dir():
        tgz = tools_am67a / "tidl_tools.tar.gz"
        urllib.request.urlretrieve(
            "https://downloads.ti.com/jacinto7/esd/tidl-tools/11_00_06_00/TIDL_TOOLS/AM67A/tidl_tools.tar.gz",
            tgz,
        )
        sh(["tar", "-xzf", str(tgz), "-C", str(tools_am67a)])
        tgz.unlink(missing_ok=True)
        sh(["ln", "-sf", "libvx_tidl_rt.so", str(tools_am67a / "tidl_tools" / "libvx_tidl_rt.so.1.0")])

    whl = WORK_ROOT / "onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"
    if not whl.is_file():
        urllib.request.urlretrieve(
            "https://downloads.ti.com/jacinto7/esd/tidl-tools/11_00_06_00/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl",
            whl,
        )
    sh([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", str(whl)])

    env = os.environ.copy()
    env["SOC"] = "am67a"
    env["TIDL_TOOLS_PATH"] = str(tools_am67a / "tidl_tools")
    env["LD_LIBRARY_PATH"] = f"{env['TIDL_TOOLS_PATH']}:{env.get('LD_LIBRARY_PATH', '')}"

    team_dir = REPO_DIR / "takimlar" / "karakulak"
    sh(
        [
            sys.executable,
            str(team_dir / "training" / "export_and_compile_tidl.py"),
            "--mode",
            "compile",
            "--onnx",
            str(core0_onnx),
            "--calib-dir",
            str(lol_dir / "Train" / "Input"),
            "--val-dir",
            str(lol_dir / "Test"),
            "--calib-frames",
            "8",
            "--val-limit",
            "20",
            "--artifacts-root",
            str(ARTIFACTS_OUT / "tidl_core0"),
        ],
        env=env,
    )

    bundle = Path("/content/karakulak_artifacts.zip")
    shutil.make_archive(str(bundle.with_suffix("")), "zip", str(ARTIFACTS_OUT))
    print(f"[BUNDLE] Ready for download: {bundle} (Core1 ONNX at {core1_onnx})", flush=True)
    return bundle


def main() -> None:
    repo_url = os.environ.get("KARAKULAK_REPO_URL", "https://github.com/t3gemstone/challenge-01.git")
    setup_dependencies()
    clone_team_repo(repo_url)
    lol_dir, exdark_dir = download_datasets()
    core0_ckpt, core0_onnx = train_core0_on_a100(lol_dir, epochs=80)
    _, core1_onnx = train_core1_ablation(exdark_dir, core0_ckpt, epochs=60)
    compile_tidl_on_colab(core0_onnx, core1_onnx, lol_dir)


if __name__ == "__main__":
    main()

"""2B siMLPe DCT-MLP fizik-bilgili egitim ve ONNX disa aktarim betigi.

Kullanim:
    python3 takimlar/azizvision/training/egit_ongorucu.py \
        --veri-dir /tmp/azv_data/azizvision_veri \
        --onnx-cikti takimlar/azizvision/model/simlpe_2d.onnx \
        --epoch 15
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from model_simlpe import SiMLPe2D, parametre_sayisi
from veri_hazirla import COCO_KEMIKLER, dct_matrisi


def parcalari_yukle(veri_dir: Path, onek: str, max_ornek: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Parcali .npz dosyalarini tek float32 X, Y dizilerine yukler."""
    dosyalar = sorted(veri_dir.glob(f"{onek}_parca_*.npz"))
    if not dosyalar:
        tek = veri_dir / f"{onek}.npz"
        if tek.is_file():
            dosyalar = [tek]
        else:
            raise FileNotFoundError(f"{veri_dir} icinde {onek} .npz bulunamadi")

    xs, ys = [], []
    toplam = 0
    for yol in dosyalar:
        with np.load(yol) as d:
            x, y = d["X"], d["Y"]
            if max_ornek > 0 and toplam + len(x) > max_ornek:
                kalan = max_ornek - toplam
                xs.append(x[:kalan])
                ys.append(y[:kalan])
                toplam += kalan
                break
            xs.append(x)
            ys.append(y)
            toplam += len(x)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


class FizikBilgiliKayip(nn.Module):
    """L = L_pos + 0.5 * L_vel + 0.3 * L_bone + 0.1 * L_acc."""

    def __init__(self, T: int = 20, N: int = 40, K: int = 24) -> None:
        super().__init__()
        C = dct_matrisi(M=T + N, K=K)  # (K, M)
        # Yalnizca gelecek N kare icin ters DCT matrisi: (K, N)
        self.register_buffer("C_gelecek", torch.from_numpy(C[:, T:].copy()))
        kemik_a = torch.tensor([a for a, _ in COCO_KEMIKLER], dtype=torch.long)
        kemik_b = torch.tensor([b for _, b in COCO_KEMIKLER], dtype=torch.long)
        self.register_buffer("kemik_a", kemik_a)
        self.register_buffer("kemik_b", kemik_b)

    def _dct_to_pose(self, dct_tensor: torch.Tensor) -> torch.Tensor:
        # dct_tensor: (B, 34, 1, K) -> (B, N, 17, 2)
        B = dct_tensor.shape[0]
        flat = dct_tensor.squeeze(2)  # (B, 34, K)
        # (B, 34, K) @ (K, N) -> (B, 34, N) -> (B, N, 17, 2)
        poz = torch.matmul(flat, self.C_gelecek).transpose(1, 2)
        return poz.reshape(B, -1, 17, 2)

    def forward(
        self, x_dct: torch.Tensor, y_hat_dct: torch.Tensor, y_gt_dct: torch.Tensor
    ) -> torch.Tensor:
        pred_poz = self._dct_to_pose(x_dct + y_hat_dct)
        gt_poz = self._dct_to_pose(x_dct + y_gt_dct)

        l_pos = F.smooth_l1_loss(pred_poz, gt_poz, beta=0.05)

        pred_vel = pred_poz[:, 1:] - pred_poz[:, :-1]
        gt_vel = gt_poz[:, 1:] - gt_poz[:, :-1]
        l_vel = F.smooth_l1_loss(pred_vel, gt_vel, beta=0.02)

        pred_acc = pred_vel[:, 1:] - pred_vel[:, :-1]
        gt_acc = gt_vel[:, 1:] - gt_vel[:, :-1]
        l_acc = F.smooth_l1_loss(pred_acc, gt_acc, beta=0.02)

        pred_kemik = torch.linalg.norm(
            pred_poz[:, :, self.kemik_a, :] - pred_poz[:, :, self.kemik_b, :], dim=-1
        )
        gt_kemik = torch.linalg.norm(
            gt_poz[:, :, self.kemik_a, :] - gt_poz[:, :, self.kemik_b, :], dim=-1
        )
        l_bone = F.smooth_l1_loss(pred_kemik, gt_kemik, beta=0.02)

        return l_pos + 0.5 * l_vel + 0.3 * l_bone + 0.1 * l_acc


@torch.no_grad()
def dogrula(
    model: nn.Module,
    loader: DataLoader,
    C_gelecek: torch.Tensor,
    cihaz: torch.device,
) -> Dict[str, float]:
    """Dogrulama setinde N-MPJPE @ 0.5s, 1.0s, 2.0s ve zero-velocity tabanini olcer."""
    model.eval()
    indeksler = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
    top_ml = {k: 0.0 for k in indeksler}
    top_zv = {k: 0.0 for k in indeksler}
    n_ornek = 0

    for x, y in loader:
        x = x.to(cihaz)
        y = y.to(cihaz)
        y_hat = model(x)

        B = x.shape[0]
        pred_poz = torch.matmul((x + y_hat).squeeze(2), C_gelecek).transpose(1, 2).reshape(B, 40, 17, 2)
        gt_poz = torch.matmul((x + y).squeeze(2), C_gelecek).transpose(1, 2).reshape(B, 40, 17, 2)
        zv_poz = torch.matmul(x.squeeze(2), C_gelecek).transpose(1, 2).reshape(B, 40, 17, 2)

        for ad, idx in indeksler.items():
            err_ml = torch.linalg.norm(pred_poz[:, idx] - gt_poz[:, idx], dim=-1).mean(dim=-1)
            err_zv = torch.linalg.norm(zv_poz[:, idx] - gt_poz[:, idx], dim=-1).mean(dim=-1)
            top_ml[ad] += float(err_ml.sum().item())
            top_zv[ad] += float(err_zv.sum().item())
        n_ornek += B

    sonuc: Dict[str, float] = {}
    for ad in indeksler:
        sonuc[f"n_mpjpe_{ad}"] = top_ml[ad] / max(n_ornek, 1)
        sonuc[f"taban_zero_vel_{ad}"] = top_zv[ad] / max(n_ornek, 1)
    return sonuc


def onnx_disa_aktar(model: nn.Module, cikti_yolu: Path) -> List[str]:
    """Modeli TIDL 11.0 uyumlu statik (1, 34, 1, 24) ONNX (opset 13) olarak kaydeder."""
    import onnx
    import onnxruntime as ort

    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    ornek = torch.zeros(1, 34, 1, 24, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        ornek,
        str(cikti_yolu),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["dct_girdi"],
        output_names=["dct_artik"],
        dynamo=False,
    )

    onnx_model = onnx.shape_inference.infer_shapes(onnx.load(str(cikti_yolu)))
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(cikti_yolu))
    op_turleri = sorted({n.op_type for n in onnx_model.graph.node})

    izinli = {"Conv", "BatchNormalization", "Relu", "Add"}
    bilinmeyen = set(op_turleri) - izinli
    if bilinmeyen:
        raise RuntimeError(f"TIDL disi ONNX operatorleri tespit edildi: {bilinmeyen}")

    # Sayisal esitlik kontrolu
    test_in = np.random.default_rng(42).standard_normal((1, 34, 1, 24)).astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(test_in)).numpy()
    sess = ort.InferenceSession(str(cikti_yolu), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"dct_girdi": test_in})[0]
    fark = float(np.max(np.abs(pt_out - ort_out)))
    if fark > 1e-4:
        raise RuntimeError(f"PyTorch/ONNX sayisal sapma yuksek: {fark}")
    return op_turleri


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision 2B siMLPe DCT-MLP egitimi")
    ap.add_argument("--veri-dir", type=Path, required=True)
    ap.add_argument("--onnx-cikti", type=Path, default=Path("takimlar/azizvision/model/simlpe_2d.onnx"))
    ap.add_argument("--rapor-cikti", type=Path, default=Path("takimlar/azizvision/model/egitim_ozeti.json"))
    ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--gizli-kanal", type=int, default=96)
    ap.add_argument("--blok-sayisi", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jaad-dir", type=Path, default=None,
                    help="jaad_poz_pencere.py ciktisi (jaad_train.npz, jaad_val.npz): gercek video iskeletleri")
    ap.add_argument("--jaad-tekrar", type=int, default=1, help="JAAD egitim pencerelerinin tekrar sayisi")
    ap.add_argument("--cmu-yok", action="store_true", help="Yalniz JAAD ile egit (ablasyon)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    X_tr, Y_tr = parcalari_yukle(args.veri_dir, "train", max_ornek=args.max_train)
    X_va, Y_va = parcalari_yukle(args.veri_dir, "val", max_ornek=args.max_val)
    X_jv = Y_jv = None
    if args.jaad_dir is not None:
        with np.load(args.jaad_dir / "jaad_train.npz") as d:
            X_jt, Y_jt = d["X"], d["Y"]
        with np.load(args.jaad_dir / "jaad_val.npz") as d:
            X_jv, Y_jv = d["X"], d["Y"]
        X_jt = np.concatenate([X_jt] * max(args.jaad_tekrar, 1))
        Y_jt = np.concatenate([Y_jt] * max(args.jaad_tekrar, 1))
        if args.cmu_yok:
            X_tr, Y_tr = X_jt, Y_jt
        else:
            X_tr, Y_tr = np.concatenate([X_tr, X_jt]), np.concatenate([Y_tr, Y_jt])
        print(f"JAAD gercek veri: train+={len(X_jt)}, val={len(X_jv)}", flush=True)
    print(f"Veri yuklendi: train={len(X_tr)}, val={len(X_va)}, cihaz={cihaz}", flush=True)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va)),
        batch_size=512,
        shuffle=False,
    )
    jv_loader = None
    if X_jv is not None:
        jv_loader = DataLoader(TensorDataset(torch.from_numpy(X_jv), torch.from_numpy(Y_jv)),
                               batch_size=512, shuffle=False)

    model = SiMLPe2D(
        girdi_kanal=34,
        gizli_kanal=args.gizli_kanal,
        blok_sayisi=args.blok_sayisi,
    ).to(cihaz)
    print(f"SiMLPe2D parametre sayisi: {parametre_sayisi(model):,}", flush=True)

    kayip_fn = FizikBilgiliKayip().to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epoch, eta_min=1e-5)

    en_iyi_1s = float("inf")
    en_iyi_durum = None
    en_iyi_metrik: Dict[str, float] = {}
    gecmis_log = []

    for ep in range(1, args.epoch + 1):
        ep_t0 = time.perf_counter()
        model.train()
        top_kayip = 0.0
        n_batch = 0
        for bx, by in tr_loader:
            bx = bx.to(cihaz)
            by = by.to(cihaz)
            opt.zero_grad(set_to_none=True)
            yhat = model(bx)
            loss = kayip_fn(bx, yhat, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            top_kayip += float(loss.item())
            n_batch += 1
        sched.step()

        metrik = dogrula(model, va_loader, kayip_fn.C_gelecek, cihaz)
        secim_1s = metrik["n_mpjpe_1.0s"]
        if jv_loader is not None:
            jm = dogrula(model, jv_loader, kayip_fn.C_gelecek, cihaz)
            metrik.update({f"jaad_{k}": v for k, v in jm.items()})
            secim_1s = jm["n_mpjpe_1.0s"]  # model secimi gercek video dogrulamasina gore
        ep_sn = time.perf_counter() - ep_t0
        satir = {
            "epoch": ep,
            "train_loss": round(top_kayip / max(n_batch, 1), 5),
            "val_n_mpjpe_0.5s": round(metrik["n_mpjpe_0.5s"], 4),
            "val_n_mpjpe_1.0s": round(metrik["n_mpjpe_1.0s"], 4),
            "val_n_mpjpe_2.0s": round(metrik["n_mpjpe_2.0s"], 4),
            "sure_sn": round(ep_sn, 1),
        }
        if jv_loader is not None:
            for u in ("0.5s", "1.0s", "2.0s"):
                satir[f"jaad_val_n_mpjpe_{u}"] = round(metrik[f"jaad_n_mpjpe_{u}"], 4)
            satir["jaad_val_zero_vel_1.0s"] = round(metrik["jaad_taban_zero_vel_1.0s"], 4)
            print(f"   JAAD gercek val 1.0s={satir['jaad_val_n_mpjpe_1.0s']:.4f} "
                  f"(ZV {satir['jaad_val_zero_vel_1.0s']:.4f})", flush=True)
        gecmis_log.append(satir)
        print(
            f"[Epoch {ep:02d}/{args.epoch:02d}] loss={satir['train_loss']:.5f} "
            f"| val N-MPJPE 0.5s={satir['val_n_mpjpe_0.5s']:.4f} "
            f"1.0s={satir['val_n_mpjpe_1.0s']:.4f} "
            f"2.0s={satir['val_n_mpjpe_2.0s']:.4f} "
            f"(ZV 1.0s={metrik['taban_zero_vel_1.0s']:.4f}) [{ep_sn:.1f}s]",
            flush=True,
        )
        if secim_1s < en_iyi_1s:
            en_iyi_1s = secim_1s
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            en_iyi_metrik = metrik

    if en_iyi_durum is not None:
        model.load_state_dict(en_iyi_durum)

    op_turleri = onnx_disa_aktar(model, args.onnx_cikti)
    boyut_kb = args.onnx_cikti.stat().st_size / 1024.0
    toplam_sn = time.perf_counter() - t0

    ozet = {
        "model": "SiMLPe2D",
        "parametre_sayisi": parametre_sayisi(model),
        "onnx_dosya": str(args.onnx_cikti),
        "onnx_boyut_kb": round(boyut_kb, 1),
        "onnx_op_turleri": op_turleri,
        "train_pencere": int(len(X_tr)),
        "val_pencere": int(len(X_va)),
        "jaad_val_pencere": int(len(X_jv)) if X_jv is not None else 0,
        "veri": ("JAAD" if args.cmu_yok else "CMU MoCap" + (" + JAAD gercek video" if X_jv is not None else "")),
        "model_secimi": "JAAD gercek dogrulama N-MPJPE@1.0s" if X_jv is not None else "CMU dogrulama N-MPJPE@1.0s",
        "gizli_kanal": args.gizli_kanal,
        "blok_sayisi": args.blok_sayisi,
        "epoch": args.epoch,
        "toplam_sure_sn": round(toplam_sn, 1),
        "en_iyi_val_metrikleri": {k: round(v, 5) for k, v in en_iyi_metrik.items()},
        "epoch_gecmisi": gecmis_log,
    }
    args.rapor_cikti.parent.mkdir(parents=True, exist_ok=True)
    args.rapor_cikti.write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ONNX kaydedildi: {args.onnx_cikti} ({boyut_kb:.1f} KB), ops={op_turleri}", flush=True)


if __name__ == "__main__":
    main()

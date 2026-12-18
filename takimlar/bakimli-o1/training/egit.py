"""Bakimli-O1: CWRU titreşim verisiyle 2B spektrogram CNN eğitimi, ONNX aktarımı ve test seti üretimi.

Sıfır veri sızıntısı (motor yüküne göre kesin ayrım):
  - Eğitim + Doğrulama: 0 HP (1797 RPM), 1 HP (1772 RPM), 2 HP (1750 RPM)
  - Jüri test seti (test-seti/): 3 HP (1730 RPM) — eğitimde hiç görülmemiş motor yükü ve kayıtlar!

Kullanım:
    python training/egit.py --veri-dizini ../../../../data/cwru
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from on_isleme import (  # noqa: E402
    GIRIS_GENISLIK,
    GIRIS_KANAL,
    GIRIS_YUKSEKLIK,
    PENCERE_UZUNLUGU,
    SINIFLAR,
    ham_log_stft_hesapla,
    spektrogram_olustur,
)

EGITIM_RPMLER = ("1797", "1772", "1750")
TEST_RPM = "1730"

DOSYA_SABLONLARI = {
    "normal": ("Normal",),
    "ic_bilezik": ("IR_7_DE12", "IR_14_DE12", "IR_21_DE12"),
    "dis_bilezik": ("OR@6_7_DE12", "OR@6_14_DE12", "OR@6_21_DE12"),
    "bilya": ("B_7_DE12", "B_14_DE12", "B_21_DE12"),
}


def tohum_sabitle(tohum: int = 42) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)


def npz_sinyal_al(npz_yolu: Path) -> np.ndarray:
    veri = np.load(npz_yolu)
    for anahtar in ("DE", "FE", "BA"):
        if anahtar in veri:
            return veri[anahtar].astype(np.float32).reshape(-1)
    ilk = list(veri.keys())[0]
    return veri[ilk].astype(np.float32).reshape(-1)


def pencerelere_bol(sinyal: np.ndarray, adim: int) -> list[np.ndarray]:
    pencereler = []
    for bas in range(0, len(sinyal) - PENCERE_UZUNLUGU + 1, adim):
        pencereler.append(sinyal[bas : bas + PENCERE_UZUNLUGU].copy())
    return pencereler


def veri_yukle(veri_dizini: Path) -> tuple[list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]]]:
    """Eğitim, doğrulama ve tamamen ayrı 3 HP test pencerelerini döndürür."""
    egitim_ornekleri: list[tuple[np.ndarray, int]] = []
    dogrulama_ornekleri: list[tuple[np.ndarray, int]] = []
    test_ornekleri_sinifa_gore: dict[int, list[np.ndarray]] = {i: [] for i in range(len(SINIFLAR))}

    # Eğitim ve doğrulama: 1797, 1772, 1750 RPM
    # Her kaydın ilk %85'i eğitim, son %15'i (örtüşmesiz tamponla) doğrulama
    for rpm in EGITIM_RPMLER:
        for sinif_no, sinif_adi in enumerate(SINIFLAR):
            # Normal tek dosya olduğu için daha sık adımla dengeli örnek sayısı üret
            adim = 512 if sinif_adi == "normal" else 1024
            for ek in DOSYA_SABLONLARI[sinif_adi]:
                yol = veri_dizini / rpm / f"{rpm}_{ek}.npz"
                sinyal = npz_sinyal_al(yol)
                kesim = int(len(sinyal) * 0.85)
                egitim_parca = sinyal[: max(0, kesim - PENCERE_UZUNLUGU)]
                dogr_parca = sinyal[kesim:]
                for p in pencerelere_bol(egitim_parca, adim=adim):
                    egitim_ornekleri.append((p, sinif_no))
                for p in pencerelere_bol(dogr_parca, adim=PENCERE_UZUNLUGU):
                    dogrulama_ornekleri.append((p, sinif_no))

    # Jüri test seti: 1730 RPM (3 HP) — tamamen görülmemiş motor yükü, örtüşmesiz pencereler!
    for sinif_no, sinif_adi in enumerate(SINIFLAR):
        for ek in DOSYA_SABLONLARI[sinif_adi]:
            yol = veri_dizini / TEST_RPM / f"{TEST_RPM}_{ek}.npz"
            sinyal = npz_sinyal_al(yol)
            # Örtüşmesiz pencereler (adim = 2048)
            for p in pencerelere_bol(sinyal, adim=PENCERE_UZUNLUGU):
                test_ornekleri_sinifa_gore[sinif_no].append(p)

    # Her sınıftan dengeli 100 örnek -> toplam 400 test örneği (<=500 şartname önerisi)
    rng = np.random.default_rng(42)
    test_ornekleri: list[tuple[np.ndarray, int]] = []
    for sinif_no in range(len(SINIFLAR)):
        havuz = test_ornekleri_sinifa_gore[sinif_no]
        if len(havuz) < 100:
            raise RuntimeError(f"Sınıf {SINIFLAR[sinif_no]} için 100 test örneği yok (bulunan: {len(havuz)})")
        indisler = np.sort(rng.choice(len(havuz), size=100, replace=False))
        for idx in indisler:
            test_ornekleri.append((havuz[int(idx)], sinif_no))

    return egitim_ornekleri, dogrulama_ornekleri, test_ornekleri


class TitresimDataset(Dataset):
    def __init__(self, ornekler: list[tuple[np.ndarray, int]], log_ort: float, log_std: float, artirma: bool = False):
        self.ornekler = ornekler
        self.log_ort = log_ort
        self.log_std = log_std
        self.artirma = artirma

    def __len__(self) -> int:
        return len(self.ornekler)

    def __getitem__(self, idx: int):
        sinyal, etiket = self.ornekler[idx]
        x = sinyal.copy()
        if self.artirma:
            # Farklı sensör kazancı, küçük gürültü ve faz kaymasına dayanıklılık
            olcek = np.random.uniform(0.85, 1.15)
            kayma = np.random.randint(0, 256)
            x = np.roll(x, kayma) * olcek
            gurultu_seviyesi = 0.02 * (float(np.std(x)) + 1e-6)
            x = x + np.random.normal(0.0, gurultu_seviyesi, size=x.shape).astype(np.float32)

        tens = spektrogram_olustur(x, self.log_ort, self.log_std)
        return torch.from_numpy(tens), torch.tensor(etiket, dtype=torch.long)


class VibraNet2D(nn.Module):
    """TI AM67A TIDL C7x/MMA hızlandırıcısına %100 uyumlu hafif 2B CNN.

    Yalnızca Conv2d + BatchNorm2d (export'ta katlanır) + ReLU + AvgPool2d + Linear kullanır.
    """

    def __init__(self, sinif_sayisi: int = 4):
        super().__init__()
        self.ozellikler = nn.Sequential(
            nn.Conv2d(GIRIS_KANAL, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=4, stride=4),
        )
        self.siniflandirici = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(p=0.2),
            nn.Linear(128, sinif_sayisi),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.siniflandirici(self.ozellikler(x))


@torch.no_grad()
def degerlendir_torch(model: nn.Module, yukleyici: DataLoader) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    gercekler, tahminler = [], []
    for x, y in yukleyici:
        logit = model(x)
        pred = logit.argmax(dim=1).numpy()
        gercekler.append(y.numpy())
        tahminler.append(pred)
    y_true = np.concatenate(gercekler)
    y_pred = np.concatenate(tahminler)
    return float(f1_score(y_true, y_pred, average="macro")), y_true, y_pred


def test_seti_kaydet(test_ornekleri: list[tuple[np.ndarray, int]], test_dizini: Path) -> None:
    ornekler_koku = test_dizini / "ornekler"
    if ornekler_koku.exists():
        import shutil
        shutil.rmtree(ornekler_koku)
    ornekler_koku.mkdir(parents=True, exist_ok=True)

    (test_dizini / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")

    sayac = {s: 0 for s in SINIFLAR}
    for sinyal, sinif_no in test_ornekleri:
        sinif_adi = SINIFLAR[sinif_no]
        sayac[sinif_adi] += 1
        sinif_klasoru = ornekler_koku / sinif_adi
        sinif_klasoru.mkdir(parents=True, exist_ok=True)
        dosya = sinif_klasoru / f"{sinif_adi}_{sayac[sinif_adi]:03d}.npy"
        np.save(dosya, sinyal.astype(np.float32))


def kalibrasyon_kaydet(
    egitim_ornekleri: list[tuple[np.ndarray, int]],
    log_ort: float,
    log_std: float,
    kalibrasyon_dizini: Path,
    sinif_basina: int = 12,
) -> None:
    """TIDL 8-bit nicemleme kalibrasyonu için yalnızca eğitim setinden dengeli örnek kaydeder."""
    kalibrasyon_dizini.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    sinifa_gore: dict[int, list[np.ndarray]] = {i: [] for i in range(len(SINIFLAR))}
    for s, y in egitim_ornekleri:
        sinifa_gore[y].append(s)

    tens_list = []
    for sinif_no in range(len(SINIFLAR)):
        havuz = sinifa_gore[sinif_no]
        indisler = rng.choice(len(havuz), size=min(sinif_basina, len(havuz)), replace=False)
        for idx in indisler:
            tens_list.append(spektrogram_olustur(havuz[int(idx)], log_ort, log_std))
    kalib_dizi = np.stack(tens_list, axis=0).astype(np.float32)
    np.save(kalibrasyon_dizini / "kalibrasyon_girdileri.npy", kalib_dizi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bakimli-O1 VibraNet2D eğitimi")
    parser.add_argument("--veri-dizini", type=Path, required=True, help="CWRU .npz kök klasörü")
    parser.add_argument("--epoch", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--kalibrasyon-dizini", type=Path, default=None)
    args = parser.parse_args()

    tohum_sabitle(42)
    t0 = time.perf_counter()

    egitim_ornekleri, dogrulama_ornekleri, test_ornekleri = veri_yukle(args.veri_dizini)
    print(f"Örnek sayıları -> Eğitim: {len(egitim_ornekleri)}, Doğrulama: {len(dogrulama_ornekleri)}, Test (3 HP): {len(test_ornekleri)}")

    # Yalnızca eğitim verisinden global log-STFT istatistikleri hesapla (sıfır sızıntı)
    ham_stftler = np.stack([ham_log_stft_hesapla(s) for s, _ in egitim_ornekleri], axis=0)
    log_ort = float(np.mean(ham_stftler))
    log_std = float(np.std(ham_stftler))
    print(f"Eğitim log-STFT istatistikleri -> ort={log_ort:.6f}, std={log_std:.6f}")

    # Sınıf dengesizliği için ters frekans ağırlığı
    sayilar = np.bincount([y for _, y in egitim_ornekleri], minlength=len(SINIFLAR)).astype(np.float32)
    sinif_agirlik = torch.tensor(sayilar.sum() / (len(SINIFLAR) * np.maximum(sayilar, 1.0)), dtype=torch.float32)
    print(f"Eğitim sınıf dağılımı: {dict(zip(SINIFLAR, sayilar.astype(int).tolist()))}")

    egitim_ds = TitresimDataset(egitim_ornekleri, log_ort, log_std, artirma=True)
    dogr_ds = TitresimDataset(dogrulama_ornekleri, log_ort, log_std, artirma=False)
    test_ds = TitresimDataset(test_ornekleri, log_ort, log_std, artirma=False)

    egitim_loader = DataLoader(egitim_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    dogr_loader = DataLoader(dogr_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = VibraNet2D(sinif_sayisi=len(SINIFLAR))
    param_sayisi = sum(p.numel() for p in model.parameters())
    print(f"VibraNet2D parametre sayısı: {param_sayisi:,}")

    kayip_fn = nn.CrossEntropyLoss(weight=sinif_agirlik, label_smoothing=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epoch)

    en_iyi_f1 = -1.0
    en_iyi_durum = None

    for ep in range(1, args.epoch + 1):
        model.train()
        top_kayip = 0.0
        for x, y in egitim_loader:
            opt.zero_grad()
            cikti = model(x)
            kayip = kayip_fn(cikti, y)
            kayip.backward()
            opt.step()
            top_kayip += float(kayip.item()) * len(y)
        zamanlayici.step()

        dogr_f1, _, _ = degerlendir_torch(model, dogr_loader)
        if dogr_f1 >= en_iyi_f1:
            en_iyi_f1 = dogr_f1
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, args.epoch):
            print(f"Epoch {ep:02d}/{args.epoch} | kayıp={top_kayip / len(egitim_ds):.4f} | doğrulama Macro-F1={dogr_f1:.4f}")

    assert en_iyi_durum is not None
    model.load_state_dict(en_iyi_durum)
    model.eval()

    test_f1, y_true, y_pred = degerlendir_torch(model, test_loader)
    print(f"\nGörülmemiş 3 HP (1730 RPM) Test Macro-F1: {test_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=list(SINIFLAR), digits=4))
    print("Karışıklık Matrisi:\n", confusion_matrix(y_true, y_pred))

    # ONNX dışa aktarım (sabit batch=1, opset 13, TIDL uyumlu)
    model_dizini = TAKIM_DIZINI / "model"
    model_dizini.mkdir(parents=True, exist_ok=True)
    onnx_yolu = model_dizini / "vibranet2d.onnx"
    ornek_girdi = torch.randn(1, GIRIS_KANAL, GIRIS_YUKSEKLIK, GIRIS_GENISLIK, dtype=torch.float32)

    torch.onnx.export(
        model,
        ornek_girdi,
        str(onnx_yolu),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["spektrogram"],
        output_names=["sinif_logit"],
        dynamo=False,
    )
    import onnx
    from onnx import shape_inference

    onnx_model = shape_inference.infer_shapes(onnx.load(str(onnx_yolu)))
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(onnx_yolu))

    bilgi = {
        "model_dosyasi": onnx_yolu.name,
        "mimari": "VibraNet2D",
        "parametre_sayisi": int(param_sayisi),
        "giris_sekli": [1, GIRIS_KANAL, GIRIS_YUKSEKLIK, GIRIS_GENISLIK],
        "siniflar": list(SINIFLAR),
        "log_ort": log_ort,
        "log_std": log_std,
        "pencere_uzunlugu": PENCERE_UZUNLUGU,
        "egitim_rpmleri": list(EGITIM_RPMLER),
        "test_rpm": TEST_RPM,
        "dogrulama_macro_f1": round(en_iyi_f1, 6),
        "test_3hp_macro_f1_torch": round(test_f1, 6),
        "egitim_suresi_sn": round(time.perf_counter() - t0, 2),
    }
    (model_dizini / "model_bilgisi.json").write_text(
        json.dumps(bilgi, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    test_seti_kaydet(test_ornekleri, TAKIM_DIZINI / "test-seti")

    if args.kalibrasyon_dizini is not None:
        kalibrasyon_kaydet(egitim_ornekleri, log_ort, log_std, args.kalibrasyon_dizini)
        print(f"TIDL kalibrasyon verisi yazıldı: {args.kalibrasyon_dizini}")

    print(f"Tamamlandı ({time.perf_counter() - t0:.1f} sn). Model: {onnx_yolu} ({onnx_yolu.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

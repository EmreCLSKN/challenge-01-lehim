#!/usr/bin/env python3
"""MobileNetV2 eğitim ve ham logitli ONNX (opset=13) dışa aktarım betiği (G-26 / G-22).

K2 kapısı kurallarına tam uyumludur:
  - Sınıf sırası (class_to_idx) test-seti/siniflar.txt dosyasından okunur (K-16).
  - Eğitim ve doğrulama ayrımı docs/bolme_raporu.json içindeki val_nesne_kimlikleri ile
    kilitlenir; kilitli test-seti/ nesneleri eğitim/doğrulamaya kesinlikle alınmaz (K-18).
  - Doğrulama önişlemesi src/onisleme.py ile birebir aynıdır (K-26).
  - Dışa aktarılan model/model.onnx sabit (1, 3, 224, 224) float32 girişli, opset=13,
    Softmax'sız ham logit (1, 4) çıkışlı ve TIDL 11.0 (1 subgraph) dostudur (K-08).

Komut satırı yolları çalışma dizini içinde olmalıdır (Colab veya yerel GPU/CPU).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_TRAINING_DIZINI = Path(__file__).resolve().parent
_TAKIM_DIZINI = _TRAINING_DIZINI.parent
for _yol in (str(_TAKIM_DIZINI / "src"), str(_TRAINING_DIZINI)):
    if _yol not in sys.path:
        sys.path.insert(0, _yol)

import bolme  # noqa: E402
import onisleme  # noqa: E402

ONNX_OPSET = 13
GIRIS_ADI = "girdi"
CIKIS_ADI = "logit"
AGIRLIK_KAYNAGI = "torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2 (BSD-3-Clause)"


@dataclass(frozen=True)
class Ornek:
    yol: Path
    etiket: int
    sinif: str
    kaynak: str
    nesne_id: str


ALAN_DIK_DONDURME = "dik_dondurme_olasiligi"


def _oran_dogrula(ad: str, deger: float) -> None:
    if not 0.0 <= deger <= 1.0:
        raise ValueError(f"{ad} [0, 1] aralığında olmalı: {deger}")


@dataclass(frozen=True)
class EgitimAyari:
    isima_epoch: int = 5
    ince_ayar_epoch: int = 16
    donuk_blok: int = 10
    yigin: int = 32
    lr_baslik: float = 1.5e-3
    lr_govde: float = 6e-5
    agirlik_azaltma: float = 5e-4
    etiket_yumusatma: float = 0.05
    dropout: float = 0.3
    saha_orani: float = 0.45
    tohum: int = 42
    isci: int = 0 if os.name == "nt" else 2
    on_egitimli: bool = True
    # Model B v3 iyileştirmeleri (varsayılanlar 0.0: eski Model A / B v2 koşularıyla birebir uyumlu)
    dik_dondurme_olasiligi: float = 0.0
    ood_agirlik: float = 0.0
    ood_marj_ic: float = -4.0
    ood_marj_dis: float = -1.5

    def __post_init__(self) -> None:
        # PR #74 inceleme notu: negatif veya aralık dışı oranları eğitim başlamadan reddet.
        _oran_dogrula("saha_orani", self.saha_orani)
        _oran_dogrula(ALAN_DIK_DONDURME, self.dik_dondurme_olasiligi)
        if self.ood_agirlik < 0.0:
            raise ValueError(f"ood_agirlik negatif olamaz: {self.ood_agirlik}")


@dataclass
class _OodDurum:
    """Eğitim sırasında OOD yığınlarını döndürmek için hafif durum tutucu."""

    yukleyici: object
    agirlik: float
    marj_ic: float
    marj_dis: float
    yineleyici: object = None


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def sinif_eslemesi_oku(siniflar_yolu: Path) -> tuple[list[str], dict[str, int]]:
    """siniflar.txt satır sırasından (siniflar, class_to_idx) döndürür (K-16)."""
    if not siniflar_yolu.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {siniflar_yolu}")
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(siniflar) < 2 or len(set(siniflar)) != len(siniflar):
        raise ValueError("siniflar.txt en az 2 benzersiz sınıf içermelidir")
    return siniflar, {s: i for i, s in enumerate(siniflar)}


def k2_kimlikleri_oku(rapor_yolu: Path) -> tuple[set[str], set[str]]:
    """docs/bolme_raporu.json içinden (val_nesne_kimlikleri, kilitli_test_nesne_kimlikleri) okur."""
    veri = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    val_idler = set(veri.get("val_nesne_kimlikleri", []))
    test_idler = set(veri.get("kilitli_test_nesne_kimlikleri", []))
    if not val_idler:
        raise ValueError(f"Geçerli val_nesne_kimlikleri bulunamadı: {rapor_yolu}")
    if val_idler & test_idler:
        raise ValueError("K-18 ihlali: val_nesne_kimlikleri ile kilitli test kimlikleri çakışıyor")
    return val_idler, test_idler


def _sinif_orneklerini_ekle(
    sinif_dir: Path,
    kaynak: str,
    sinif: str,
    etiket: int,
    val_idler: set[str],
    test_idler: set[str],
    train_liste: list[Ornek],
    val_liste: list[Ornek],
) -> None:
    if not sinif_dir.is_dir():
        return
    for yol in sorted(sinif_dir.rglob("*")):
        if not yol.is_file() or yol.suffix.lower() not in bolme.UZANTILAR:
            continue
        nid = bolme.nesne_kimligi(yol)
        if nid in test_idler:
            raise ValueError(f"K-18 sızıntı engeli: kilitli test nesnesi eğitim havuzunda: {nid}")
        ornek = Ornek(yol=yol, etiket=etiket, sinif=sinif, kaynak=kaynak, nesne_id=nid)
        (val_liste if nid in val_idler else train_liste).append(ornek)


def ornekleri_ayir(
    girdiler: list[Path],
    siniflar: list[str],
    val_idler: set[str],
    test_idler: set[str],
) -> tuple[list[Ornek], list[Ornek]]:
    """Eğitim havuzunu K2 kimliklerine göre (train, val) olarak ayırır; test nesnelerini engeller."""
    class_to_idx = {s: i for i, s in enumerate(siniflar)}
    train_liste: list[Ornek] = []
    val_liste: list[Ornek] = []

    for girdi in girdiler:
        for sinif in siniflar:
            _sinif_orneklerini_ekle(
                girdi / sinif, girdi.name, sinif, class_to_idx[sinif],
                val_idler, test_idler, train_liste, val_liste,
            )

    if not train_liste or not val_liste:
        raise ValueError(f"Eğitim ({len(train_liste)}) veya doğrulama ({len(val_liste)}) seti boş")
    return train_liste, val_liste


def _kaynak_alani(kaynak: str) -> str:
    return "studyo" if "trashnet" in kaynak.lower() else "saha"


def ornek_agirliklari_hesapla(ornekler: list[Ornek], saha_orani: float) -> list[float]:
    """Sınıf ve alan (stüdyo/saha) dengeli örnekleme ağırlıkları üretir.

    Not (G-34 / Model B v3): Önceki sürüm `saha_orani` payını her saha klasörüne eşit
    bölüyordu; bu nedenle yalnız `cam` içeren ek bir klasör (`saha_cam_egitim/`) eklendiğinde
    `cam` sınıfı aşırı örnekleniyordu. Yeni sürüm tüm saha kaynaklarını (`trashnet` dışı)
    tek `saha` alanında birleştirip sınıf bazında eşit pay verir (2 kaynaklı
    `trashnet_egitim + taco_ek_egitim` düzeninde önceki dağılımla matematiksel olarak özdeştir).
    """
    alanlar = [_kaynak_alani(o.kaynak) for o in ornekler]
    benzersiz_alan = sorted(set(alanlar))
    if len(benzersiz_alan) == 1:
        sinif_sayac = Counter(o.etiket for o in ornekler)
        return [1.0 / sinif_sayac[o.etiket] for o in ornekler]

    alan_payi = {"saha": float(saha_orani), "studyo": 1.0 - float(saha_orani)}
    alan_sinif_sayac = Counter((alan, o.etiket) for alan, o in zip(alanlar, ornekler))
    alan_sinif_adedi = {
        alan: len({o.etiket for a, o in zip(alanlar, ornekler) if a == alan})
        for alan in benzersiz_alan
    }
    return [
        alan_payi[alan] / (alan_sinif_adedi[alan] * alan_sinif_sayac[(alan, o.etiket)])
        for alan, o in zip(alanlar, ornekler)
    ]


def _ood_kimlik_denetle(nid: str, test_idler: set[str], val_idler: set[str] | None) -> None:
    if nid in test_idler:
        raise ValueError(f"K-18 sızıntı engeli: kilitli test nesnesi OOD dizininde: {nid}")
    if val_idler and nid in val_idler:
        raise ValueError(f"K-18 sızıntı engeli: doğrulama (val) nesnesi OOD dizininde: {nid}")


def ood_ornekleri_topla(
    ood_dizinleri: list[Path],
    test_idler: set[str],
    val_idler: set[str] | None = None,
) -> list[Ornek]:
    """Outlier Exposure için ayrı OOD eğitim görsellerini toplar; test/val kimliğini engeller (K-18)."""
    ornekler: list[Ornek] = []
    for dizin in ood_dizinleri:
        if not dizin.is_dir():
            raise FileNotFoundError(f"OOD dizini bulunamadı: {dizin}")
        for yol in sorted(dizin.rglob("*")):
            if not yol.is_file() or yol.suffix.lower() not in bolme.UZANTILAR:
                continue
            nid = bolme.nesne_kimligi(yol)
            _ood_kimlik_denetle(nid, test_idler, val_idler)
            ornekler.append(Ornek(yol=yol, etiket=-1, sinif="ood", kaynak=dizin.name, nesne_id=nid))
    if not ornekler:
        raise ValueError("Verilen OOD dizinlerinde uygun görüntü bulunamadı")
    return ornekler


def enerji_marj_kaybi(logit_ic, logit_dis, marj_ic: float = -4.0, marj_dis: float = -1.5):
    """Liu et al. (2020) enerji marjı kaybı (src/karar.py `E = -logsumexp(logit)` ile uyumlu).

    ID örneklerini `<= marj_ic` (yüksek güven), OOD örneklerini `>= marj_dis` (belirsiz)
    tarafına iter; yabancı nesnelerin `kagit-karton` sınıfına yüksek güvenle kaymasını azaltır.
    """
    import torch

    e_ic = -torch.logsumexp(logit_ic.float(), dim=1)
    e_dis = -torch.logsumexp(logit_dis.float(), dim=1)
    return torch.relu(e_ic - marj_ic).pow(2).mean() + torch.relu(marj_dis - e_dis).pow(2).mean()


def degerlendirme_tensoru(yol: Path) -> np.ndarray:
    """src/onisleme.py ile birebir aynı (3, 224, 224) float32 tensör üretir (K-26)."""
    return onisleme.yukle(yol)[0]


def onisleme_uyumunu_dogrula(yol: Path) -> float:
    """Eğitim doğrulama dönüşümü ile src/onisleme.yukle arasındaki en büyük mutlak farkı döndürür."""
    a = degerlendirme_tensoru(yol)
    b = onisleme.yukle(yol)[0]
    fark = float(np.max(np.abs(a - b)))
    if not np.allclose(a, b, atol=1e-6):
        raise AssertionError(f"K-26 önişleme uyumsuzluğu: max_fark={fark}")
    return fark


def makro_f1_ve_dogruluk(gercek: np.ndarray, tahmin: np.ndarray, sinif_sayisi: int) -> tuple[float, float, dict[int, float]]:
    """Top-1 doğruluk, makro-F1 ve sınıf bazlı doğruluk hesaplar."""
    dogruluk = float(np.mean(gercek == tahmin)) if len(gercek) else 0.0
    f1ler: list[float] = []
    sinif_dogruluk: dict[int, float] = {}
    for i in range(sinif_sayisi):
        tp = int(np.sum((gercek == i) & (tahmin == i)))
        fp = int(np.sum((gercek != i) & (tahmin == i)))
        fn = int(np.sum((gercek == i) & (tahmin != i)))
        toplam = tp + fn
        sinif_dogruluk[i] = float(tp / toplam) if toplam else 0.0
        if toplam > 0:
            f1ler.append(float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
    makro_f1 = float(np.mean(f1ler)) if f1ler else 0.0
    return dogruluk, makro_f1, sinif_dogruluk


def _tohum_sabitle(tohum: int) -> None:
    import torch

    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)


class _RastgeleDikAciDondur:
    """PIL görüntüsünü verilen olasılıkla 90/180/270 derece döndürür (Windows pickle uyumlu).

    Not (G-34 / canlı test): TrashNet görsellerinin çoğu yatay (landscape) olduğu için
    yalnız ±25° döndürmede dikey metal kutu/şişeler belirsiz kalabiliyordu.
    """

    def __init__(self, olasilik: float):
        _oran_dogrula(ALAN_DIK_DONDURME, olasilik)
        self.olasilik = float(olasilik)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.olasilik <= 0.0 or random.random() >= self.olasilik:
            return img
        return img.rotate(random.choice((90, 180, 270)), expand=True)


class _AtikVeriSeti:
    """Windows spawn ve Linux fork DataLoader'ları ile uyumlu hafif veri seti sarmalayıcısı."""

    def __init__(self, ornekler: list[Ornek], egitim_mi: bool, dik_dondurme_olasiligi: float = 0.0):
        # PR #74 inceleme notu: doğrudan sınıf çağrısında da negatif olasılık kontrolü çalışsın.
        _oran_dogrula(ALAN_DIK_DONDURME, dik_dondurme_olasiligi)
        self.ornekler = ornekler
        self.egitim_mi = egitim_mi
        self._pil_artirma = None
        self._silme = None
        if egitim_mi:
            from torchvision import transforms
            from torchvision.transforms import InterpolationMode

            adimlar: list[object] = []
            if dik_dondurme_olasiligi > 0.0:
                adimlar.append(_RastgeleDikAciDondur(dik_dondurme_olasiligi))
            adimlar.extend([
                transforms.RandomResizedCrop(
                    onisleme.BOYUT,
                    scale=(0.60, 1.0),
                    ratio=(0.75, 1.33),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.25),
                transforms.RandomApply([transforms.RandomRotation(25, interpolation=InterpolationMode.BILINEAR)], p=0.6),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3, interpolation=InterpolationMode.BILINEAR),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.35, hue=0.08),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
                transforms.RandomGrayscale(p=0.05),
            ])
            self._pil_artirma = transforms.Compose(adimlar)
            self._silme = transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)

    def __len__(self) -> int:
        return len(self.ornekler)

    def __getitem__(self, idx: int):
        import torch

        o = self.ornekler[idx]
        if self._pil_artirma is not None and self._silme is not None:
            with Image.open(o.yol) as img:
                artirilmis = self._pil_artirma(img.convert("RGB"))
            arr = onisleme.dizi_hazirla(np.asarray(artirilmis))[0]
            return self._silme(torch.from_numpy(arr.copy())), o.etiket
        return torch.from_numpy(degerlendirme_tensoru(o.yol).copy()), o.etiket


def _veri_seti_olustur(ornekler: list[Ornek], egitim_mi: bool, dik_dondurme_olasiligi: float = 0.0):
    return _AtikVeriSeti(ornekler, egitim_mi=egitim_mi, dik_dondurme_olasiligi=dik_dondurme_olasiligi)


def mobilenetv2_olustur(sinif_sayisi: int, dropout: float = 0.25, on_egitimli: bool = True):
    """Softmax'sız 4 ham logit çıkışlı MobileNetV2 modeli oluşturur (TIDL dostu)."""
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    agirlik = MobileNet_V2_Weights.IMAGENET1K_V2 if on_egitimli else None
    model = mobilenet_v2(weights=agirlik)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, sinif_sayisi),
    )
    return model


def _sonraki_ood_yigini(ood_durum: _OodDurum):
    if ood_durum.yineleyici is None:
        ood_durum.yineleyici = iter(ood_durum.yukleyici)
    try:
        x_dis, _ = next(ood_durum.yineleyici)
    except StopIteration:
        ood_durum.yineleyici = iter(ood_durum.yukleyici)
        x_dis, _ = next(ood_durum.yineleyici)
    return x_dis


def _bir_epoch_egit(model, yukleyici, kayip_fn, optimize, cihaz, scaler, ood_durum: _OodDurum | None = None) -> float:
    import torch

    model.train()
    toplam_kayip = 0.0
    toplam_ornek = 0
    amp_etkin = cihaz.type == "cuda"
    for x, y in yukleyici:
        x = x.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)
        optimize.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=cihaz.type, enabled=amp_etkin):
            if ood_durum is not None:
                # PR #74 inceleme notu: BatchNorm2d hareketli ortalamalarının saf OOD geçişiyle
                # kaymaması için ID + OOD yığınları tek ileri geçişte birleştirilir (Liu et al. 2020).
                x_dis = _sonraki_ood_yigini(ood_durum).to(cihaz, non_blocking=True)
                n_ic = len(x)
                logit_birlesik = model(torch.cat([x, x_dis], dim=0))
                logit = logit_birlesik[:n_ic]
                logit_dis = logit_birlesik[n_ic:]
                kayip = kayip_fn(logit, y) + ood_durum.agirlik * enerji_marj_kaybi(
                    logit, logit_dis, ood_durum.marj_ic, ood_durum.marj_dis
                )
            else:
                logit = model(x)
                kayip = kayip_fn(logit, y)
        if amp_etkin:
            scaler.scale(kayip).backward()
            scaler.step(optimize)
            scaler.update()
        else:
            kayip.backward()
            optimize.step()
        toplam_kayip += float(kayip.item()) * len(y)
        toplam_ornek += len(y)
    return toplam_kayip / max(toplam_ornek, 1)


def _degerlendir(model, yukleyici, kayip_fn, cihaz, sinif_sayisi: int) -> dict:
    import torch

    model.eval()
    toplam_kayip = 0.0
    logit_parcalari = []
    gercek_parcalari = []
    with torch.no_grad():
        for x, y in yukleyici:
            x = x.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)
            logit = model(x)
            toplam_kayip += float(kayip_fn(logit, y).item()) * len(y)
            logit_parcalari.append(logit.cpu().numpy())
            gercek_parcalari.append(y.cpu().numpy())

    logitler = np.concatenate(logit_parcalari, axis=0)
    gercek = np.concatenate(gercek_parcalari, axis=0)
    tahmin = np.argmax(logitler, axis=1)
    dogruluk, makro_f1, sinif_dog = makro_f1_ve_dogruluk(gercek, tahmin, sinif_sayisi)
    return {
        "kayip": toplam_kayip / max(len(gercek), 1),
        "dogruluk": dogruluk,
        "makro_f1": makro_f1,
        "sinif_dogruluk": sinif_dog,
        "logitler": logitler,
        "gercek": gercek,
        "tahmin": tahmin,
    }


def _secim_skoru_hesapla(sonuc: dict, val_ornekler: list[Ornek], sinif_sayisi: int) -> tuple[float, float | None]:
    """Çok kaynaklı val setinde genel F1 + saha (TACO) F1 dengeli seçim skoru hesaplar."""
    saha_indeks = [i for i, o in enumerate(val_ornekler) if "trashnet" not in o.kaynak.lower()]
    if len(saha_indeks) < sinif_sayisi:
        return sonuc["makro_f1"], None
    _, saha_f1, _ = makro_f1_ve_dogruluk(
        sonuc["gercek"][saha_indeks],
        sonuc["tahmin"][saha_indeks],
        sinif_sayisi,
    )
    return 0.55 * sonuc["makro_f1"] + 0.45 * saha_f1, saha_f1


def _asama_egit(
    model,
    asama_adi: str,
    epoch_sayisi: int,
    train_yukleyici,
    val_yukleyici,
    val_ornekler: list[Ornek],
    sinif_sayisi: int,
    kayip_fn,
    optimize,
    zamanlayici,
    cihaz,
    scaler,
    en_iyi: dict,
    gecmis: list[dict],
) -> None:
    import copy

    for ep in range(1, epoch_sayisi + 1):
        tr_kayip = _bir_epoch_egit(model, train_yukleyici, kayip_fn, optimize, cihaz, scaler, en_iyi.get("_ood_durum"))
        if zamanlayici is not None:
            zamanlayici.step()
        val_sonuc = _degerlendir(model, val_yukleyici, kayip_fn, cihaz, sinif_sayisi)
        skor, saha_f1 = _secim_skoru_hesapla(val_sonuc, val_ornekler, sinif_sayisi)
        kayit = {
            "asama": asama_adi,
            "epoch": ep,
            "train_kayip": round(tr_kayip, 4),
            "val_kayip": round(val_sonuc["kayip"], 4),
            "val_dogruluk": round(val_sonuc["dogruluk"], 4),
            "val_makro_f1": round(val_sonuc["makro_f1"], 4),
            "val_saha_f1": round(saha_f1, 4) if saha_f1 is not None else None,
            "secim_skoru": round(skor, 4),
        }
        gecmis.append(kayit)
        saha_not = f" saha_f1={saha_f1:.4f}" if saha_f1 is not None else ""
        print(
            f"[{asama_adi} {ep:02d}/{epoch_sayisi:02d}] "
            f"tr_loss={tr_kayip:.4f} val_loss={val_sonuc['kayip']:.4f} "
            f"val_acc={val_sonuc['dogruluk']:.4f} val_f1={val_sonuc['makro_f1']:.4f}{saha_not}",
            flush=True,
        )
        if skor > en_iyi["skor"]:
            en_iyi["skor"] = skor
            en_iyi["durum"] = copy.deepcopy(model.state_dict())
            en_iyi["val_sonuc"] = val_sonuc
            en_iyi["kayit"] = kayit


def onnx_ihrac_ve_dogrula(model, cikti_yolu: Path, dogrulama_ornekleri: list[Path]) -> dict:
    """Modeli sabit (1, 3, 224, 224) float32, opset=13, Softmax'sız tek ONNX dosyasına aktarır."""
    import onnx
    import onnxruntime as ort
    import torch

    model_cpu = model.to("cpu").eval()
    sahte = torch.zeros((1, 3, onisleme.BOYUT, onisleme.BOYUT), dtype=torch.float32)
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)

    ihrac_arg = {
        "opset_version": ONNX_OPSET,
        "do_constant_folding": True,
        "input_names": [GIRIS_ADI],
        "output_names": [CIKIS_ADI],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        ihrac_arg["dynamo"] = False

    torch.onnx.export(model_cpu, sahte, str(cikti_yolu), **ihrac_arg)

    onnx_model = onnx.load(str(cikti_yolu))
    onnx.checker.check_model(onnx_model)
    dugum_turleri = sorted({n.op_type for n in onnx_model.graph.node})
    opset = next((o.version for o in onnx_model.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset != ONNX_OPSET:
        raise RuntimeError(f"Beklenen opset {ONNX_OPSET}, üretilen: {opset}")

    oturum = ort.InferenceSession(str(cikti_yolu), providers=["CPUExecutionProvider"])
    en_buyuk_fark = 0.0
    for yol in dogrulama_ornekleri[:8]:
        x_np = onisleme.yukle(yol)
        with torch.no_grad():
            y_pt = model_cpu(torch.from_numpy(x_np)).numpy()
        y_ort = oturum.run(None, {GIRIS_ADI: x_np})[0]
        en_buyuk_fark = max(en_buyuk_fark, float(np.max(np.abs(y_pt - y_ort))))
    if en_buyuk_fark > 1e-3:
        raise RuntimeError(f"PyTorch-ONNX çıktı farkı yüksek: {en_buyuk_fark}")

    return {
        "opset": opset,
        "boyut_mb": round(cikti_yolu.stat().st_size / (1024 * 1024), 3),
        "dugum_turleri": dugum_turleri,
        "pytorch_onnx_max_fark": round(en_buyuk_fark, 7),
    }


def _govde_dondur(model, donuk_blok: int | None) -> None:
    """donuk_blok None ise tüm gövdeyi, sayı ise ilk N MobileNetV2 bloğunu dondurur."""
    for blok_idx, katman in enumerate(model.features):
        acik = False if donuk_blok is None else (blok_idx >= donuk_blok)
        for p in katman.parameters():
            p.requires_grad = acik


def _ood_yukleyici_hazirla(ood_ornekler: list[Ornek] | None, ayar: EgitimAyari, pin: bool) -> _OodDurum | None:
    if ayar.ood_agirlik > 0.0 and not ood_ornekler:
        raise ValueError("--ood-agirlik > 0 için en az bir --ood-dizinleri verilmelidir")
    if not ood_ornekler:
        return None
    if ayar.ood_agirlik <= 0.0:
        print(
            "UYARI: --ood-dizinleri verildi ancak --ood-agirlik=0 olduğu için Outlier Exposure kapalı.",
            file=sys.stderr,
        )
        return None
    import torch
    from torch.utils.data import DataLoader

    # PR #74 inceleme notu: küçük son OOD yığınının mean() ile tam yığın ağırlığı almaması için
    # len(ood) > yigin olduğunda drop_last=True kullanılır.
    son_at = len(ood_ornekler) > ayar.yigin
    yukleyici = DataLoader(
        _veri_seti_olustur(ood_ornekler, egitim_mi=True, dik_dondurme_olasiligi=ayar.dik_dondurme_olasiligi),
        batch_size=min(ayar.yigin, len(ood_ornekler)),
        shuffle=True,
        drop_last=son_at,
        num_workers=ayar.isci,
        pin_memory=pin,
        generator=torch.Generator().manual_seed(ayar.tohum + 1),
    )
    print(
        f"Outlier Exposure etkin: ood={len(ood_ornekler)} | "
        f"agirlik={ayar.ood_agirlik} | marj=({ayar.ood_marj_ic}, {ayar.ood_marj_dis}) | drop_last={son_at}"
    )
    return _OodDurum(yukleyici, ayar.ood_agirlik, ayar.ood_marj_ic, ayar.ood_marj_dis)


def _hiperparametre_ozeti(ayar: EgitimAyari, ood_durum: _OodDurum | None, ood_sayisi: int) -> dict:
    etkin = ood_durum is not None
    return {
        "isima_epoch": ayar.isima_epoch,
        "ince_ayar_epoch": ayar.ince_ayar_epoch,
        "donuk_blok": ayar.donuk_blok,
        "yigin": ayar.yigin,
        "lr_baslik": ayar.lr_baslik,
        "lr_govde": ayar.lr_govde,
        "agirlik_azaltma": ayar.agirlik_azaltma,
        "etiket_yumusatma": ayar.etiket_yumusatma,
        "dropout": ayar.dropout,
        "saha_orani": ayar.saha_orani,
        "dik_dondurme_olasiligi": ayar.dik_dondurme_olasiligi,
        "ood_agirlik": ayar.ood_agirlik if etkin else 0.0,
        "ood_marj_ic": ayar.ood_marj_ic if etkin else None,
        "ood_marj_dis": ayar.ood_marj_dis if etkin else None,
        "ood_ornek_sayisi": ood_sayisi if etkin else 0,
    }


def _en_iyi_val_ozeti(val_sonuc: dict | None, siniflar: list[str], kayit: dict | None) -> dict:
    if val_sonuc is None:
        return {"dogruluk": None, "makro_f1": None, "sinif_dogruluk": {}, "secilen_epoch": kayit}
    return {
        "dogruluk": round(val_sonuc["dogruluk"], 4),
        "makro_f1": round(val_sonuc["makro_f1"], 4),
        "sinif_dogruluk": {siniflar[k]: round(v, 4) for k, v in val_sonuc["sinif_dogruluk"].items()},
        "secilen_epoch": kayit,
    }


def egit_ve_ihrac_et(
    train_ornekler: list[Ornek],
    val_ornekler: list[Ornek],
    siniflar: list[str],
    onnx_cikti: Path,
    ayar: EgitimAyari,
    val_logit_cikti: Path | None = None,
    ood_ornekler: list[Ornek] | None = None,
) -> dict:
    """2 aşamalı MobileNetV2 eğitimi yürütür, en iyi val ağırlığını ONNX'e aktarır."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    baslangic = time.perf_counter()
    _tohum_sabitle(ayar.tohum)
    onisleme_farki = onisleme_uyumunu_dogrula(val_ornekler[0].yol)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz} | train={len(train_ornekler)} | val={len(val_ornekler)} | siniflar={siniflar}")

    agirliklar = ornek_agirliklari_hesapla(train_ornekler, ayar.saha_orani)
    ornekleme = WeightedRandomSampler(
        weights=torch.as_tensor(agirliklar, dtype=torch.double),
        num_samples=len(train_ornekler),
        replacement=True,
        generator=torch.Generator().manual_seed(ayar.tohum),
    )
    pin = cihaz.type == "cuda"
    train_yukleyici = DataLoader(
        _veri_seti_olustur(train_ornekler, egitim_mi=True, dik_dondurme_olasiligi=ayar.dik_dondurme_olasiligi),
        batch_size=ayar.yigin,
        sampler=ornekleme,
        num_workers=ayar.isci,
        pin_memory=pin,
    )
    val_yukleyici = DataLoader(
        _veri_seti_olustur(val_ornekler, egitim_mi=False),
        batch_size=ayar.yigin,
        shuffle=False,
        num_workers=ayar.isci,
        pin_memory=pin,
    )

    ood_durum = _ood_yukleyici_hazirla(ood_ornekler, ayar, pin)

    model = mobilenetv2_olustur(len(siniflar), dropout=ayar.dropout, on_egitimli=ayar.on_egitimli).to(cihaz)
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=ayar.etiket_yumusatma)
    scaler = torch.amp.GradScaler("cuda", enabled=cihaz.type == "cuda")
    en_iyi: dict = {"skor": -1.0, "durum": None, "val_sonuc": None, "kayit": None, "_ood_durum": ood_durum}
    gecmis: list[dict] = []

    # Aşama 1: gövde dondurulur, yalnızca sınıflandırıcı başlık ısıtılır
    _govde_dondur(model, None)
    if ayar.isima_epoch > 0:
        opt1 = torch.optim.AdamW(model.classifier.parameters(), lr=ayar.lr_baslik, weight_decay=ayar.agirlik_azaltma)
        _asama_egit(
            model, "isima", ayar.isima_epoch, train_yukleyici, val_yukleyici, val_ornekler,
            len(siniflar), kayip_fn, opt1, None, cihaz, scaler, en_iyi, gecmis,
        )

    # Aşama 2: erken ImageNet katmanları (features[:donuk_blok]) korunur, üst bloklar ince ayarlanır
    _govde_dondur(model, ayar.donuk_blok)
    if ayar.ince_ayar_epoch > 0:
        acik_govde = [p for p in model.features.parameters() if p.requires_grad]
        param_gruplari = [{"params": model.classifier.parameters(), "lr": ayar.lr_govde * 4.0}]
        if acik_govde:
            param_gruplari.insert(0, {"params": acik_govde, "lr": ayar.lr_govde})
        opt2 = torch.optim.AdamW(param_gruplari, weight_decay=ayar.agirlik_azaltma)
        zam2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ayar.ince_ayar_epoch, eta_min=1e-6)
        _asama_egit(
            model, "ince-ayar", ayar.ince_ayar_epoch, train_yukleyici, val_yukleyici, val_ornekler,
            len(siniflar), kayip_fn, opt2, zam2, cihaz, scaler, en_iyi, gecmis,
        )

    if en_iyi["durum"] is not None:
        model.load_state_dict(en_iyi["durum"])

    onnx_bilgi = onnx_ihrac_ve_dogrula(model, onnx_cikti, [o.yol for o in val_ornekler[:8]])
    if val_logit_cikti is not None and en_iyi["val_sonuc"] is not None:
        val_logit_cikti.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            val_logit_cikti,
            logitler=en_iyi["val_sonuc"]["logitler"],
            gercek=en_iyi["val_sonuc"]["gercek"],
            nesne_id=np.array([o.nesne_id for o in val_ornekler]),
            kaynak=np.array([o.kaynak for o in val_ornekler]),
            siniflar=np.array(siniflar),
        )

    sure_sn = round(time.perf_counter() - baslangic, 1)
    val_sonuc = en_iyi["val_sonuc"]
    return {
        "mimari": "MobileNetV2",
        "agirlik_kaynagi": AGIRLIK_KAYNAGI if ayar.on_egitimli else "rastgele",
        "cihaz": str(cihaz),
        "sure_sn": sure_sn,
        "tohum": ayar.tohum,
        "sinif_sirasi": siniflar,
        "class_to_idx": {s: i for i, s in enumerate(siniflar)},
        "train_ornek": len(train_ornekler),
        "val_ornek": len(val_ornekler),
        "k26_onisleme_max_fark": onisleme_farki,
        "en_iyi_val": _en_iyi_val_ozeti(val_sonuc, siniflar, en_iyi["kayit"]),
        "onnx": onnx_bilgi,
        "hiperparametreler": _hiperparametre_ozeti(ayar, ood_durum, len(ood_ornekler or ())),
    }


def argumanlari_al() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Game of Stones MobileNetV2 eğitimi ve ONNX (opset=13) ihracı.")
    ap.add_argument("girdi", type=Path, nargs="+", help="Eğitim havuzu klasörleri (ör. trashnet_egitim taco_ek_egitim)")
    ap.add_argument("--siniflar", type=Path, default=Path("test-seti/siniflar.txt"))
    ap.add_argument("--bolme-raporu", type=Path, default=Path("docs/bolme_raporu.json"))
    ap.add_argument("--cikti-onnx", type=Path, default=Path("model/model.onnx"))
    ap.add_argument("--rapor-cikti", type=Path, default=None, help="İsteğe bağlı eğitim özeti JSON yolu")
    ap.add_argument("--val-logit-cikti", type=Path, default=None, help="G-27 kalibrasyonu için val logit .npz yolu")
    ap.add_argument("--isima-epoch", type=int, default=5)
    ap.add_argument("--ince-ayar-epoch", type=int, default=16)
    ap.add_argument("--donuk-blok", type=int, default=10, help="İnce ayarda dondurulacak alt MobileNetV2 blok sayısı")
    ap.add_argument("--yigin", type=int, default=32)
    ap.add_argument("--lr-baslik", type=float, default=1.5e-3)
    ap.add_argument("--lr-govde", type=float, default=6e-5)
    ap.add_argument("--saha-orani", type=float, default=0.45, help="TACO/saha örnekleme oranı (0-1)")
    ap.add_argument("--dik-dondurme", type=float, default=0.0, help="90/180/270 derece döndürme olasılığı (0-1)")
    ap.add_argument("--ood-dizinleri", type=Path, nargs="*", default=[], help="Outlier Exposure için ayrı OOD eğitim klasörleri")
    ap.add_argument("--ood-agirlik", type=float, default=0.0, help="Enerji marjı Outlier Exposure kayıp katsayısı (0=kapalı)")
    ap.add_argument("--ood-marj-ic", type=float, default=-4.0, help="ID hedef üst enerji marjı (düşük = daha yüksek güven)")
    ap.add_argument("--ood-marj-dis", type=float, default=-1.5, help="OOD hedef alt enerji marjı (yüksek = belirsiz)")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--isci", type=int, default=0 if os.name == "nt" else 2, help="DataLoader num_workers")
    ap.add_argument("--on-egitimsiz", action="store_true", help="ImageNet ağırlığı indirmeden başlat (testler için)")
    return ap.parse_args()


def main() -> int:
    a = argumanlari_al()
    kok = Path.cwd()
    try:
        girdiler = [guvenli_yol_coz(g, kok=kok) for g in a.girdi]
        siniflar_yolu = guvenli_yol_coz(a.siniflar, kok=kok)
        rapor_yolu = guvenli_yol_coz(a.bolme_raporu, kok=kok)
        onnx_cikti = guvenli_yol_coz(a.cikti_onnx, kok=kok)
        rapor_cikti = guvenli_yol_coz(a.rapor_cikti, kok=kok) if a.rapor_cikti else None
        val_logit_cikti = guvenli_yol_coz(a.val_logit_cikti, kok=kok) if a.val_logit_cikti else None
        ood_dizinleri = [guvenli_yol_coz(d, kok=kok) for d in a.ood_dizinleri]
    except ValueError as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    siniflar, _ = sinif_eslemesi_oku(siniflar_yolu)
    val_idler, test_idler = k2_kimlikleri_oku(rapor_yolu)
    train_ornekler, val_ornekler = ornekleri_ayir(girdiler, siniflar, val_idler, test_idler)
    ood_ornekler = ood_ornekleri_topla(ood_dizinleri, test_idler, val_idler=val_idler) if ood_dizinleri else []
    ayar = EgitimAyari(
        isima_epoch=a.isima_epoch,
        ince_ayar_epoch=a.ince_ayar_epoch,
        donuk_blok=a.donuk_blok,
        yigin=a.yigin,
        lr_baslik=a.lr_baslik,
        lr_govde=a.lr_govde,
        saha_orani=a.saha_orani,
        tohum=a.tohum,
        isci=a.isci,
        on_egitimli=not a.on_egitimsiz,
        dik_dondurme_olasiligi=a.dik_dondurme,
        ood_agirlik=a.ood_agirlik,
        ood_marj_ic=a.ood_marj_ic,
        ood_marj_dis=a.ood_marj_dis,
    )
    ozet = egit_ve_ihrac_et(train_ornekler, val_ornekler, siniflar, onnx_cikti, ayar, val_logit_cikti, ood_ornekler)
    if rapor_cikti is not None:
        rapor_cikti.parent.mkdir(parents=True, exist_ok=True)
        rapor_cikti.write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

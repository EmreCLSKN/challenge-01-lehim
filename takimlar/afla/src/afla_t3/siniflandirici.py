"""AFLA incir sınıflandırıcısı.

UV (365 nm) ışık altında çekilmiş tek bir incir görüntüsünü "temiz" ya da "supheli" (aflatoksin
şüphesi) olarak sınıflandırır. Model bir YOLO26n dedektörüdür: inciri bulur ve sınıfını verir; karar
en güçlü tespitin iki sınıf skorundan çıkar.

Çıkarım ONNX Runtime ile yapılır. Kartta TI'ın TIDLExecutionProvider'ı varsa ve model/artifacts/
klasöründe bu model için derlenmiş TIDL dosyaları bulunuyorsa model T3 Gemstone O1'in C7x DSP + MMA
hızlandırıcısında çalışır; yoksa aynı ONNX modeli CPU'da (Cortex-A53) çalışır. Hangi yolun
kullanıldığı `saglayici` özelliğinde tutulur ve sonuçlara yazılır.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_DIZINI = Path(__file__).resolve().parents[2] / "model"
TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"
SINAMA_SN = 60  # hızlandırıcının ilk sonucu vermesi için tanınan süre


def ortadan_kirp(bgr: np.ndarray, oran: float) -> np.ndarray:
    """Kareyi bozmadan modelin en-boy oranına (4:3) getirir: 16:9 kamerada yanlardan kırpar."""
    h, w = bgr.shape[:2]
    if abs(w / h - oran) < 0.01:
        return bgr
    if w / h > oran:
        yeni = int(round(h * oran))
        x0 = (w - yeni) // 2
        return bgr[:, x0:x0 + yeni]
    yeni = int(round(w / oran))
    y0 = (h - yeni) // 2
    return bgr[y0:y0 + yeni]


def tidl_yanit_veriyor(model_dizini: Path, artifacts: str, sure: float = SINAMA_SN) -> bool:
    """Ayrı süreçte TIDL oturumu açıp tek çıkarım yapar; sure içinde sonuç gelmezse False.

    Kartta oturum açılıp ilk çıkarımın hiç dönmediği görüldü. Takılan çağrı aynı süreçten
    kesilemediği için deneme, öldürülebilen ayrı bir süreçte yapılır.
    shortcut: yalnız başlangıçtaki takılmayı yakalar, çıkarım ortasında takılma görülürse genişletin.
    """
    kod = ("import sys; from afla_t3.siniflandirici import TIDL, Siniflandirici as S; "
           "m = S(sys.argv[1], artifacts=sys.argv[2], sina=False); m.isin(1); "
           "sys.stdout.flush(); import os; os._exit(0 if m.saglayici == TIDL else 1)")
    yol = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]))
    surec = subprocess.Popen([sys.executable, "-c", kod, str(model_dizini), artifacts],
                             env={**os.environ, "PYTHONPATH": yol},
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        return surec.wait(timeout=sure) == 0
    except subprocess.TimeoutExpired:
        surec.kill()  # wait() yok: sürücüde bekleyen süreç hemen ölmeyebilir
        return False


@dataclass
class Tahmin:
    sinif: str              # "temiz" ya da "supheli"
    p_supheli: float        # modelin "supheli" olasılığı (0..1)
    on_isleme_ms: float     # yeniden boyutlandırma + normalizasyon (CPU)
    cikarim_ms: float       # model (TIDL ya da CPU) + çıktının çözülmesi
    kutu: tuple[int, int, int, int] | None = None  # incirin girdi karesindeki yeri; None = incir bulunamadı

    @property
    def toplam_ms(self) -> float:
        return self.on_isleme_ms + self.cikarim_ms


class Siniflandirici:
    def __init__(self, model_dizini: Path = MODEL_DIZINI, hizlandirici: bool = True,
                 log=print, artifacts: str = "artifacts", sina: bool = True) -> None:
        import onnxruntime as ort  # kartta TI'ın derlemesi (t3-onnxruntime)

        model_dizini = Path(model_dizini)
        bilgi = json.loads((model_dizini / "model_bilgi.json").read_text(encoding="utf-8"))
        self.bilgi = bilgi
        self.siniflar: list[str] = bilgi["siniflar"]
        self.supheli_no = self.siniflar.index("supheli")
        self.genislik, self.yukseklik = bilgi["girdi_boyutu"]          # W, H
        self.ortalama = np.array(bilgi["ortalama"], np.float32).reshape(3, 1, 1)
        self.std = np.array(bilgi["std"], np.float32).reshape(3, 1, 1)
        self.esik = float(bilgi["supheli_esigi"])
        self.en_az_guven = float(bilgi["en_az_guven"])
        onnx_yolu = str(model_dizini / bilgi["onnx"])
        # artifacts/ = 8 bit TIDL derlemesi
        artifacts = model_dizini / artifacts
        self.artifacts = artifacts.name

        so = ort.SessionOptions()
        self.saglayici = CPU
        self.oturum = None
        if hizlandirici:
            mevcut = ort.get_available_providers()
            if TIDL not in mevcut:
                log(f"UYARI: {TIDL} yok (mevcut: {mevcut}); CPU kullanılacak")
            elif not (artifacts / "allowedNode.txt").is_file():
                log(f"UYARI: {artifacts} içinde TIDL dosyaları yok; CPU kullanılacak")
            elif sina and not tidl_yanit_veriyor(model_dizini, artifacts.name):
                log("UYARI: hızlandırıcı deneme çıkarımına yanıt vermedi; CPU kullanılacak")
            else:
                secenekler = {"artifacts_folder": str(artifacts), "platform": "J7",
                              "version": "7.2", "debug_level": 0}
                try:
                    self.oturum = ort.InferenceSession(
                        onnx_yolu, providers=[TIDL, CPU], provider_options=[secenekler, {}],
                        sess_options=so)
                    self.saglayici = TIDL
                except Exception as hata:  # noqa: BLE001 - her durumda CPU'ya düşülür
                    log(f"UYARI: TIDL oturumu açılamadı, CPU kullanılacak: {hata}")
        if self.oturum is None:
            self.oturum = ort.InferenceSession(onnx_yolu, providers=[CPU], sess_options=so)
        self.girdi_adi = self.oturum.get_inputs()[0].name

    # ------------------------------------------------------------------ ön işleme
    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 kare -> 1x3xHxW float32 (RGB, 0..1; normalizasyon model_bilgi.json'dan)."""
        kare = ortadan_kirp(bgr, self.genislik / self.yukseklik)
        kare = cv2.resize(kare, (self.genislik, self.yukseklik), interpolation=cv2.INTER_AREA)
        kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        x = kare.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - self.ortalama) / self.std
        return x[np.newaxis]

    # ------------------------------------------------------------------ çıkarım
    def tespit(self, girdi: np.ndarray) -> tuple[float, tuple[float, float, float, float] | None]:
        """(şüpheli olasılığı, model girdisindeki kutu). Her çıktı 1x6xHxW: sol, üst, sağ, alt
        uzaklıkları (hücre birimi) ve iki sınıfın logit'i."""
        en_iyi = None
        sinif_skoru = np.zeros(len(self.siniflar))
        for c in self.oturum.run(None, {self.girdi_adi: girdi}):
            skor = 1 / (1 + np.exp(-c[0, 4:].astype(np.float64)))
            sinif_skoru = np.maximum(sinif_skoru, skor.max(axis=(1, 2)))
            _, y, x = np.unravel_index(skor.argmax(), skor.shape)
            if en_iyi is None or skor.max() > en_iyi[0]:
                adim = self.genislik / c.shape[3]
                sol, ust, sag, alt = c[0, :4, y, x]
                en_iyi = (skor.max(), ((x + .5 - sol) * adim, (y + .5 - ust) * adim,
                                       (x + .5 + sag) * adim, (y + .5 + alt) * adim))
        p = float(sinif_skoru[self.supheli_no] / max(sinif_skoru.sum(), 1e-9))
        return p, en_iyi[1] if en_iyi[0] >= self.en_az_guven else None

    def tahmin(self, bgr: np.ndarray) -> Tahmin:
        t0 = time.perf_counter()
        girdi = self.on_isle(bgr)
        t1 = time.perf_counter()
        p_supheli, kutu = self.tespit(girdi)
        t2 = time.perf_counter()
        if kutu is not None:  # model girdisinden asıl kareye
            h, w = bgr.shape[:2]
            olcek = min(w / self.genislik, h / self.yukseklik)
            x0, y0 = (w - self.genislik * olcek) / 2, (h - self.yukseklik * olcek) / 2
            kutu = tuple(int(round(v * olcek + k)) for v, k in zip(kutu, (x0, y0, x0, y0)))
        # incir bulunamadıysa güvenli taraf: ikinci kontrole gitsin
        sinif = "supheli" if kutu is None or p_supheli >= self.esik else "temiz"
        return Tahmin(sinif, p_supheli, (t1 - t0) * 1000, (t2 - t1) * 1000, kutu)

    def isin(self, tekrar: int = 5) -> None:
        """İlk çalıştırmalar (TIDL'in belleği hazırlaması) ölçüme girmesin."""
        sahte = np.zeros((1, 3, self.yukseklik, self.genislik), np.float32)
        for _ in range(tekrar):
            self.tespit(sahte)

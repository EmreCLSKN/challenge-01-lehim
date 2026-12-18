"""Titreşim sinyalinden 3 kanallı 64x64 spektrogram üreten saf NumPy ön işleme katmanı.

Eğitim (PC) ve çıkarım (T3 Gemstone O1) tarafları birebir aynı kodu kullanır.
Yalnızca NumPy gerektirir; kartta ek DSP kütüphanesi kurulumu olmadan <1 ms'de çalışır.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

PENCERE_UZUNLUGU = 2048
N_FFT = 128
ADIM = 30
GIRIS_YUKSEKLIK = 64
GIRIS_GENISLIK = 64
GIRIS_KANAL = 3

SINIFLAR = (
    "normal",
    "ic_bilezik",
    "dis_bilezik",
    "bilya",
)

SINIF_ETIKETLERI_TR = {
    "normal": "Normal Çalışma",
    "ic_bilezik": "İç Bilezik Arızası",
    "dis_bilezik": "Dış Bilezik Arızası",
    "bilya": "Bilya Arızası",
}

_HANN_PENCERE = np.hanning(N_FFT).astype(np.float32)


def sinyal_oku(dosya_yolu: Path) -> np.ndarray:
    """Diskten 1B titreşim penceresi okur (.npy veya tek sütunlu .csv)."""
    yol = Path(dosya_yolu)
    if yol.suffix.lower() == ".npy":
        veri = np.load(yol).astype(np.float32).reshape(-1)
    else:
        veri = np.loadtxt(yol, delimiter=",", dtype=np.float32).reshape(-1)

    if veri.size < PENCERE_UZUNLUGU:
        doldurulmus = np.zeros(PENCERE_UZUNLUGU, dtype=np.float32)
        doldurulmus[: veri.size] = veri
        return doldurulmus
    if veri.size > PENCERE_UZUNLUGU:
        return veri[:PENCERE_UZUNLUGU]
    return veri


def spektrogram_olustur(
    sinyal: np.ndarray,
    log_ort: float = 0.0,
    log_std: float = 1.0,
) -> np.ndarray:
    """2048 örneklik 1B titreşim sinyalini (3, 64, 64) float32 tensöre dönüştürür.

    Kanallar:
      0: Eğitim setine göre ölçeklenmiş log-STFT büyüklüğü (enerji + frekans imzası)
      1: Pencere içi normalize edilmiş log-STFT (kazanç/yükten bağımsız spektral biçim)
      2: Zaman ekseninde birinci fark (periyodik darbe/vuruş bileşenleri)
    """
    x = np.asarray(sinyal, dtype=np.float32).reshape(-1)
    if x.size != PENCERE_UZUNLUGU:
        if x.size < PENCERE_UZUNLUGU:
            x = np.pad(x, (0, PENCERE_UZUNLUGU - x.size))
        else:
            x = x[:PENCERE_UZUNLUGU]

    # DC bileşenini kaldır
    x = x - float(np.mean(x))

    # 64 zaman çerçevesi x 128 örnek oluştur (kopyasız stride görünümü)
    adim_bayt = x.strides[0]
    cerceveler = np.lib.stride_tricks.as_strided(
        x,
        shape=(GIRIS_GENISLIK, N_FFT),
        strides=(ADIM * adim_bayt, adim_bayt),
    )
    pencereli = cerceveler * _HANN_PENCERE[None, :]
    # rfft: (64 zaman, 65 frekans) -> DC'yi (0. bin) atarak (64 frekans, 64 zaman)
    spektrum = np.abs(np.fft.rfft(pencereli, axis=1))[:, 1 : GIRIS_YUKSEKLIK + 1].T
    log_mag = np.log1p(spektrum).astype(np.float32)

    # Kanal 0: global ölçekli log-STFT
    c0 = (log_mag - np.float32(log_ort)) / np.float32(max(log_std, 1e-6))

    # Kanal 1: pencere içi normalize spektral biçim
    yerel_ort = float(np.mean(log_mag))
    yerel_std = float(np.std(log_mag))
    c1 = (log_mag - np.float32(yerel_ort)) / np.float32(max(yerel_std, 1e-6))

    # Kanal 2: zamansal fark (darbe ve periyodik pik vurgusu)
    fark = np.zeros_like(c1)
    fark[:, 1:] = np.abs(c1[:, 1:] - c1[:, :-1])

    tens = np.stack((c0, c1, fark), axis=0).astype(np.float32)
    return tens


def ham_log_stft_hesapla(sinyal: np.ndarray) -> np.ndarray:
    """Eğitim setinde global ortalama/standart sapma bulmak için ham log-STFT döndürür."""
    x = np.asarray(sinyal, dtype=np.float32).reshape(-1)[:PENCERE_UZUNLUGU]
    x = x - float(np.mean(x))
    adim_bayt = x.strides[0]
    cerceveler = np.lib.stride_tricks.as_strided(
        x,
        shape=(GIRIS_GENISLIK, N_FFT),
        strides=(ADIM * adim_bayt, adim_bayt),
    )
    spektrum = np.abs(np.fft.rfft(cerceveler * _HANN_PENCERE[None, :], axis=1))[:, 1 : GIRIS_YUKSEKLIK + 1].T
    return np.log1p(spektrum).astype(np.float32)

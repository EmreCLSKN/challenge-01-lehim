"""Ortak sinyal işleme: WAV okuma/yazma, FIR süzgeçler, NFM telsiz kanalı benzetimi,
NFM demodülasyonu ve log-mel ön işleme. Yalnız numpy ve standart kütüphane kullanır
(kartta TI ortamına ek paket kurmamak için).

Akış (hem eğitim benzetiminde hem canlıda aynı demodülatör kullanılır):
  ses 16 kHz -> 300-3400 Hz bant -> ön vurgu -> sınırlayıcı -> FM (2.5 kHz sapma)
  -> taşıyıcı kayması + AWGN (12.5 kHz kanalda C/N) -> [squelch kuyruğu: taşıyıcı kesilir]
  -> IQ 32 kHz -> kanal süzgeci -> kuadratür demod -> geri vurgu -> bant -> 16 kHz ses
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

FS_SES = 16000            # modelin gördüğü ses örnekleme hızı
FS_IQ = 32000             # kanal (IQ) örnekleme hızı, benzetim ve canlıda aynı
SAPMA_HZ = 2500.0         # PMR446 (12.5 kHz kanal) tepe frekans sapması
KANAL_HZ = 12500.0
BANT = (300.0, 3400.0)
TAU_VURGU = 750e-6        # ön/geri vurgu zaman sabiti

# log-mel
N_FFT = 512
PENCERE = 400             # 25 ms
ADIM = 160                # 10 ms
N_MEL = 40
F_MIN, F_MAX = 100.0, 4000.0
SURE_S = 1.0
N_CERCEVE = 1 + (int(FS_SES * SURE_S) - PENCERE) // ADIM   # 98


# --------------------------------------------------------------------------- WAV
def wav_oku(yol: Path | str) -> tuple[np.ndarray, int]:
    with wave.open(str(yol), "rb") as w:
        fs, n, kan, gen = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        ham = w.readframes(n)
    if gen == 2:
        x = np.frombuffer(ham, "<i2").astype(np.float32) / 32768.0
    elif gen == 1:
        x = (np.frombuffer(ham, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif gen == 4:
        x = np.frombuffer(ham, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"desteklenmeyen örnek genişliği: {gen}")
    if kan > 1:
        x = x.reshape(-1, kan).mean(axis=1)
    return x, fs


def ses_oku(yol: Path | str) -> tuple[np.ndarray, int]:
    """WAV'ı standart kütüphaneyle; opus/ogg/flac'ı soundfile ile; m4a/mp3/webm'i ffmpeg ile okur (mono)."""
    yol = Path(yol)
    if yol.suffix.lower() == ".wav":
        try:
            return wav_oku(yol)
        except (wave.Error, ValueError):
            pass
    try:
        import soundfile as sf
        x, fs = sf.read(str(yol), dtype="float32", always_2d=True)
        return x.mean(axis=1), fs
    except Exception:
        import subprocess
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(yol), "-ac", "1", "-ar", "16000",
                            "-f", "s16le", "-"], capture_output=True, check=True)
        return np.frombuffer(r.stdout, "<i2").astype(np.float32) / 32768.0, 16000


def wav_yaz(yol: Path | str, x: np.ndarray, fs: int = FS_SES) -> None:
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((y * 32767.0).astype("<i2").tobytes())


def yeniden_ornekle(x: np.ndarray, fs_eski: int, fs_yeni: int) -> np.ndarray:
    """FFT ile yeniden örnekleme (kısa kayıtlar için)."""
    if fs_eski == fs_yeni:
        return x.astype(np.float32)
    n_yeni = int(round(len(x) * fs_yeni / fs_eski))
    X = np.fft.rfft(x)
    k = n_yeni // 2 + 1
    Y = np.zeros(k, complex)
    m = min(k, len(X))
    Y[:m] = X[:m]
    return (np.fft.irfft(Y, n_yeni) * (n_yeni / len(x))).astype(np.float32)


def sabit_uzunluk(x: np.ndarray, n: int = int(FS_SES * SURE_S), kaydir: int = 0) -> np.ndarray:
    """Ortalayıp kaydirma kadar ötele, n örneğe kırp/sıfırla doldur (taşan kısım atılır)."""
    y = np.zeros(n, np.float32)
    bas = (n - len(x)) // 2 + int(kaydir)
    k0, k1 = max(0, -bas), min(len(x), n - bas)
    if k1 > k0:
        y[bas + k0:bas + k1] = x[k0:k1]
    return y


def etkin_aralik(x: np.ndarray, oran: float = 0.1) -> tuple[int, int]:
    """Konuşmanın (enerjinin) bulunduğu örnek aralığı."""
    c = np.lib.stride_tricks.sliding_window_view(x, 160)[::160]
    e = (c ** 2).mean(1)
    i = np.where(e > oran * e.max())[0] if e.max() > 0 else np.array([0])
    return int(i[0] * 160), int(min(len(x), (i[-1] + 1) * 160))


# --------------------------------------------------------------------------- süzgeçler
def fir_alcak(taps: int, fc: float, fs: float) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * fc / fs * np.sinc(2 * fc / fs * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


def fir_bant(taps: int, f1: float, f2: float, fs: float) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    w = np.hamming(taps)
    h = (2 * f2 / fs * np.sinc(2 * f2 / fs * n) - 2 * f1 / fs * np.sinc(2 * f1 / fs * n)) * w
    return h.astype(np.float32)


def suz(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.convolve(x, h, mode="same").astype(x.dtype)


def on_vurgu_fir(fs: float) -> np.ndarray:
    a = np.exp(-1.0 / (fs * TAU_VURGU))
    return np.array([1.0, -a], np.float32) / (1.0 - a)


def geri_vurgu_fir(fs: float) -> np.ndarray:
    """Birinci derece geri vurgunun kesilmiş dürtü yanıtı (IIR yerine FIR: numpy döngüsüz)."""
    a = np.exp(-1.0 / (fs * TAU_VURGU))
    n = int(np.ceil(6 * TAU_VURGU * fs))
    return ((1.0 - a) * a ** np.arange(n)).astype(np.float32)


class AkisFIR:
    """Bloklar halinde gelen veri için durumlu FIR + seyreltme (canlı hat)."""

    def __init__(self, h: np.ndarray, seyrelt: int = 1, karmasik: bool = False):
        self.h = h[::-1].astype(np.complex64 if karmasik else np.float32)
        self.D = seyrelt
        self.kuyruk = np.zeros(len(h) - 1, self.h.dtype)
        self.faz = 0

    def isle(self, x: np.ndarray) -> np.ndarray:
        z = np.concatenate([self.kuyruk, x.astype(self.h.dtype)])
        L = len(self.h)
        self.kuyruk = z[-(L - 1):] if L > 1 else z[:0]
        pencereler = np.lib.stride_tricks.sliding_window_view(z, L)
        secili = pencereler[self.faz::self.D]
        y = secili @ self.h
        toplam = len(pencereler) - self.faz
        self.faz = (-toplam) % self.D
        return y


# --------------------------------------------------------------------------- NFM kanal
def ses_hazirla(ses16: np.ndarray, seviye: float, rng: np.random.Generator, ust_hz: float = BANT[1]) -> np.ndarray:
    """Telsiz verici ses zinciri: bant (üst sınır cihaza göre 2.4-3.4 kHz), ön vurgu, seviye, sınırlayıcı."""
    x = suz(ses16, fir_bant(127, BANT[0], ust_hz, FS_SES))
    x = np.convolve(x, on_vurgu_fir(FS_SES), mode="same")
    tepe = np.percentile(np.abs(x), 99.5) + 1e-9
    x = np.clip(x / tepe * seviye, -1.0, 1.0)        # aşırı sapma sınırlayıcısı
    return x.astype(np.float32)


def nfm_module(mesaj32: np.ndarray, rng: np.random.Generator, kayma_hz: float = 0.0) -> np.ndarray:
    t = np.arange(len(mesaj32)) / FS_IQ
    faz = 2 * np.pi * SAPMA_HZ / FS_IQ * np.cumsum(mesaj32) + 2 * np.pi * kayma_hz * t + rng.uniform(0, 2 * np.pi)
    return np.exp(1j * faz).astype(np.complex64)


def awgn(n: int, cn_db: float, rng: np.random.Generator, *,
         fs: float = FS_IQ, kanal_hz: float = KANAL_HZ) -> np.ndarray:
    """Birim taşıyıcı için kanal içi C/N gürültüsü; varsayılan NFM 12.5 kHz."""
    sigma2 = (fs / kanal_hz) / 10 ** (cn_db / 10)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(sigma2 / 2)).astype(np.complex64)


def telsiz_kanali(ses16: np.ndarray, cn_db: float, rng: np.random.Generator, *,
                  on_tasiyici_s: float = 0.0, kuyruk_s: float = 0.0,
                  seviye: float = 1.0, kayma_hz: float = 0.0, ust_hz: float = BANT[1]) -> np.ndarray:
    """Ses -> NFM IQ (32 kHz). Başta modülasyonsuz taşıyıcı, sonda taşıyıcısız gürültü
    (alıcının squelch kapanmadan önceki 'şşt' kuyruğu) eklenebilir."""
    m = ses_hazirla(ses16, seviye, rng, ust_hz)
    m32 = yeniden_ornekle(m, FS_SES, FS_IQ)
    m32 = np.concatenate([np.zeros(int(on_tasiyici_s * FS_IQ), np.float32), m32])
    iq = nfm_module(m32, rng, kayma_hz)
    if kuyruk_s > 0:
        iq = np.concatenate([iq, np.zeros(int(kuyruk_s * FS_IQ), np.complex64)])
    return iq + awgn(len(iq), cn_db, rng)


def tasiyicisiz(n_s: float, rng: np.random.Generator) -> np.ndarray:
    """Taşıyıcı yokken alıcının duyduğu gürültü (squelch açıkken)."""
    n = int(n_s * FS_IQ)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1).astype(np.complex64)


_H_KANAL = fir_alcak(63, 6500.0, FS_IQ)
_H_BANT = fir_bant(127, *BANT, FS_IQ)
_H_GERI = geri_vurgu_fir(FS_IQ)
_H_16 = fir_alcak(63, 7000.0, FS_IQ)


def nfm_demodule(iq32: np.ndarray, kanal_suz: bool = True) -> np.ndarray:
    """IQ 32 kHz -> ses 16 kHz (yaklaşık [-1, 1]). Canlı hat bloklar için AkisDemod kullanır."""
    x = np.convolve(iq32, _H_KANAL, mode="same") if kanal_suz else iq32
    d = np.angle(x[1:] * np.conj(x[:-1]))
    d = np.concatenate([d[:1], d]) * FS_IQ / (2 * np.pi * SAPMA_HZ)
    d = np.clip(d, -4.0, 4.0)
    d = np.convolve(d, _H_GERI, mode="full")[: len(d)]
    d = np.convolve(d, _H_BANT, mode="same")
    d = np.convolve(d, _H_16, mode="same")[::2]
    return (0.5 * d).astype(np.float32)


def hf_gurultu(iq32: np.ndarray) -> float:
    """Gürültü squelch'i ölçüsü: demod çıkışında ses bandı üstündeki (6-10 kHz) güç.
    Taşıyıcı güçlüyken küçük, taşıyıcı yokken büyük. Klasik telsizlerin yaptığı ölçü."""
    x = np.convolve(iq32, _H_KANAL, mode="same")
    d = np.angle(x[1:] * np.conj(x[:-1])) * FS_IQ / (2 * np.pi * SAPMA_HZ)
    y = np.convolve(d, _H_HF, mode="valid")
    return float(np.mean(y ** 2))


_H_HF = fir_bant(63, 6000.0, 10000.0, FS_IQ)


# --------------------------------------------------------------------------- log-mel
def _hz_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filtreleri() -> np.ndarray:
    noktalar = _mel_hz(np.linspace(_hz_mel(F_MIN), _hz_mel(F_MAX), N_MEL + 2))
    frek = np.fft.rfftfreq(N_FFT, 1.0 / FS_SES)
    fb = np.zeros((N_MEL, len(frek)), np.float32)
    for i in range(N_MEL):
        a, b, c = noktalar[i], noktalar[i + 1], noktalar[i + 2]
        fb[i] = np.clip(np.minimum((frek - a) / (b - a), (c - frek) / (c - b)), 0.0, None)
    return fb


_FB = mel_filtreleri()
_HANN = np.hanning(PENCERE).astype(np.float32)


def log_mel(ses16: np.ndarray) -> np.ndarray:
    """1 s ses -> [N_MEL, N_CERCEVE] normalize log-mel (bant başına ortalama çıkarılır,
    toplam sapmaya bölünür: kazanç ve kanal renklenmesine dayanıklı)."""
    x = sabit_uzunluk(ses16.astype(np.float32))
    c = np.lib.stride_tricks.sliding_window_view(x, PENCERE)[::ADIM][:N_CERCEVE] * _HANN
    S = np.abs(np.fft.rfft(c, N_FFT)) ** 2
    M = np.log(S @ _FB.T + 1e-6).T
    M = M - M.mean(axis=1, keepdims=True)
    return (M / (M.std() + 1e-3)).astype(np.float32)


def model_girdisi(mel: np.ndarray) -> np.ndarray:
    return mel[None, None].astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------- WFM yayın (FM radyo)
FS_WFM = 256000           # yayın kanalı IQ hızı
WFM_SAPMA_HZ = 75000.0
WFM_KANAL_HZ = 200000.0
TAU_WFM = 50e-6           # Avrupa/Türkiye geri vurgu

_H_WKANAL = fir_alcak(63, 100000.0, FS_WFM)
_H_W16 = fir_alcak(255, 3800.0, FS_WFM)   # 16 kHz'e inmeden önce, model 4 kHz'e kadar bakıyor


def _vurgu(fs: float, tau: float):
    a = np.exp(-1.0 / (fs * tau))
    on = np.array([1.0, -a], np.float32) / (1.0 - a)
    geri = ((1.0 - a) * a ** np.arange(int(np.ceil(6 * tau * fs)))).astype(np.float32)
    return on, geri


_W_ON, _W_GERI = _vurgu(FS_WFM, TAU_WFM)


def wfm_kanali(ses16: np.ndarray, cn_db: float, rng: np.random.Generator, seviye: float = 0.8) -> np.ndarray:
    """Ses -> yayın FM IQ (256 kHz, mono). C/N 200 kHz kanal içinde."""
    m = yeniden_ornekle(ses16, FS_SES, FS_WFM)
    m = np.convolve(m, _W_ON, mode="same")
    m = np.clip(m / (np.percentile(np.abs(m), 99.5) + 1e-9) * seviye, -1, 1)
    faz = 2 * np.pi * WFM_SAPMA_HZ / FS_WFM * np.cumsum(m) + rng.uniform(0, 2 * np.pi)
    iq = np.exp(1j * faz).astype(np.complex64)
    sigma2 = (FS_WFM / WFM_KANAL_HZ) / 10 ** (cn_db / 10)
    g = (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))) * np.sqrt(sigma2 / 2)
    return iq + g.astype(np.complex64)


def wfm_demodule(iq256: np.ndarray) -> np.ndarray:
    x = np.convolve(iq256, _H_WKANAL, mode="same")
    d = np.angle(x[1:] * np.conj(x[:-1]))
    d = np.concatenate([d[:1], d]) * FS_WFM / (2 * np.pi * WFM_SAPMA_HZ)
    d = np.convolve(d, _W_GERI, mode="full")[: len(d)]
    p = np.lib.stride_tricks.sliding_window_view(np.pad(d, (len(_H_W16) // 2, len(_H_W16) // 2)), len(_H_W16))
    return (p[::FS_WFM // FS_SES] @ _H_W16).astype(np.float32)[: len(d) // (FS_WFM // FS_SES)]


# --------------------------------------------------------------------------- canlı alıcı
class CanliAlici:
    """RTL-SDR'dan gelen 1.024 MS/s IQ bloklarını bir kanala indirip 16 kHz ses üretir.
    mod='nfm': 1.024M -> 256k -> 32k, NFM demod, gürültü squelch ölçüsü.
    mod='wfm': 1.024M -> 256k, yayın FM demod.
    Ham IQ ve ses diske yazılmaz."""

    def __init__(self, mod: str, fs_giris: int, kayma_hz: float):
        if fs_giris % FS_WFM:
            raise ValueError("fs_giris 256 kHz'in katı olmalı (ör. 1024000)")
        self.mod = mod
        self.fs = fs_giris
        self.kayma = kayma_hz
        self.n = 0
        d1 = fs_giris // FS_WFM
        self.s1 = AkisFIR(fir_alcak(16 * d1 + 1, 100000.0 if mod == "wfm" else 60000.0, fs_giris), d1, karmasik=True)
        self.onceki = np.complex64(1)
        if mod == "nfm":
            self.s2 = AkisFIR(fir_alcak(129, 6500.0, FS_WFM), FS_WFM // FS_IQ, karmasik=True)
            self.geri = AkisFIR(geri_vurgu_fir(FS_IQ))
            self.bant = AkisFIR(_H_BANT)
            self.hf = AkisFIR(_H_HF)
            self.d16 = AkisFIR(_H_16, 2)
        else:
            self.s2 = AkisFIR(_H_WKANAL, 1, karmasik=True)
            self.geri = AkisFIR(_W_GERI)
            self.d16 = AkisFIR(_H_W16, FS_WFM // FS_SES)

    def isle(self, iq: np.ndarray) -> tuple[np.ndarray, float]:
        t = (self.n + np.arange(len(iq))) / self.fs
        self.n += len(iq)
        x = self.s2.isle(self.s1.isle(iq * np.exp(-2j * np.pi * self.kayma * t).astype(np.complex64)))
        z = np.concatenate([[self.onceki], x])
        self.onceki = x[-1] if len(x) else self.onceki
        fs_k = FS_IQ if self.mod == "nfm" else FS_WFM
        sapma = SAPMA_HZ if self.mod == "nfm" else WFM_SAPMA_HZ
        d = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32) * fs_k / (2 * np.pi * sapma)
        if self.mod == "nfm":
            hf = float(np.mean(self.hf.isle(d) ** 2)) if len(d) else 0.0
            d = np.clip(d, -4.0, 4.0)
            ses = 0.5 * self.d16.isle(self.bant.isle(self.geri.isle(d)))
            return ses.astype(np.float32), hf
        ses = self.d16.isle(self.geri.isle(d))
        return ses.astype(np.float32), float(np.mean(np.abs(x) ** 2)) if len(x) else 0.0


def cu8_coz(ham: bytes) -> np.ndarray:
    u = np.frombuffer(ham, np.uint8).astype(np.float32)
    u = (u - 127.5) / 127.5
    return (u[0::2] + 1j * u[1::2]).astype(np.complex64)


class AkisYukselt:
    """Tam sayı oranında, durumlu çok fazlı FIR enterpolasyonu."""

    def __init__(self, oran: int):
        self.oran = oran
        h = oran * fir_alcak(16 * oran + 1, 0.45 * FS_SES, FS_SES * oran)
        self.fazlar = [AkisFIR(h[i::oran]) for i in range(oran)]

    def isle(self, x: np.ndarray) -> np.ndarray:
        return np.stack([f.isle(x) for f in self.fazlar], axis=1).ravel()


class CanliKanal:
    """Eğitimdeki NFM/WFM kanalının nedensel, sürekli taşıyıcılı sürümü.

    telsiz_kanali/wfm_kanali ve demodülatörleriyle aynı bant, vurgu,
    sapma, sınırlayıcı ve kanal içi AWGN kullanılır. Çevrimdışı FFT/same
    yerine durumlu FIR uygulanır. 20 ms çerçeveler okuma sınırlarından
    bağımsız seviye kontrolü sağlar; en fazla 20 ms ses içeride bekler.
    Rastgele eğitim kaydırmaları ve taşıyıcı aç/kapa kuyrukları eklenmez.
    """

    def __init__(self, mod: str, cn_db: float, rng=None):
        if mod not in ("nfm", "wfm"):
            raise ValueError("kanal nfm veya wfm olmalı")
        self.mod, self.cn = mod, cn_db
        self.rng = rng if rng is not None else np.random.default_rng()
        self.fs = FS_IQ if mod == "nfm" else FS_WFM
        self.sapma = SAPMA_HZ if mod == "nfm" else WFM_SAPMA_HZ
        self.kanal_hz = KANAL_HZ if mod == "nfm" else WFM_KANAL_HZ
        self.faz = float(self.rng.uniform(0, 2 * np.pi))
        self.onceki = np.complex64(1)
        self.bekleyen = np.zeros(0, np.float32)
        self.cerceve = FS_SES // 50
        self.tepe = 1.0
        self.yukselt = AkisYukselt(self.fs // FS_SES)
        if mod == "nfm":
            self.tx_bant = AkisFIR(fir_bant(127, *BANT, FS_SES))
            self.on = AkisFIR(on_vurgu_fir(FS_SES))
            self.kanal = AkisFIR(_H_KANAL, karmasik=True)
            self.geri = AkisFIR(_H_GERI)
            self.rx_bant = AkisFIR(_H_BANT)
            self.d16 = AkisFIR(_H_16, FS_IQ // FS_SES)
        else:
            self.on = AkisFIR(_W_ON)
            self.kanal = AkisFIR(_H_WKANAL, karmasik=True)
            self.geri = AkisFIR(_W_GERI)
            self.d16 = AkisFIR(_H_W16, FS_WFM // FS_SES)

    def _cerceve_isle(self, ses):
        m = (self.on.isle(self.tx_bant.isle(ses)) if self.mod == "nfm"
             else self.on.isle(self.yukselt.isle(ses)))
        # Eğitimdeki %99.5 tepe sınırlayıcısının yavaş bırakmalı canlı karşılığı.
        self.tepe = max(float(np.percentile(np.abs(m), 99.5)),
                        self.tepe * 0.98, 1e-3)
        m = np.clip(m / self.tepe * (1.0 if self.mod == "nfm" else 0.8), -1, 1)
        if self.mod == "nfm":
            m = self.yukselt.isle(m)
        faz = self.faz + (2 * np.pi * self.sapma / self.fs) * np.cumsum(m, dtype=np.float64)
        self.faz = float(faz[-1] % (2 * np.pi))
        iq = np.exp(1j * faz).astype(np.complex64)
        iq += awgn(len(iq), self.cn, self.rng, fs=self.fs, kanal_hz=self.kanal_hz)
        x = self.kanal.isle(iq)
        z = np.concatenate([[self.onceki], x])
        self.onceki = x[-1]
        d = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32) * self.fs / (2 * np.pi * self.sapma)
        if self.mod == "nfm":
            d = self.rx_bant.isle(self.geri.isle(np.clip(d, -4, 4)))
            return (0.5 * self.d16.isle(d)).astype(np.float32)
        return self.d16.isle(self.geri.isle(d)).astype(np.float32)

    def isle(self, ses16: np.ndarray, *, son: bool = False) -> np.ndarray:
        self.bekleyen = np.concatenate([self.bekleyen, ses16])
        sonuc = []
        tam = len(self.bekleyen) // self.cerceve * self.cerceve
        for bas in range(0, tam, self.cerceve):
            sonuc.append(self._cerceve_isle(self.bekleyen[bas:bas + self.cerceve]))
        self.bekleyen = self.bekleyen[tam:].copy()
        if son and len(self.bekleyen):
            sonuc.append(self._cerceve_isle(self.bekleyen))
            self.bekleyen = np.zeros(0, np.float32)
        return np.concatenate(sonuc) if sonuc else np.zeros(0, np.float32)

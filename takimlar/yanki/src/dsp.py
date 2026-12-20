"""Shared signal processing for training, evaluation and the live pipeline.

WAV I/O, FIR filters, NFM radio channel simulation, NFM/WFM demodulation and log-mel
features. Only NumPy and the standard library are used so that nothing has to be added
to the TI Edge AI environment on the board.

Signal chain (the training simulation and the live pipeline share the same demodulator)::

    audio 16 kHz -> 300-3400 Hz band -> pre-emphasis -> limiter -> FM (2.5 kHz deviation)
    -> carrier offset + AWGN (C/N in a 12.5 kHz channel) -> [squelch tail: carrier drops]
    -> IQ 32 kHz -> channel filter -> quadrature demod -> de-emphasis -> band -> 16 kHz audio
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

AUDIO_RATE = 16000  # sample rate seen by the model
IQ_RATE = 32000  # NFM channel (IQ) rate, same in simulation and live
NFM_DEVIATION_HZ = 2500.0  # PMR446 (12.5 kHz channel) peak deviation
NFM_CHANNEL_HZ = 12500.0
VOICE_BAND = (300.0, 3400.0)
NFM_EMPHASIS_TAU = 750e-6  # pre/de-emphasis time constant

# log-mel
N_FFT = 512
WIN_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MELS = 40
F_MIN, F_MAX = 100.0, 4000.0
WINDOW_S = 1.0
N_FRAMES = 1 + (int(AUDIO_RATE * WINDOW_S) - WIN_LENGTH) // HOP_LENGTH  # 98


# --------------------------------------------------------------------------- audio I/O


def read_wav(path: Path | str) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file as mono float32 in [-1, 1] and return ``(samples, rate)``."""
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        n_frames = wav.getnframes()
        n_channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        raw = wav.readframes(n_frames)
    if sample_width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sample_width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"desteklenmeyen örnek genişliği: {sample_width}")
    if n_channels > 1:
        x = x.reshape(-1, n_channels).mean(axis=1)
    return x, rate


def read_audio(path: Path | str) -> tuple[np.ndarray, int]:
    """Read any audio file as mono float32.

    WAV is read with the standard library, opus/ogg/flac with ``soundfile`` and
    m4a/mp3/webm through ``ffmpeg`` (resampled to 16 kHz).
    """
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            return read_wav(path)
        except (wave.Error, ValueError):
            pass
    try:
        import soundfile as sf

        x, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return x.mean(axis=1), rate
    except Exception:
        import subprocess

        result = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000"]
            + ["-f", "s16le", "-"],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(result.stdout, "<i2").astype(np.float32) / 32768.0, 16000


def write_wav(path: Path | str, x: np.ndarray, rate: int = AUDIO_RATE) -> None:
    """Write mono float audio as a 16-bit PCM WAV file, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((y * 32767.0).astype("<i2").tobytes())


def resample(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Resample with the FFT (intended for short recordings)."""
    if rate_in == rate_out:
        return x.astype(np.float32)
    n_out = int(round(len(x) * rate_out / rate_in))
    spectrum = np.fft.rfft(x)
    n_bins = n_out // 2 + 1
    out = np.zeros(n_bins, complex)
    m = min(n_bins, len(spectrum))
    out[:m] = spectrum[:m]
    return (np.fft.irfft(out, n_out) * (n_out / len(x))).astype(np.float32)


def fit_length(x: np.ndarray, n: int = int(AUDIO_RATE * WINDOW_S), shift: int = 0) -> np.ndarray:
    """Centre ``x`` in ``n`` samples, move it by ``shift``, and crop or zero-pad.

    Samples that fall outside the window are dropped.
    """
    y = np.zeros(n, np.float32)
    start = (n - len(x)) // 2 + int(shift)
    k0, k1 = max(0, -start), min(len(x), n - start)
    if k1 > k0:
        y[start + k0 : start + k1] = x[k0:k1]
    return y


def active_range(x: np.ndarray, ratio: float = 0.1) -> tuple[int, int]:
    """Return the sample range that holds the speech (energy above ``ratio`` of the peak)."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 160)[::160]
    energy = (frames**2).mean(1)
    idx = np.where(energy > ratio * energy.max())[0] if energy.max() > 0 else np.array([0])
    return int(idx[0] * 160), int(min(len(x), (idx[-1] + 1) * 160))


# --------------------------------------------------------------------------- filters


def fir_lowpass(taps: int, cutoff: float, rate: float) -> np.ndarray:
    """Hamming-windowed sinc low-pass FIR with unity DC gain."""
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff / rate * np.sinc(2 * cutoff / rate * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


def fir_bandpass(taps: int, f_low: float, f_high: float, rate: float) -> np.ndarray:
    """Hamming-windowed sinc band-pass FIR."""
    n = np.arange(taps) - (taps - 1) / 2
    window = np.hamming(taps)
    h = (
        2 * f_high / rate * np.sinc(2 * f_high / rate * n)
        - 2 * f_low / rate * np.sinc(2 * f_low / rate * n)
    ) * window
    return h.astype(np.float32)


def apply_fir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Zero-phase ("same" length) FIR filtering that keeps the input dtype."""
    return np.convolve(x, h, mode="same").astype(x.dtype)


def preemphasis_fir(rate: float) -> np.ndarray:
    """First-order pre-emphasis filter for the NFM time constant."""
    a = np.exp(-1.0 / (rate * NFM_EMPHASIS_TAU))
    return np.array([1.0, -a], np.float32) / (1.0 - a)


def deemphasis_fir(rate: float) -> np.ndarray:
    """Return the truncated impulse response of first-order de-emphasis (FIR, no loop)."""
    a = np.exp(-1.0 / (rate * NFM_EMPHASIS_TAU))
    n = int(np.ceil(6 * NFM_EMPHASIS_TAU * rate))
    return ((1.0 - a) * a ** np.arange(n)).astype(np.float32)


class StreamingFIR:
    """Stateful FIR filter with optional decimation for block-wise (live) data."""

    def __init__(self, h: np.ndarray, decimation: int = 1, complex_input: bool = False) -> None:
        self.h = h[::-1].astype(np.complex64 if complex_input else np.float32)
        self.decimation = decimation
        self.tail = np.zeros(len(h) - 1, self.h.dtype)
        self.phase = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        """Filter the next block and return the decimated output."""
        z = np.concatenate([self.tail, x.astype(self.h.dtype)])
        n_taps = len(self.h)
        self.tail = z[-(n_taps - 1) :] if n_taps > 1 else z[:0]
        windows = np.lib.stride_tricks.sliding_window_view(z, n_taps)
        selected = windows[self.phase :: self.decimation]
        y = selected @ self.h
        total = len(windows) - self.phase
        self.phase = (-total) % self.decimation
        return y


# --------------------------------------------------------------------------- NFM channel


def prepare_tx_audio(
    audio16: np.ndarray, level: float, rng: np.random.Generator, upper_hz: float = VOICE_BAND[1]
) -> np.ndarray:
    """Radio transmitter audio chain.

    Band limit (upper edge 2.4-3.4 kHz depending on the device), pre-emphasis, level and
    an over-deviation limiter.
    """
    x = apply_fir(audio16, fir_bandpass(127, VOICE_BAND[0], upper_hz, AUDIO_RATE))
    x = np.convolve(x, preemphasis_fir(AUDIO_RATE), mode="same")
    peak = np.percentile(np.abs(x), 99.5) + 1e-9
    x = np.clip(x / peak * level, -1.0, 1.0)  # over-deviation limiter
    return x.astype(np.float32)


def nfm_modulate(
    message32: np.ndarray, rng: np.random.Generator, offset_hz: float = 0.0
) -> np.ndarray:
    """Frequency-modulate a 32 kHz message into complex baseband IQ."""
    t = np.arange(len(message32)) / IQ_RATE
    phase = (
        2 * np.pi * NFM_DEVIATION_HZ / IQ_RATE * np.cumsum(message32)
        + 2 * np.pi * offset_hz * t
        + rng.uniform(0, 2 * np.pi)
    )
    return np.exp(1j * phase).astype(np.complex64)


def awgn(
    n: int,
    cn_db: float,
    rng: np.random.Generator,
    *,
    rate: float = IQ_RATE,
    channel_hz: float = NFM_CHANNEL_HZ,
) -> np.ndarray:
    """In-channel noise for a unit carrier at the given C/N (default: 12.5 kHz NFM)."""
    sigma2 = (rate / channel_hz) / 10 ** (cn_db / 10)
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return (noise * np.sqrt(sigma2 / 2)).astype(np.complex64)


def nfm_channel(
    audio16: np.ndarray,
    cn_db: float,
    rng: np.random.Generator,
    *,
    lead_carrier_s: float = 0.0,
    tail_s: float = 0.0,
    level: float = 1.0,
    offset_hz: float = 0.0,
    upper_hz: float = VOICE_BAND[1],
) -> np.ndarray:
    """Audio -> NFM IQ at 32 kHz.

    An unmodulated carrier can be added at the start and carrier-less noise at the end
    (the receiver's squelch tail before it closes).
    """
    message = prepare_tx_audio(audio16, level, rng, upper_hz)
    message32 = resample(message, AUDIO_RATE, IQ_RATE)
    message32 = np.concatenate([np.zeros(int(lead_carrier_s * IQ_RATE), np.float32), message32])
    iq = nfm_modulate(message32, rng, offset_hz)
    if tail_s > 0:
        iq = np.concatenate([iq, np.zeros(int(tail_s * IQ_RATE), np.complex64)])
    return iq + awgn(len(iq), cn_db, rng)


def carrierless_noise(duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Noise heard by the receiver when there is no carrier (squelch open)."""
    n = int(duration_s * IQ_RATE)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1).astype(np.complex64)


_H_CHANNEL = fir_lowpass(63, 6500.0, IQ_RATE)
_H_BAND = fir_bandpass(127, *VOICE_BAND, IQ_RATE)
_H_DEEMPHASIS = deemphasis_fir(IQ_RATE)
_H_TO_16K = fir_lowpass(63, 7000.0, IQ_RATE)
_H_HF = fir_bandpass(63, 6000.0, 10000.0, IQ_RATE)


def nfm_demodulate(iq32: np.ndarray, channel_filter: bool = True) -> np.ndarray:
    """IQ 32 kHz -> audio 16 kHz (about [-1, 1]).

    The live pipeline uses :class:`LiveReceiver`, which does the same block by block.
    """
    x = np.convolve(iq32, _H_CHANNEL, mode="same") if channel_filter else iq32
    d = np.angle(x[1:] * np.conj(x[:-1]))
    d = np.concatenate([d[:1], d]) * IQ_RATE / (2 * np.pi * NFM_DEVIATION_HZ)
    d = np.clip(d, -4.0, 4.0)
    d = np.convolve(d, _H_DEEMPHASIS, mode="full")[: len(d)]
    d = np.convolve(d, _H_BAND, mode="same")
    d = np.convolve(d, _H_TO_16K, mode="same")[::2]
    return (0.5 * d).astype(np.float32)


def hf_noise_power(iq32: np.ndarray) -> float:
    """Noise-squelch measure: demodulated power above the voice band (6-10 kHz).

    Small with a strong carrier, large without one, as in classic radios.
    """
    x = np.convolve(iq32, _H_CHANNEL, mode="same")
    d = np.angle(x[1:] * np.conj(x[:-1])) * IQ_RATE / (2 * np.pi * NFM_DEVIATION_HZ)
    y = np.convolve(d, _H_HF, mode="valid")
    return float(np.mean(y**2))


# --------------------------------------------------------------------------- log-mel


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """Triangular mel filterbank of shape ``[N_MELS, N_FFT // 2 + 1]``."""
    points = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / AUDIO_RATE)
    bank = np.zeros((N_MELS, len(freqs)), np.float32)
    for i in range(N_MELS):
        a, b, c = points[i], points[i + 1], points[i + 2]
        bank[i] = np.clip(np.minimum((freqs - a) / (b - a), (c - freqs) / (c - b)), 0.0, None)
    return bank


_MEL_BANK = mel_filterbank()
_HANN = np.hanning(WIN_LENGTH).astype(np.float32)


def log_mel(audio16: np.ndarray) -> np.ndarray:
    """1 s of audio -> normalised log-mel of shape ``[N_MELS, N_FRAMES]``.

    The per-band mean is removed and the result is divided by the overall standard
    deviation, which makes the feature robust to gain and channel colouring.
    """
    x = fit_length(audio16.astype(np.float32))
    frames = (
        np.lib.stride_tricks.sliding_window_view(x, WIN_LENGTH)[::HOP_LENGTH][:N_FRAMES] * _HANN
    )
    power = np.abs(np.fft.rfft(frames, N_FFT)) ** 2
    mel = np.log(power @ _MEL_BANK.T + 1e-6).T
    mel = mel - mel.mean(axis=1, keepdims=True)
    return (mel / (mel.std() + 1e-3)).astype(np.float32)


def model_input(mel: np.ndarray) -> np.ndarray:
    """Add batch and channel axes: ``[N_MELS, N_FRAMES]`` -> ``[1, 1, N_MELS, N_FRAMES]``."""
    return mel[None, None].astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------- WFM broadcast

WFM_IQ_RATE = 256000  # broadcast channel IQ rate
WFM_DEVIATION_HZ = 75000.0
WFM_CHANNEL_HZ = 200000.0
WFM_EMPHASIS_TAU = 50e-6  # Europe/Turkey de-emphasis

_H_WFM_CHANNEL = fir_lowpass(63, 100000.0, WFM_IQ_RATE)
_H_WFM_TO_16K = fir_lowpass(255, 3800.0, WFM_IQ_RATE)  # before 16 kHz; the model looks up to 4 kHz


def _emphasis_filters(rate: float, tau: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.exp(-1.0 / (rate * tau))
    pre = np.array([1.0, -a], np.float32) / (1.0 - a)
    de = ((1.0 - a) * a ** np.arange(int(np.ceil(6 * tau * rate)))).astype(np.float32)
    return pre, de


_WFM_PRE, _WFM_DE = _emphasis_filters(WFM_IQ_RATE, WFM_EMPHASIS_TAU)


def wfm_channel(
    audio16: np.ndarray, cn_db: float, rng: np.random.Generator, level: float = 0.8
) -> np.ndarray:
    """Audio -> mono broadcast FM IQ at 256 kHz, with C/N inside a 200 kHz channel."""
    m = resample(audio16, AUDIO_RATE, WFM_IQ_RATE)
    m = np.convolve(m, _WFM_PRE, mode="same")
    m = np.clip(m / (np.percentile(np.abs(m), 99.5) + 1e-9) * level, -1, 1)
    phase = 2 * np.pi * WFM_DEVIATION_HZ / WFM_IQ_RATE * np.cumsum(m) + rng.uniform(0, 2 * np.pi)
    iq = np.exp(1j * phase).astype(np.complex64)
    sigma2 = (WFM_IQ_RATE / WFM_CHANNEL_HZ) / 10 ** (cn_db / 10)
    noise = (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))) * np.sqrt(sigma2 / 2)
    return iq + noise.astype(np.complex64)


def wfm_demodulate(iq256: np.ndarray) -> np.ndarray:
    """Broadcast FM IQ at 256 kHz -> audio 16 kHz."""
    x = np.convolve(iq256, _H_WFM_CHANNEL, mode="same")
    d = np.angle(x[1:] * np.conj(x[:-1]))
    d = np.concatenate([d[:1], d]) * WFM_IQ_RATE / (2 * np.pi * WFM_DEVIATION_HZ)
    d = np.convolve(d, _WFM_DE, mode="full")[: len(d)]
    half = len(_H_WFM_TO_16K) // 2
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(d, (half, half)), len(_H_WFM_TO_16K))
    factor = WFM_IQ_RATE // AUDIO_RATE
    return (windows[::factor] @ _H_WFM_TO_16K).astype(np.float32)[: len(d) // factor]


# --------------------------------------------------------------------------- live receiver


class LiveReceiver:
    """Bring 1.024 MS/s RTL-SDR IQ blocks down to one channel and produce 16 kHz audio.

    ``mode='nfm'``: 1.024M -> 256k -> 32k, NFM demod and noise-squelch measure.
    ``mode='wfm'``: 1.024M -> 256k, broadcast FM demod.
    Neither raw IQ nor audio is written to disk.
    """

    def __init__(self, mode: str, input_rate: int, offset_hz: float) -> None:
        if input_rate % WFM_IQ_RATE:
            raise ValueError("giriş örnekleme hızı 256 kHz'in katı olmalı (ör. 1024000)")
        self.mode = mode
        self.rate = input_rate
        self.offset_hz = offset_hz
        self.n_samples = 0
        d1 = input_rate // WFM_IQ_RATE
        self.stage1 = StreamingFIR(
            fir_lowpass(16 * d1 + 1, 100000.0 if mode == "wfm" else 60000.0, input_rate),
            d1,
            complex_input=True,
        )
        self.previous = np.complex64(1)
        if mode == "nfm":
            self.stage2 = StreamingFIR(
                fir_lowpass(129, 6500.0, WFM_IQ_RATE), WFM_IQ_RATE // IQ_RATE, complex_input=True
            )
            self.deemphasis = StreamingFIR(deemphasis_fir(IQ_RATE))
            self.band = StreamingFIR(_H_BAND)
            self.hf = StreamingFIR(_H_HF)
            self.to_16k = StreamingFIR(_H_TO_16K, 2)
        else:
            self.stage2 = StreamingFIR(_H_WFM_CHANNEL, 1, complex_input=True)
            self.deemphasis = StreamingFIR(_WFM_DE)
            self.to_16k = StreamingFIR(_H_WFM_TO_16K, WFM_IQ_RATE // AUDIO_RATE)

    def process(self, iq: np.ndarray) -> tuple[np.ndarray, float]:
        """Return ``(audio16, measure)``.

        The measure is the 6-10 kHz noise power for NFM and the channel power for WFM.
        """
        t = (self.n_samples + np.arange(len(iq))) / self.rate
        self.n_samples += len(iq)
        mixer = np.exp(-2j * np.pi * self.offset_hz * t).astype(np.complex64)
        x = self.stage2.process(self.stage1.process(iq * mixer))
        z = np.concatenate([[self.previous], x])
        self.previous = x[-1] if len(x) else self.previous
        channel_rate = IQ_RATE if self.mode == "nfm" else WFM_IQ_RATE
        deviation = NFM_DEVIATION_HZ if self.mode == "nfm" else WFM_DEVIATION_HZ
        d = (
            np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32)
            * channel_rate
            / (2 * np.pi * deviation)
        )
        if self.mode == "nfm":
            hf = float(np.mean(self.hf.process(d) ** 2)) if len(d) else 0.0
            d = np.clip(d, -4.0, 4.0)
            audio = 0.5 * self.to_16k.process(self.band.process(self.deemphasis.process(d)))
            return audio.astype(np.float32), hf
        audio = self.to_16k.process(self.deemphasis.process(d))
        return audio.astype(np.float32), float(np.mean(np.abs(x) ** 2)) if len(x) else 0.0


def decode_cu8(raw: bytes) -> np.ndarray:
    """Decode interleaved unsigned 8-bit IQ (``rtl_sdr`` output) to complex64."""
    u = np.frombuffer(raw, np.uint8).astype(np.float32)
    u = (u - 127.5) / 127.5
    return (u[0::2] + 1j * u[1::2]).astype(np.complex64)


class StreamingUpsampler:
    """Stateful polyphase FIR interpolation by an integer factor."""

    def __init__(self, factor: int) -> None:
        self.factor = factor
        h = factor * fir_lowpass(16 * factor + 1, 0.45 * AUDIO_RATE, AUDIO_RATE * factor)
        self.phases = [StreamingFIR(h[i::factor]) for i in range(factor)]

    def process(self, x: np.ndarray) -> np.ndarray:
        """Upsample the next block."""
        return np.stack([phase.process(x) for phase in self.phases], axis=1).ravel()


class LiveChannelSimulator:
    """Causal, continuous-carrier version of the training NFM/WFM channel.

    Uses the same band, emphasis, deviation, limiter and in-channel AWGN as
    :func:`nfm_channel` / :func:`wfm_channel` and their demodulators, but with stateful FIR
    filters instead of offline FFT/"same" convolution. 20 ms frames give level control
    that does not depend on read boundaries; at most 20 ms of audio waits inside.
    Random training shifts and carrier on/off tails are not added.
    """

    def __init__(self, mode: str, cn_db: float, rng: np.random.Generator | None = None) -> None:
        if mode not in ("nfm", "wfm"):
            raise ValueError("kanal nfm veya wfm olmalı")
        self.mode, self.cn_db = mode, cn_db
        self.rng = rng if rng is not None else np.random.default_rng()
        self.rate = IQ_RATE if mode == "nfm" else WFM_IQ_RATE
        self.deviation = NFM_DEVIATION_HZ if mode == "nfm" else WFM_DEVIATION_HZ
        self.channel_hz = NFM_CHANNEL_HZ if mode == "nfm" else WFM_CHANNEL_HZ
        self.phase = float(self.rng.uniform(0, 2 * np.pi))
        self.previous = np.complex64(1)
        self.pending = np.zeros(0, np.float32)
        self.frame = AUDIO_RATE // 50
        self.peak = 1.0
        self.upsampler = StreamingUpsampler(self.rate // AUDIO_RATE)
        if mode == "nfm":
            self.tx_band = StreamingFIR(fir_bandpass(127, *VOICE_BAND, AUDIO_RATE))
            self.preemphasis = StreamingFIR(preemphasis_fir(AUDIO_RATE))
            self.channel = StreamingFIR(_H_CHANNEL, complex_input=True)
            self.deemphasis = StreamingFIR(_H_DEEMPHASIS)
            self.rx_band = StreamingFIR(_H_BAND)
            self.to_16k = StreamingFIR(_H_TO_16K, IQ_RATE // AUDIO_RATE)
        else:
            self.preemphasis = StreamingFIR(_WFM_PRE)
            self.channel = StreamingFIR(_H_WFM_CHANNEL, complex_input=True)
            self.deemphasis = StreamingFIR(_WFM_DE)
            self.to_16k = StreamingFIR(_H_WFM_TO_16K, WFM_IQ_RATE // AUDIO_RATE)

    def _process_frame(self, audio: np.ndarray) -> np.ndarray:
        if self.mode == "nfm":
            m = self.preemphasis.process(self.tx_band.process(audio))
        else:
            m = self.preemphasis.process(self.upsampler.process(audio))
        # Live counterpart of the training 99.5 % peak limiter, with slow release.
        self.peak = max(float(np.percentile(np.abs(m), 99.5)), self.peak * 0.98, 1e-3)
        m = np.clip(m / self.peak * (1.0 if self.mode == "nfm" else 0.8), -1, 1)
        if self.mode == "nfm":
            m = self.upsampler.process(m)
        phase = self.phase + (2 * np.pi * self.deviation / self.rate) * np.cumsum(
            m, dtype=np.float64
        )
        self.phase = float(phase[-1] % (2 * np.pi))
        iq = np.exp(1j * phase).astype(np.complex64)
        iq += awgn(len(iq), self.cn_db, self.rng, rate=self.rate, channel_hz=self.channel_hz)
        x = self.channel.process(iq)
        z = np.concatenate([[self.previous], x])
        self.previous = x[-1]
        d = (
            np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32)
            * self.rate
            / (2 * np.pi * self.deviation)
        )
        if self.mode == "nfm":
            d = self.rx_band.process(self.deemphasis.process(np.clip(d, -4, 4)))
            return (0.5 * self.to_16k.process(d)).astype(np.float32)
        return self.to_16k.process(self.deemphasis.process(d)).astype(np.float32)

    def process(self, audio16: np.ndarray, *, final: bool = False) -> np.ndarray:
        """Pass the next block through the channel; ``final`` flushes the partial frame."""
        self.pending = np.concatenate([self.pending, audio16])
        out = []
        full = len(self.pending) // self.frame * self.frame
        for start in range(0, full, self.frame):
            out.append(self._process_frame(self.pending[start : start + self.frame]))
        self.pending = self.pending[full:].copy()
        if final and len(self.pending):
            out.append(self._process_frame(self.pending))
            self.pending = np.zeros(0, np.float32)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

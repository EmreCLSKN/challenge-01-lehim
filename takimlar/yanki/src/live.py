"""Live demo: RTL-SDR -> channel -> [stage-1 squelch] -> demod -> 1 s window -> log-mel -> CNN.

Examples::

    python3 src/live.py --mode wfm --freq 95.3            # FM broadcast station (MHz)
    python3 src/live.py --mode nfm --freq 446.00625       # PMR446 channel 1, own traffic only
    python3 src/live.py --mode wfm --file rec.cu8 --freq 95.3 --center 95.05   # replay a recording
    python3 src/live.py --input mic --display
    python3 src/live.py --input stdin --channel-sim nfm --cn 12 --display
    sudo python3 src/live.py --mode nfm --freq 446.00625 --display --led GREEN   # alarm LED

By default neither audio nor raw IQ is written to disk. ``--alarm-record`` keeps the last
3 s of audio on an alarm; ``--bell`` rings the terminal bell; ``--led NAME`` lights
``/sys/class/leds/NAME`` for about a second on each alarm.
"""

from __future__ import annotations

import argparse
import math
import signal
import subprocess
import sys
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
from alarm_led import AlarmLed  # noqa: E402
from evaluate import HOP_S, StreamSmoother  # noqa: E402
from live_display import LiveDisplay, format_elapsed  # noqa: E402
from model import SCORE_METHODS, KeywordModel  # noqa: E402

SDR_BLOCK = 131072  # 0.128 s at 1.024 MS/s
MAX_PENDING_WINDOWS = 8  # most windows processed after one read
DEFAULT_RECORD_S = 3.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the command line."""
    ap = argparse.ArgumentParser(
        description="Canlı anahtar kelime yakalama (RTL-SDR, mikrofon, stdin)."
    )
    ap.add_argument("--input", choices=["sdr", "mic", "stdin"], default="sdr", help="giriş kaynağı")
    ap.add_argument("--audio-device", default="default", help="ALSA aygıtı (ör. plughw:1,0)")
    ap.add_argument(
        "--mic-rate", type=int, default=16000, help="mikrofon hızı; 16000'in katı (ör. 48000)"
    )
    ap.add_argument("--list-devices", action="store_true", help="arecord -l çalıştır ve çık")
    ap.add_argument(
        "--energy-gate",
        type=float,
        default=None,
        metavar="DBFS",
        help="ses girişinde enerji kapısı; vars: kapalı",
    )
    ap.add_argument("--channel-sim", choices=["none", "nfm", "wfm"], default="none")
    ap.add_argument(
        "--cn", type=float, default=12.0, metavar="DB", help="benzetim kanalında C/N (vars: 12 dB)"
    )
    ap.add_argument("--display", action="store_true", help="ANSI seviye/skor ve alarm ekranı")
    ap.add_argument(
        "--mode", choices=["nfm", "wfm"], help="demodülasyon: telsiz (nfm), yayın (wfm)"
    )
    ap.add_argument("--freq", type=float, help="dinlenecek kanal/istasyon, MHz")
    ap.add_argument(
        "--center", type=float, default=None, help="SDR merkez frekansı, MHz (vars: kanal - kayma)"
    )
    ap.add_argument("--sample-rate", type=int, default=1024000, help="SDR örnekleme hızı")
    ap.add_argument("--gain", default="30", help="SDR kazancı (rtl_sdr -g)")
    ap.add_argument("--file", default=None, help=".cu8 kayıttan oynat (rtl_sdr çıktısı)")
    ap.add_argument(
        "--squelch", type=float, default=0.4, help="NFM gürültü squelch eşiği (6-10 kHz güç)"
    )
    ap.add_argument("--threshold", type=float, default=None, help="kelime eşiği (vars: modeldeki)")
    ap.add_argument("--score", choices=SCORE_METHODS, default=None, help="vars: meta ya da max")
    ap.add_argument("--sensitive", action="store_true", help="sum yönteminde hassas eşik")
    ap.add_argument("--model-dir", default=None, help="vars: <kök>/model")
    ap.add_argument(
        "--root", default=str(Path(__file__).resolve().parents[1]), help="takım klasörü"
    )
    ap.add_argument("--verbose", action="store_true", help="alarm olmayan pencereleri de yaz")
    ap.add_argument(
        "--alarm-record",
        type=Path,
        metavar="DIR",
        default=None,
        help="geliştirme/teşhis seçeneği: alarmda son 3 s sesi WAV olarak sakla (vars: kapalı)",
    )
    ap.add_argument(
        "--full-record",
        type=Path,
        metavar="WAV",
        default=None,
        help="geliştirme/teşhis seçeneği: tüm 16 kHz sesi WAV'a yaz (vars: kapalı)",
    )
    ap.add_argument(
        "--record-seconds",
        type=float,
        default=None,
        help="geliştirme/teşhis: --alarm-record süresini değiştir (vars: 3 s); kayıt açmaz",
    )
    ap.add_argument("--bell", action="store_true", help="alarmda terminal zili çal")
    ap.add_argument(
        "--led",
        metavar="AD",
        default=None,
        help="alarmda /sys/class/leds/AD LED'ini ~1 s yak (ör. GREEN); vars: kapalı",
    )
    a = ap.parse_args(argv)
    if a.list_devices:
        return a
    if a.input == "sdr":
        if a.mode is None or a.freq is None:
            ap.error("SDR için --mode ve --freq gerekli")
        if a.channel_sim != "none" or a.energy_gate is not None:
            ap.error("--channel-sim ve --energy-gate yalnız mikrofon/stdin içindir")
    elif a.file:
        ap.error("--file yalnız SDR .cu8 girdisi içindir; ses için --input stdin kullanın")
    if a.input == "mic" and (a.mic_rate < 16000 or a.mic_rate % 16000):
        ap.error("--mic-rate 16000'in pozitif katı olmalı (16000, 32000, 48000, …)")
    if not math.isfinite(a.cn) or not -100 <= a.cn <= 100:
        ap.error("--cn -100 ile 100 dB arasında sonlu bir sayı olmalı")
    if a.energy_gate is not None and (not math.isfinite(a.energy_gate) or a.energy_gate > 0):
        ap.error("--energy-gate sonlu, en fazla 0 dBFS olmalı")
    if a.record_seconds is not None and (
        not math.isfinite(a.record_seconds) or a.record_seconds < 1 / 16000
    ):
        ap.error("--record-seconds en az bir örnek (1/16000 s) ve sonlu olmalı")
    return a


@contextmanager
def open_full_record(a: argparse.Namespace) -> Iterator[wave.Wave_write | None]:
    """Open the optional full recording; finish the WAV header on every exit, SIGTERM included."""

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    wav = None
    try:
        if a.full_record is not None:
            a.full_record.parent.mkdir(parents=True, exist_ok=True)
            wav = wave.open(str(a.full_record), "wb")
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
        yield wav
    finally:
        try:
            if wav is not None:
                wav.close()
        finally:
            signal.signal(signal.SIGTERM, previous)


@contextmanager
def open_source(a: argparse.Namespace, center_mhz: float | None) -> Iterator[IO[bytes]]:
    """Open the input byte stream: stdin, a .cu8 file, ``arecord`` or ``rtl_sdr``."""
    process = None
    source = None
    try:
        if a.input == "stdin":
            source = sys.stdin.buffer
        elif a.input == "sdr" and a.file:
            source = open(a.file, "rb")
        else:
            if a.input == "mic":
                command = ["arecord", "-D", a.audio_device, "-f", "S16_LE", "-r", str(a.mic_rate)]
                command += ["-c", "1", "-t", "raw"]
            else:
                command = ["rtl_sdr", "-f", str(int(center_mhz * 1e6)), "-s", str(a.sample_rate)]
                command += ["-g", a.gain, "-"]
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=None if a.input == "mic" else subprocess.DEVNULL,
            )
            source = process.stdout
        yield source
        if process is not None:
            code = process.wait(timeout=2)
            if code:
                raise OSError(f"{a.input} yakalama süreci {code} koduyla kapandı")
    finally:
        if source is not None and a.input != "stdin":
            source.close()
        if process is not None:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def pcm_blocks(source: IO[bytes], n_bytes: int) -> Iterator[bytes]:
    """Yield fixed-size, sample-aligned PCM blocks even if the pipe returns short reads."""
    read = getattr(source, "read1", source.read)
    pending = bytearray()
    while True:
        raw = read(n_bytes - len(pending))
        if not raw:
            if len(pending) % 2:
                print("UYARI: Son eksik s16le örneği (1 bayt) atıldı.", file=sys.stderr)
                del pending[-1:]
            if pending:
                yield bytes(pending)
            return
        pending.extend(raw)
        if len(pending) == n_bytes:
            yield bytes(pending)
            pending.clear()


def level_dbfs(audio: np.ndarray) -> float:
    """Mean power of ``audio`` in dBFS (-120 for an empty block)."""
    return 10 * math.log10(max(float(np.mean(audio**2)), 1e-12)) if len(audio) else -120.0


def audio_blocks(
    source: IO[bytes],
    a: argparse.Namespace,
    receiver: dsp.LiveReceiver | None,
    channel: dsp.LiveChannelSimulator | None,
) -> Iterator[tuple[np.ndarray, float, bool, float]]:
    """Yield ``(audio16, measure, gate_open, input_dbfs)`` for every input type."""
    if a.input == "sdr":
        while True:
            raw = source.read(2 * SDR_BLOCK)
            if not raw:
                return
            audio, measure = receiver.process(dsp.decode_cu8(raw))
            gate_open = (measure < a.squelch) if a.mode == "nfm" else True
            yield audio, measure, gate_open, level_dbfs(audio) if a.display else -120.0
    else:
        rate = a.mic_rate if a.input == "mic" else dsp.AUDIO_RATE
        factor = rate // dsp.AUDIO_RATE
        decimator = (
            dsp.StreamingFIR(dsp.fir_lowpass(32 * factor + 1, 7200, rate), factor)
            if factor > 1
            else None
        )
        dbfs, gate_open = -120.0, True
        for raw in pcm_blocks(source, 2 * int(rate * 0.128)):
            audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
            if decimator is not None:
                audio = decimator.process(audio)
            if not len(audio):
                continue
            dbfs = level_dbfs(audio)
            gate_open = a.energy_gate is None or dbfs >= a.energy_gate
            if channel is not None:
                audio = channel.process(audio)
            yield audio, dbfs, gate_open, dbfs
        if channel is not None:
            audio = channel.process(np.zeros(0, np.float32), final=True)
            if len(audio):
                yield audio, dbfs, gate_open, dbfs


@dataclass
class StreamStats:
    """Counters and per-window timings collected while the stream runs."""

    skipped: int = 0
    alarms: int = 0
    timings_ms: list[tuple[float, float]] = field(default_factory=list)


def main() -> int | None:
    """Run the live pipeline until the input ends or the user presses Ctrl+C."""
    a = parse_args()
    if a.list_devices:
        return subprocess.run(["arecord", "-l"], check=True).returncode

    root = Path(a.root)
    model = KeywordModel(
        a.model_dir or root / "model", a.threshold, method=a.score, sensitive=a.sensitive
    )
    classes, n_kw, threshold, tidl = model.classes, model.n_keywords, model.threshold, model.tidl
    center, receiver = None, None
    if a.input == "sdr":
        center = a.center if a.center is not None else a.freq - (0.25 if a.mode == "wfm" else 0.15)
        offset_hz = (a.freq - center) * 1e6
        receiver = dsp.LiveReceiver(a.mode, a.sample_rate, offset_hz)
        title = f"{a.mode.upper()} {a.freq} MHz, merkez {center} MHz"
    elif a.input == "mic":
        title = f"MİKROFON {a.audio_device} {a.mic_rate} Hz → 16000 Hz"
    else:
        title = "STDIN s16le 16000 Hz mono"
    title += (
        f", TIDL={'açık' if tidl else 'kapalı'}, kelimeler: {', '.join(classes[:n_kw])}, "
        f"skor {model.method}, eşik {threshold:.3f}"
    )
    if a.full_record is not None:
        title += f"\nTAM KAYIT: {a.full_record}"
    channel = dsp.LiveChannelSimulator(a.channel_sim, a.cn) if a.channel_sim != "none" else None
    if channel is not None:
        title += f"\nBENZETİM: {a.channel_sim.upper()} C/N {a.cn:g} dB"

    smoother = StreamSmoother(n_kw, threshold, model.consecutive, method=model.method)
    record_n = int((DEFAULT_RECORD_S if a.record_seconds is None else a.record_seconds) * 16000)
    stats = StreamStats()
    display = None
    led = None
    started = time.monotonic()
    try:
        if a.led:
            led = AlarmLed(a.led)
            state = "alarmda yanar" if led.enabled else "kullanılamıyor, uyarıya bakın"
            title += f"\nLED: {a.led} ({state})"
        with open_full_record(a) as full_wav, open_source(a, center) as source:
            if a.display:
                display = LiveDisplay(classes[:n_kw], threshold, title)
                display.draw(-120, True, force=True)
            else:
                print(title, flush=True)
            process_stream(
                source,
                a,
                receiver,
                channel,
                model,
                smoother,
                display,
                record_n,
                stats,
                full_wav,
                led,
            )
    except KeyboardInterrupt:
        pass
    finally:
        if led is not None:
            led.close()
        if display is not None:
            display.close()
        # Stream statistics stay valid after an interruption as well.
        if stats.skipped:
            print(
                f"UYARI: Toplam {stats.skipped} eski pencere gecikme nedeniyle atlandı.",
                file=sys.stderr,
            )
        timings = stats.timings_ms
        if a.display:
            mel_ms = sum(t[0] for t in timings) / len(timings) if timings else 0.0
            model_ms = sum(t[1] for t in timings) / len(timings) if timings else 0.0
            print(
                f"Özet: süre {time.monotonic() - started:.1f} s, {stats.alarms} alarm, "
                f"{len(timings)} pencere; ortalama log-mel {mel_ms:.2f} ms, "
                f"model {model_ms:.2f} ms; "
                f"NPU (tidl): {'evet' if tidl else 'hayır'}"
            )
        elif timings:
            t = np.array(timings)
            print(
                f"ortalama: log-mel {t[:, 0].mean():.2f} ms (CPU), model {t[:, 1].mean():.2f} ms "
                f"({'TIDL' if tidl else 'CPU'}), {len(t)} pencere"
            )
    return None


def process_stream(
    source: IO[bytes],
    a: argparse.Namespace,
    receiver: dsp.LiveReceiver | None,
    channel: dsp.LiveChannelSimulator | None,
    model: KeywordModel,
    smoother: StreamSmoother,
    display: LiveDisplay | None,
    record_n: int,
    stats: StreamStats,
    full_wav: wave.Wave_write | None = None,
    led: AlarmLed | None = None,
) -> None:
    """Cut 1 s windows every 0.25 s from the audio stream, score them and raise alarms."""
    classes, n_kw = model.classes, model.n_keywords
    n_window = int(dsp.AUDIO_RATE * dsp.WINDOW_S)
    hop = int(dsp.AUDIO_RATE * HOP_S)
    history_n = max(n_window, record_n) if a.alarm_record is not None else n_window
    buffer = np.zeros(0, np.float32)
    total, next_end, last_open = 0, n_window, -n_window
    for audio, measure, gate_open, dbfs in audio_blocks(source, a, receiver, channel):
        if display is not None:
            display.draw(dbfs, gate_open)
        if not len(audio):
            continue
        total += len(audio)
        if gate_open:
            last_open = total
        else:
            audio = np.zeros_like(audio)  # like a radio: audio is muted while squelch is closed
        if full_wav is not None:
            full_wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        # Absolute sample positions do not depend on USB block boundaries.
        # Keep the 3 s history of the oldest pending alarm in memory as well.
        buffer = np.concatenate([buffer, audio])[-(history_n + hop * MAX_PENDING_WINDOWS) :]
        buffer_start = total - len(buffer)
        pending = max(0, (total - next_end) // hop + 1)
        if pending > MAX_PENDING_WINDOWS:
            excess = pending - MAX_PENDING_WINDOWS
            next_end += excess * hop
            stats.skipped += excess
            print(
                f"UYARI: Gecikme nedeniyle {excess} eski pencere atlandı; toplam {stats.skipped}.",
                file=sys.stderr,
                flush=True,
            )

        while next_end <= total:
            window_end = next_end
            next_end += hop
            # In an open block the last open moment is this window's end; in a closed block it
            # is the end of the previous open block. Do not feed artificial scores.
            if window_end - min(last_open, window_end) >= n_window:
                continue
            end = window_end - buffer_start
            t_window = window_end / dsp.AUDIO_RATE
            t0 = time.perf_counter()
            mel = dsp.log_mel(buffer[end - n_window : end])
            t1 = time.perf_counter()
            p = model.scores(mel)
            t2 = time.perf_counter()
            stats.timings_ms.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3))
            hit = smoother.update(p, t_window)
            if hit:
                keyword = classes[hit[0]]
                stats.alarms += 1
                if led is not None:
                    led.flash()
                confidence = smoother.confidence if model.model_type == "classifier" else None
                if display is not None:
                    display.alarm(keyword, hit[1], t_window, confidence)
                else:
                    measure_name = "SQUELCH" if a.input == "sdr" else "DBFS"
                    conf_text = f"{confidence:.2f}" if confidence is not None else "uygulanmaz"
                    print(
                        f"[{format_elapsed(t_window):>11}] !!! ALARM: {keyword.upper():<12} "
                        f"skor={hit[1]:.3f} kelime_guveni={conf_text} "
                        f"{measure_name}={measure:.3f} !!!",
                        flush=True,
                    )
                if a.bell:
                    print("\a", end="", flush=True)
                if a.alarm_record is not None:
                    safe_name = (
                        "".join(c if c.isalnum() or c in "-_" else "_" for c in keyword) or "sinif"
                    )
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    path = a.alarm_record / f"{stamp}_{safe_name}.wav"
                    try:
                        dsp.write_wav(path, buffer[max(0, end - record_n) : end])
                    except OSError as error:
                        print(
                            f"UYARI: Alarm kaydı yazılamadı ({path}): {error}",
                            file=sys.stderr,
                            flush=True,
                        )
            elif a.verbose and display is None:
                measure_name = "squelch" if a.input == "sdr" else "dbfs"
                print(
                    f"[{format_elapsed(t_window):>11}] {classes[int(np.argmax(p[:n_kw]))]:<10} "
                    f"{p[:n_kw].max():.2f} {measure_name}={measure:.3f}",
                    flush=True,
                )
            if display is not None:
                display.draw(dbfs, gate_open, p[:n_kw], force=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.SubprocessError) as err:
        sys.exit(f"HATA: {err}")

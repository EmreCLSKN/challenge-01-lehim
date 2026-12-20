"""Optional alarm LED for the live demo, driven through ``/sys/class/leds/<name>/``.

On start the LED's trigger is set to ``none`` and the LED is switched off; each alarm lights
it for about a second; :meth:`AlarmLed.close` restores the original trigger and brightness.
Any problem (no such LED, no permission) prints a warning and disables the LED: the live
pipeline keeps running. Standard library only.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

LED_ROOT = Path("/sys/class/leds")
DEFAULT_ON_S = 1.0


def active_trigger(text: str) -> str:
    """Return the active trigger, the ``[bracketed]`` entry of a sysfs ``trigger`` file."""
    for item in text.split():
        if item.startswith("[") and item.endswith("]"):
            return item[1:-1]
    return "none"


class AlarmLed:
    """Light one LED for ``on_seconds`` per alarm and restore its state on :meth:`close`."""

    def __init__(self, name: str, on_seconds: float = DEFAULT_ON_S, root: Path = LED_ROOT) -> None:
        self.name = name
        self.on_seconds = on_seconds
        self.path = root / name
        self.enabled = False
        self._changed = False
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._saved_trigger = "none"
        self._saved_brightness = "0"
        self._on_value = "1"
        if not name or Path(name).name != name or name in (".", ".."):
            self._warn("geçersiz LED adı")
            return
        if not (self.path / "brightness").is_file():
            self._warn(f"{self.path} bulunamadı (mevcut LED'ler: ls {root})")
            return
        try:
            self._saved_trigger = active_trigger(self._read("trigger"))
            self._saved_brightness = self._read("brightness").strip()
            self._on_value = self._read("max_brightness").strip() or "1"
            self._write("trigger", "none")
            self._changed = True
            self._write("brightness", "0")
        except OSError as error:
            self._warn(f"LED hazırlanamadı ({error}); root olarak çalıştırın")
            self._restore()
            return
        self.enabled = True

    def _warn(self, message: str) -> None:
        print(
            f"UYARI: LED '{self.name}': {message}; LED kullanılmadan devam ediliyor.",
            file=sys.stderr,
        )

    def _read(self, attribute: str) -> str:
        return (self.path / attribute).read_text(encoding="ascii")

    def _write(self, attribute: str, value: str) -> None:
        (self.path / attribute).write_text(value, encoding="ascii")

    def _set_brightness(self, value: str) -> None:
        try:
            self._write("brightness", value)
        except OSError as error:
            self.enabled = False
            self._warn(f"yazılamadı ({error})")

    def flash(self) -> None:
        """Turn the LED on and switch it off after ``on_seconds`` (a new alarm restarts it)."""
        with self._lock:
            if not self.enabled:
                return
            if self._timer is not None:
                self._timer.cancel()
            self._set_brightness(self._on_value)
            if not self.enabled:
                return
            self._timer = threading.Timer(self.on_seconds, self._switch_off)
            self._timer.daemon = True
            self._timer.start()

    def _switch_off(self) -> None:
        with self._lock:
            self._timer = None
            if self.enabled:
                self._set_brightness("0")

    def _restore(self) -> None:
        if not self._changed:
            return
        self._changed = False
        try:
            self._write("trigger", self._saved_trigger)
            if self._saved_trigger == "none":
                self._write("brightness", self._saved_brightness)
        except OSError as error:
            print(f"UYARI: LED '{self.name}' eski hâline döndürülemedi: {error}", file=sys.stderr)

    def close(self) -> None:
        """Cancel a pending switch-off and restore the original trigger and brightness."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self.enabled = False
            self._restore()

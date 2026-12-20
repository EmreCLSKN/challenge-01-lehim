"""ANSI terminal view for the live demo, standard library only."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime

ALARM_BANNER_S = 2.0
REDRAW_INTERVAL_S = 0.1


def format_elapsed(seconds: float) -> str:
    """Format the time since the start of the input, e.g. ``+5.00 s``."""
    return f"+{seconds:.2f} s"


def bar(value: float, width: int = 6) -> str:
    """Draw ``value`` in [0, 1] as a block bar of ``width`` characters."""
    n = round(max(0.0, min(1.0, value)) * width)
    return "█" * n + "░" * (width - n)


class LiveDisplay:
    """Full-screen view: input level, keyword scores, alarm banner and the last 5 alarms."""

    def __init__(self, keywords: Sequence[str], threshold: float, title: str) -> None:
        self.keywords, self.threshold, self.title = list(keywords), threshold, title
        self.scores: list[float] | None = None
        self.recent_alarms: deque[str] = deque(maxlen=5)
        self.banner = ""
        self.banner_until = 0.0
        self.last_draw = -1.0
        print("\033[2J\033[H\033[?25l", end="", flush=True)

    def alarm(
        self, keyword: str, score: float, elapsed_s: float, confidence: float | None = None
    ) -> None:
        """Show an alarm banner for ``keyword`` and add it to the recent alarms.

        ``elapsed_s`` is the end of the alarm window, counted from the start of the input
        (the position in the recording when replaying a file); the wall clock is shown next
        to it.
        """
        clock = datetime.now().strftime("%H:%M:%S.%f")[:-5]
        upper = keyword.translate(str.maketrans("iı", "İI")).upper()
        detail = f"skor {score:.3f}" + (
            f"  kelime güveni {confidence:.2f}" if confidence is not None else ""
        )
        stamp = f"{format_elapsed(elapsed_s)}  ({clock})"
        self.banner = f"⚠ ACİL: {upper}  {stamp}  {detail}"
        self.recent_alarms.appendleft(f"{stamp}  {upper}  {detail}")
        self.banner_until = time.monotonic() + ALARM_BANNER_S

    def draw(
        self,
        dbfs: float,
        gate_open: bool,
        scores: Sequence[float] | None = None,
        force: bool = False,
    ) -> None:
        """Redraw the screen (at most every 0.1 s unless ``force``)."""
        if scores is not None:
            self.scores = list(scores)
        now = time.monotonic()
        if not force and now - self.last_draw < REDRAW_INTERVAL_S:
            return
        self.last_draw = now
        shown = self.scores if gate_open else None
        score_text = "  ".join(
            f"{k} [{bar(shown[i] if shown is not None else 0)}] "
            + (f"{shown[i]:.2f}" if shown is not None else "--")
            for i, k in enumerate(self.keywords)
        )
        lines = [
            self.title,
            f"Giriş [{bar((dbfs + 60) / 60, 10)}] {dbfs:6.1f} dBFS  "
            f"{score_text}  eşik {self.threshold:.2f}" + ("  KAPI KAPALI" if not gate_open else ""),
        ]
        if self.banner and now < self.banner_until:
            lines += [
                "\033[1;37;41m" + "═" * 64 + "\033[0m",
                "\033[1;37;41m  " + self.banner + "  \033[0m",
                "\033[1;37;41m" + "═" * 64 + "\033[0m",
            ]
        else:
            lines += ["", "Alarm bekleniyor…", ""]
        lines += ["Son 5 alarm:"] + list(self.recent_alarms)
        lines += ["—"] * (5 - len(self.recent_alarms))
        print("\033[H" + "\n".join("\033[2K" + s for s in lines) + "\033[J", end="", flush=True)

    def close(self) -> None:
        """Reset terminal attributes and show the cursor again."""
        print("\033[0m\033[?25h", flush=True)

"""Board temperature and fan readings (Linux sysfs). Returns empty data when there are no sensors (e.g. on a PC)."""
from __future__ import annotations

import glob
import os


def _read_int(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


class Thermal:
    def __init__(self):
        self.zones = []   # (name, temp_path, critical_C)
        for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            name = _read_str(os.path.join(z, "type")) or os.path.basename(z)
            crit = None
            for tp in glob.glob(os.path.join(z, "trip_point_*_type")):
                if _read_str(tp) == "critical":
                    v = _read_int(tp[: -len("_type")] + "_temp")
                    crit = v / 1000 if v is not None else None
            self.zones.append((name.replace("-thermal", ""), os.path.join(z, "temp"), crit))
        self.fan = None   # pwm path
        for h in glob.glob("/sys/class/hwmon/hwmon*"):
            pwm = os.path.join(h, "pwm1")
            if "fan" in _read_str(os.path.join(h, "name")) and os.path.exists(pwm):
                self.fan = pwm
                break

    @property
    def available(self) -> bool:
        return bool(self.zones)

    def read(self) -> dict:
        zones = []
        for name, path, crit in self.zones:
            v = _read_int(path)
            if v is not None:
                zones.append({"name": name, "c": round(v / 1000, 1), "crit": crit})
        fan = None
        if self.fan:
            v = _read_int(self.fan)
            fan = round(100 * v / 255) if v is not None else None
        return {"zones": zones, "fan": fan}

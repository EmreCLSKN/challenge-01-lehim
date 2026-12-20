"""Simple per-stage wall-clock timing. Measured on host; not a TIDL hardware counter."""
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter
import math
import statistics
from threading import Lock

class Profiler:
    def __init__(self):
        self.samples = defaultdict(list)
        self.start = perf_counter()
        self.lock = Lock()
    @contextmanager
    def stage(self, name):
        t = perf_counter()
        try:
            yield
        finally:
            self.add(name, perf_counter() - t)
    def add(self, name, seconds):
        with self.lock:
            self.samples[name].append(seconds * 1000)
    def report(self, frames, loop_seconds):
        out = {}
        for k, values in self.samples.items():
            ordered = sorted(values)
            out[k] = dict(calls=len(values), total_ms=round(sum(values),3),
                          mean_ms=round(statistics.mean(values),3),
                          p50_ms=round(statistics.median(values),3),
                          p95_ms=round(ordered[max(0,math.ceil(len(values)*.95)-1)],3))
        elapsed = perf_counter() - self.start
        return dict(frames=frames, loop_seconds=round(loop_seconds,6),
                    loop_fps=round(frames/max(loop_seconds,1e-9),3),
                    python_seconds_before_report=round(elapsed,6),
                    stages=out)

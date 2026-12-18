"""Measure time, CPU and memory while a block of code runs.

These numbers are the groundwork for the distributed-training phase: they show
how cost grows with rows, predictors, operators and iterations, which decides
when a run is worth spreading across machines.
"""

from __future__ import annotations

import os
import platform
import threading
import time

import psutil


class ResourceMonitor:
    """Context manager that samples this process (and its children) in a thread.

    Sampling misses peaks shorter than the interval, so treat peaks as lower bounds.
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.peak_rss = 0
        self.min_available = None
        self.result: dict[str, float | int | str] = {}

    def _rss(self) -> int:
        total = 0
        procs = [self.process]
        try:
            procs += self.process.children(recursive=True)
        except psutil.Error:
            pass
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                continue
        return total

    def _sample(self) -> None:
        self.peak_rss = max(self.peak_rss, self._rss())
        available = psutil.virtual_memory().available
        self.min_available = available if self.min_available is None else min(self.min_available, available)
        self.samples += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "ResourceMonitor":
        self._rss_before = self._rss()
        cpu = self.process.cpu_times()
        self._cpu_before = cpu.user + cpu.system
        self._wall_before = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()
        wall = time.perf_counter() - self._wall_before
        cpu = self.process.cpu_times()
        cpu_seconds = (cpu.user + cpu.system) - self._cpu_before
        logical = psutil.cpu_count() or 1
        mib = 1024 * 1024
        self.result = {
            "wall_seconds": round(wall, 3),
            "cpu_seconds": round(cpu_seconds, 3),
            # 100% means every logical core was busy for the whole run.
            "cpu_utilization_percent": round(100 * cpu_seconds / (wall * logical), 1) if wall > 0 else 0.0,
            "ram_before_mib": round(self._rss_before / mib, 1),
            "ram_peak_mib": round(self.peak_rss / mib, 1),
            "ram_added_mib": round((self.peak_rss - self._rss_before) / mib, 1),
            "system_ram_total_mib": round(psutil.virtual_memory().total / mib, 1),
            "system_ram_min_available_mib": round((self.min_available or 0) / mib, 1),
            "cpu_logical_cores": logical,
            "cpu_physical_cores": psutil.cpu_count(logical=False) or logical,
            "samples": self.samples,
            "os": platform.system(),
            "python": platform.python_version(),
        }

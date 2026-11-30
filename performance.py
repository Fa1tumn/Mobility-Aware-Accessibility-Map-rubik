"""Process and system resource sampling for live collection and replay."""
import csv
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _system_cpu_times():
    line = _read("/proc/stat")
    if not line:
        return None
    fields = [int(x) for x in line.splitlines()[0].split()[1:]]
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields[:8]), idle


def _rss_mb():
    status = _read("/proc/self/status")
    if status:
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        pass
    try:   # macOS 등 /proc가 없는 곳(개발 확인용)
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _max_temp_c():
    temps = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        value = _read(zone)
        if value and value.lstrip("-").isdigit():
            temps.append(int(value) / 1000)
    return max(temps) if temps else None


def _min_freq_mhz():
    freqs = []
    for f in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        value = _read(f)
        if value and value.isdigit():
            freqs.append(int(value) / 1000)
    return min(freqs) if freqs else None


class SystemSampler:
    """period_s마다 CPU·메모리·온도를 기록하는 스레드. Linux가 아니면 없는 값은 비운다."""

    def __init__(self, period_s=1.0, *, on_sample=None):
        self.period_s = period_s
        self.rows = []
        self._on_sample = self.rows.append if on_sample is None else on_sample
        self.tag = {}
        self._stop = threading.Event()
        self._thread = None
        self.cpu_count = os.cpu_count() or 1

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last_wall, last_proc, last_sys = time.monotonic(), sum(os.times()[:2]), _system_cpu_times()
        while not self._stop.wait(self.period_s):
            wall, proc, sys_times = time.monotonic(), sum(os.times()[:2]), _system_cpu_times()
            dt = wall - last_wall
            system_pct = None
            if sys_times and last_sys and sys_times[0] > last_sys[0]:
                busy = (sys_times[0] - last_sys[0]) - (sys_times[1] - last_sys[1])
                system_pct = 100 * busy / (sys_times[0] - last_sys[0])
            self._on_sample({**self.tag, "monotonic": round(wall, 3),
                              "process_cpu_pct": round(100 * (proc - last_proc) / dt, 1),   # 코어 하나 = 100
                              "system_cpu_pct": None if system_pct is None else round(system_pct, 1),  # 전체 코어 = 100
                              "rss_mb": None if (r := _rss_mb()) is None else round(r, 1),
                              "temp_c": _max_temp_c(), "min_cpu_freq_mhz": _min_freq_mhz()})
            last_wall, last_proc, last_sys = wall, proc, sys_times

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


@contextmanager
def performance_log():
    directory = Path("recordings")
    directory.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = directory / f"performance_{stamp}.csv"
    fields = ("utc_time", "monotonic", "process_cpu_pct", "system_cpu_pct",
              "rss_mb", "temp_c", "min_cpu_freq_mhz")
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        output.flush()

        def write_sample(row):
            writer.writerow({"utc_time": datetime.now(timezone.utc).isoformat(), **row})
            output.flush()

        sampler = SystemSampler(on_sample=write_sample)
        print(f"Recording performance every second to {path.resolve()}", flush=True)
        try:
            sampler.start()
            yield
        finally:
            sampler.stop()

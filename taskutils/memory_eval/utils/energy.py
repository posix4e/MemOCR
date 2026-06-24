# Lightweight energy meter for MemOCR evaluation.
#
# Goal: turn the existing memory-budget sweep (MAX_PIXELS_28_28 in eval.sh) into an
# accuracy-vs-energy curve, i.e. a real "intelligence per watt / per joule" number
# (cf. HazyResearch/intelligence-per-watt, arXiv 2511.07885).
#
# It samples the same signals IPW uses, but in-process so it can bracket a single
# eval run without extra services:
#   - GPU power  via NVML  (nvmlDeviceGetPowerUsage, mW)  -> integrated to joules
#   - CPU energy via Linux RAPL (/sys/class/powercap/intel-rapl:*/energy_uj counter)
#
# Because the vLLM server and the markdown render server both run on the eval host,
# a single in-process meter captures the full pipeline: text drafting (GPU),
# visual-memory read (GPU), and markdown->image rendering (CPU/Chromium).
#
# Everything degrades gracefully: if NVML or RAPL is unavailable (or unreadable),
# the corresponding fields are None and `measured` reflects what was actually
# captured. The meter never raises into the eval loop.
#
# Attribution note: eval runs many queries concurrently against a batched server,
# so per-query instantaneous power cannot be cleanly separated. The meaningful unit
# is therefore *amortized* energy = (integral of power over the run) / (answers).

import glob
import os
import threading
import time

_RAPL_GLOB = "/sys/class/powercap/intel-rapl:*"


def _discover_rapl_packages():
    """Return a list of (energy_uj_path, max_range_uj) for top-level RAPL packages.

    We use only top-level package domains (intel-rapl:N), not subdomains
    (intel-rapl:N:M) to avoid double counting cores/uncore inside the package.
    """
    packages = []
    for dom in sorted(glob.glob(_RAPL_GLOB)):
        name = os.path.basename(dom)
        # top-level package domains look like "intel-rapl:0", subdomains "intel-rapl:0:0"
        if name.count(":") != 1:
            continue
        energy_path = os.path.join(dom, "energy_uj")
        max_path = os.path.join(dom, "max_energy_range_uj")
        try:
            with open(energy_path) as f:
                f.read()  # probe readability (often root-only)
            max_range = None
            if os.path.exists(max_path):
                with open(max_path) as f:
                    max_range = int(f.read().strip())
            packages.append((energy_path, max_range))
        except (OSError, ValueError):
            # not readable (permissions) or malformed -> skip this domain
            continue
    return packages


def _read_uj(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


class EnergyMeter:
    """Context manager that integrates GPU + CPU energy over its lifetime.

    Usage:
        with EnergyMeter() as meter:
            ...run the workload...
        stats = meter.result()   # dict of joules / watts / metadata

    `sample_interval` is the polling period in seconds (IPW uses 0.05).
    """

    def __init__(self, sample_interval: float = 0.1, gpu_indices=None):
        self.sample_interval = sample_interval
        self._gpu_indices = gpu_indices
        self._thread = None
        self._stop = threading.Event()

        # NVML state
        self._nvml = None
        self._gpu_handles = []
        self._gpu_energy_j = 0.0
        self._gpu_power_samples = []  # instantaneous total watts, for mean/peak

        # RAPL state
        self._rapl_packages = _discover_rapl_packages()
        self._rapl_last = {}      # path -> last counter reading (uj)
        self._cpu_energy_j = 0.0

        self._t0 = None
        self._t1 = None
        self._n_samples = 0

        self._init_nvml()

    # ------------------------------------------------------------------ NVML
    def _init_nvml(self):
        try:
            import pynvml  # provided by nvidia-ml-py
        except Exception:
            return
        try:
            pynvml.nvmlInit()
        except Exception:
            return
        self._nvml = pynvml
        try:
            count = pynvml.nvmlDeviceGetCount()
            indices = self._gpu_indices if self._gpu_indices is not None else range(count)
            for i in indices:
                try:
                    self._gpu_handles.append(pynvml.nvmlDeviceGetHandleByIndex(i))
                except Exception:
                    continue
        except Exception:
            self._gpu_handles = []

    def _sample_gpu_watts(self):
        if not self._nvml or not self._gpu_handles:
            return None
        total_mw = 0
        ok = False
        for h in self._gpu_handles:
            try:
                total_mw += self._nvml.nvmlDeviceGetPowerUsage(h)  # milliwatts
                ok = True
            except Exception:
                continue
        return (total_mw / 1000.0) if ok else None

    # ------------------------------------------------------------------ RAPL
    def _accumulate_rapl(self):
        """Add the energy delta since the previous reading (handles counter wrap)."""
        for path, max_range in self._rapl_packages:
            cur = _read_uj(path)
            if cur is None:
                continue
            prev = self._rapl_last.get(path)
            if prev is not None:
                delta = cur - prev
                if delta < 0:  # counter wrapped
                    delta += max_range if max_range else 0
                if delta >= 0:
                    self._cpu_energy_j += delta / 1e6  # uj -> j
            self._rapl_last[path] = cur

    # --------------------------------------------------------------- sampler
    def _run(self):
        last = time.time()
        # prime RAPL counters
        for path, _ in self._rapl_packages:
            self._rapl_last[path] = _read_uj(path)
        while not self._stop.is_set():
            now = time.time()
            dt = now - last
            last = now

            watts = self._sample_gpu_watts()
            if watts is not None:
                self._gpu_energy_j += watts * dt   # trapezoidal-ish (rectangular) integration
                self._gpu_power_samples.append(watts)

            self._accumulate_rapl()
            self._n_samples += 1
            self._stop.wait(self.sample_interval)
        # final RAPL read to capture the tail
        self._accumulate_rapl()

    # --------------------------------------------------------------- control
    def __enter__(self):
        self._t0 = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="energy-meter", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._t1 = time.time()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        return False  # never suppress exceptions

    # ---------------------------------------------------------------- result
    def result(self) -> dict:
        duration = (self._t1 or time.time()) - (self._t0 or time.time())
        have_gpu = bool(self._gpu_handles)
        have_cpu = bool(self._rapl_packages)

        gpu_j = self._gpu_energy_j if have_gpu else None
        cpu_j = self._cpu_energy_j if have_cpu else None
        total_j = None
        if gpu_j is not None or cpu_j is not None:
            total_j = (gpu_j or 0.0) + (cpu_j or 0.0)

        mean_gpu_w = (
            sum(self._gpu_power_samples) / len(self._gpu_power_samples)
            if self._gpu_power_samples else None
        )
        peak_gpu_w = max(self._gpu_power_samples) if self._gpu_power_samples else None
        mean_cpu_w = (cpu_j / duration) if (cpu_j is not None and duration > 0) else None
        mean_total_w = (total_j / duration) if (total_j is not None and duration > 0) else None

        return {
            "measured": have_gpu or have_cpu,
            "measured_gpu": have_gpu,
            "measured_cpu": have_cpu,
            "duration_s": duration,
            "n_samples": self._n_samples,
            "n_gpus": len(self._gpu_handles),
            "n_rapl_packages": len(self._rapl_packages),
            "gpu_joules": gpu_j,
            "cpu_joules": cpu_j,
            "total_joules": total_j,
            "mean_gpu_watts": mean_gpu_w,
            "peak_gpu_watts": peak_gpu_w,
            "mean_cpu_watts": mean_cpu_w,
            "mean_total_watts": mean_total_w,
        }


def summarize(stats: dict) -> str:
    if not stats.get("measured"):
        return ("[energy] no GPU(NVML)/CPU(RAPL) telemetry available "
                "-> energy metrics skipped")
    parts = [f"{stats['duration_s']:.1f}s", f"{stats['n_samples']} samples"]
    if stats.get("gpu_joules") is not None:
        parts.append(f"GPU {stats['gpu_joules']/1000:.2f}kJ "
                     f"(mean {stats.get('mean_gpu_watts') or 0:.0f}W, {stats['n_gpus']} gpus)")
    if stats.get("cpu_joules") is not None:
        parts.append(f"CPU {stats['cpu_joules']/1000:.2f}kJ "
                     f"(mean {stats.get('mean_cpu_watts') or 0:.0f}W, {stats['n_rapl_packages']} pkgs)")
    if stats.get("total_joules") is not None:
        parts.append(f"total {stats['total_joules']/1000:.2f}kJ")
    return "[energy] " + " | ".join(parts)


if __name__ == "__main__":
    # Ad-hoc sampler: `python -m utils.energy [seconds]`.
    # Useful for measuring an idle baseline to subtract from a run.
    import sys

    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    with EnergyMeter() as m:
        time.sleep(secs)
    print(summarize(m.result()))
    import json
    print(json.dumps(m.result(), indent=2))

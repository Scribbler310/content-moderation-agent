"""Cost per 1,000 posts, two ways.

1. Local energy (an ESTIMATE, see docs/DECISIONS.md D2.3). This Windows machine has no GPU power
   counter (amd-smi / rocm-smi are not installed on native Windows), so GPU power is modelled from
   the "GPU Engine" compute utilization counter:
       gpu_w = GPU_IDLE_W + (GPU_TBP_W - GPU_IDLE_W) * utilization
   CPU package power is measured from the RAPL "Energy Meter" counter (reported in mW).
   A fixed PLATFORM_W covers board, RAM, SSD and fans. Wall power = DC power / PSU_EFFICIENCY.
       cost = wall_kwh * rate, scaled to 1,000 posts.
2. Hosted: prompt and completion tokens at a small hosted model's dated public price. Token counts
   come from the local model's tokenizer, so this is an approximation of a hosted bill.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass, field

# --- dated constants (sources in docs/GUIDE.md step 2.3) ---
ELECTRICITY_USD_PER_KWH = 0.1591   # Texas residential average, Aug 2026 (EIA Electric Power Monthly 5.6.B), checked 2026-12-19
GPU_TBP_W = 304.0                  # RX 9070 XT reference total board power (AMD), checked 2026-12-19
GPU_IDLE_W = 15.0                  # assumption: typical reviewed idle draw for this card class
PLATFORM_W = 30.0                  # assumption: board + RAM + SSD + fans
PSU_EFFICIENCY = 0.90              # 80 Plus Gold at 20-50% load (ASRock SL-850G)
HOSTED = {"name": "claude-haiku-5-5", "input_per_mtok": 0.10, "output_per_mtok": 0.50,
          "source": "Anthropic model pricing table (cached 2026-11-03), checked 2026-12-19"}

_PS_SAMPLER = r"""
$c = '\GPU Engine(*engtype_compute*)\Utilization Percentage','\GPU Engine(*engtype_3D*)\Utilization Percentage','\Energy Meter(rapl_package0_pkg)\Power'
while ($true) {
  try {
    $s = (Get-Counter -Counter $c -SampleInterval 1 -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples
    $u = ($s | Where-Object { $_.Path -like '*gpu engine*' } | Measure-Object CookedValue -Sum).Sum
    $p = ($s | Where-Object { $_.Path -like '*energy meter*' } | Select-Object -First 1).CookedValue
    [Console]::Out.WriteLine(('{{"t":{0},"gpu_util":{1},"cpu_pkg_mw":{2}}}' -f [DateTimeOffset]::Now.ToUnixTimeMilliseconds(), [double]$u, [double]$p))
    [Console]::Out.Flush()
  } catch {}
}
"""


@dataclass
class PowerSampler:
    """Samples GPU utilization and CPU package power about once a second in a child PowerShell."""
    samples: list[dict] = field(default_factory=list)
    _proc: subprocess.Popen | None = None
    _thread: threading.Thread | None = None
    t0: float = 0.0
    t1: float = 0.0
    error: str = ""

    def __enter__(self):
        self.t0 = time.time()
        try:
            self._proc = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SAMPLER],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self._thread = threading.Thread(target=self._read, daemon=True)
            self._thread.start()
            deadline = time.time() + 8
            while not self.samples and time.time() < deadline:   # PowerShell needs ~1-2 s to start
                time.sleep(0.1)
            self.samples.clear()
            self.t0 = time.time()
        except OSError as e:
            self.error = f"sampler unavailable: {e}"
        return self

    def _read(self):
        for line in self._proc.stdout:
            try:
                self.samples.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    def __exit__(self, *exc):
        self.t1 = time.time()
        if self._proc:
            self._proc.kill()
            self._proc.wait(timeout=5)
        return False

    def summary(self) -> dict:
        secs = self.t1 - self.t0
        if not self.samples:
            return {"seconds": round(secs, 2), "samples": 0, "error": self.error or "no samples"}
        util = sum(min(100.0, s["gpu_util"]) for s in self.samples) / len(self.samples) / 100
        cpu_w = sum(s["cpu_pkg_mw"] for s in self.samples) / len(self.samples) / 1000
        gpu_w = GPU_IDLE_W + (GPU_TBP_W - GPU_IDLE_W) * util
        wall_w = (gpu_w + cpu_w + PLATFORM_W) / PSU_EFFICIENCY
        return {"seconds": round(secs, 2), "samples": len(self.samples), "gpu_util_mean": round(util, 4),
                "gpu_w_est": round(gpu_w, 1), "cpu_pkg_w": round(cpu_w, 1), "wall_w_est": round(wall_w, 1),
                "wall_kwh_est": wall_w * secs / 3.6e6}


def local_cost_per_1k(power: dict, n_posts: int, rate: float = ELECTRICITY_USD_PER_KWH) -> float | None:
    if not n_posts or "wall_kwh_est" not in power:
        return None
    return power["wall_kwh_est"] * rate / n_posts * 1000


def hosted_cost_per_1k(prompt_tokens: int, completion_tokens: int, n_posts: int, price: dict = HOSTED) -> float | None:
    if not n_posts:
        return None
    usd = prompt_tokens / 1e6 * price["input_per_mtok"] + completion_tokens / 1e6 * price["output_per_mtok"]
    return usd / n_posts * 1000


def constants() -> dict:
    return {"electricity_usd_per_kwh": ELECTRICITY_USD_PER_KWH, "gpu_tbp_w": GPU_TBP_W, "gpu_idle_w": GPU_IDLE_W,
            "platform_w": PLATFORM_W, "psu_efficiency": PSU_EFFICIENCY, "hosted": HOSTED}

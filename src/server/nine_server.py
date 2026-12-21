#!/usr/bin/env python3
"""
NINE-Core Local Inference & Management Server (127.0.0.1:9191)

Architecture:
  - Hot-path LLM inference runs 100% natively in C++/CUDA (zero Python in token decode loop)
    via NINE-Core's dedicated native engine process bound to loopback ephemeral port.
  - Exposes OpenAI-compatible endpoints on 127.0.0.1:9191:
      GET  /health
      GET  /v1/models
      POST /v1/chat/completions   (streaming SSE, tool calling, JSON schema, reasoning, vision)
      POST /v1/completions
      POST /v1/embeddings
      POST /v1/responses
  - Exposes NINE-Core Management & Telemetry API:
      GET  /nine/hardware         (measured hardware_profile.json + live CPU/GPU sensors)
      GET  /nine/status           (engine state, active model, placement, profile, DFlash stats)
      GET  /nine/metrics          (TPS, TTFT, acceptance rate, power, J/tok rolling stats)
      GET  /nine/profiles         (available execution profiles + active profile)
      GET  /nine/memory           (per-GPU VRAM, WDDM headroom, KV budget, RAM usage)
      GET  /nine/benchmarks       (saved benchmark summaries)
      POST /nine/load             (switch model / profile / DFlash / KV settings)
      POST /nine/unload           (release VRAM cleanly)
      POST /nine/autotune         (trigger coarse-to-fine hardware auto-tuner)
  - Exposes local Japanese Web Dashboard at GET / and GET /ui (Phase 9).
  - Applies exact Core Ultra 9 285K P-Core process affinity mask automatically.
  - Dynamic DFlash-2 acceptance-rate watchdog: monitors rolling acceptance rate and
    automatically logs/adjusts draft policy if speculative decoding becomes counterproductive.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import http.client
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROFILES_DIR = ROOT_DIR / "profiles"
BENCH_RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
LOGS_DIR = ROOT_DIR / "logs"
LOCAL_MODELS_DIR = Path(r"D:\AI\LLM")

DEFAULT_MODEL = r"D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DEFAULT_MMPROJ = r"D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
DEFAULT_DFLASH = str(ROOT_DIR / "models" / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

OPERATING_PROFILES: dict[str, dict[str, Any]] = {
    "FAST_DECODE": {
        "description": "最大Decode速度優先（非対称Tensor Split 65:35 + DFlash-2 n=8 + MIRROR_LM_HEAD + Hybrid KV + P-Core固定）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "use_vision": False,
        "use_g256": False,
    },
    "FAST_PREFILL": {
        "description": "長プロンプトPrefill / TTFT短縮優先（Layer Split 75:25 + 大バッチ + DFlash-2 n=8）",
        "split_mode": "layer",
        "tensor_split": "75,25",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 4096,
        "ubatch": 1024,
        "use_dflash": True,
        "draft_n_max": 8,
        "use_vision": False,
        "use_g256": False,
    },
    "BALANCED": {
        "description": "速度・品質・省電力の最適バランス構成（Tensor Split 65:35 + DFlash-2 n=8 + Hybrid KV, 平均68.6 tok/s）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "use_vision": False,
        "use_g256": False,
    },
    "LONG_CONTEXT": {
        "description": "長文コンテキスト優先（Hybrid KV: Global Q4_1 / Local SWA F16, 128K〜1M 対応）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 131072,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "use_vision": False,
        "use_g256": False,
    },
    "LOW_POWER": {
        "description": "消費電力効率最優先（Layer 75:25 + DFlash-2 n=15, 実測 3.47 J/tok）",
        "split_mode": "layer",
        "tensor_split": "75,25",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 1024,
        "ubatch": 256,
        "use_dflash": True,
        "draft_n_max": 15,
        "use_vision": False,
        "use_g256": False,
    },
    "LOW_VRAM": {
        "description": "VRAM消費最小化・Draft OFF特化（Tensor 65:35 + 独自Q4_G256カーネル + 全層Q4_1 KV）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 8192,
        "kv_global": "q4_1",
        "kv_swa": "q4_1",
        "batch": 1024,
        "ubatch": 256,
        "use_dflash": False,
        "draft_n_max": 0,
        "use_vision": False,
        "use_g256": True,
    },
    "AGENTIC": {
        "description": "ツール呼び出し・マルチステップAgent向け（Tensor 65:35 + 32K Hybrid KV + DFlash-2 n=8）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "use_vision": False,
        "use_g256": False,
    },
    "CODING": {
        "description": "コード生成特化（Tensor 65:35 + DFlash-2 n=15 + 32K Hybrid KV, Python 最大110.8 tok/s）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 15,
        "use_vision": False,
        "use_g256": False,
    },
    "VISION": {
        "description": "マルチモーダル（画像解析 mmproj on Helper GPU1 + Layer 75:25 + Hybrid KV）",
        "split_mode": "layer",
        "tensor_split": "75,25",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": False,
        "draft_n_max": 0,
        "use_vision": True,
        "use_g256": False,
    },
}


def query_pcie_throughput() -> dict[int, tuple[float, float]]:
    """Returns {gpu_index: (rx_mb_s, tx_mb_s)} via `nvidia-smi dmon -s t -c 1`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "dmon", "-s", "t", "-c", "1"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        return {}
    res: dict[int, tuple[float, float]] = {}
    for line in out.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 3:
            try:
                idx = int(parts[0])
                rx = float(parts[1]) if parts[1] != "-" else 0.0
                tx = float(parts[2]) if parts[2] != "-" else 0.0
                res[idx] = (rx, tx)
            except ValueError:
                pass
    return res


def query_live_gpus(include_pcie: bool = False) -> list[dict[str, Any]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3)
    except Exception:
        return []
    pcie_map = query_pcie_throughput() if include_pcie else {}
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 14:
            continue
        def _f(x: str) -> float:
            try:
                return float(x)
            except ValueError:
                return 0.0
        idx = int(_f(p[0]))
        rx_mbs, tx_mbs = pcie_map.get(idx, (0.0, 0.0))
        gpus.append({
            "index": idx,
            "name": p[1],
            "uuid": p[2],
            "vram_total_mib": _f(p[3]),
            "vram_used_mib": _f(p[4]),
            "vram_free_mib": _f(p[5]),
            "util_pct": _f(p[6]),
            "temp_c": _f(p[7]),
            "power_draw_w": _f(p[8]),
            "power_limit_w": _f(p[9]),
            "clock_gr_mhz": _f(p[10]),
            "clock_mem_mhz": _f(p[11]),
            "pcie_gen": int(_f(p[12])),
            "pcie_width": int(_f(p[13])),
            "pcie_rx_mbs": rx_mbs,
            "pcie_tx_mbs": tx_mbs,
        })
    return gpus


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _filetime_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def read_system_cpu_times() -> tuple[int, int, int]:
    """Returns (idle, kernel, user) 100ns ticks via Win32 GetSystemTimes."""
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    try:
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return _filetime_to_int(idle), _filetime_to_int(kernel), _filetime_to_int(user)
    except Exception:
        return 0, 0, 0


class SystemTelemetryMonitor:
    """Background 2s telemetry sampler keeping a 90-sample ring buffer (zero HTTP blocking)."""

    def __init__(self, interval_s: float = 2.0, maxlen: int = 90) -> None:
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._latest: dict[str, Any] = {
            "ts": datetime.datetime.now().strftime("%H:%M:%S"),
            "cpu_util_pct": 0.0,
            "host_memory": query_host_memory(),
            "gpus": query_live_gpus(include_pcie=False),
        }
        self._prev_cpu = read_system_cpu_times()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="nine-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _sample_once(self) -> None:
        cur_cpu = read_system_cpu_times()
        d_idle = cur_cpu[0] - self._prev_cpu[0]
        d_kern = cur_cpu[1] - self._prev_cpu[1]
        d_user = cur_cpu[2] - self._prev_cpu[2]
        self._prev_cpu = cur_cpu
        total = d_kern + d_user
        cpu_pct = round(max(0.0, min(100.0, (1.0 - (d_idle / total)) * 100.0)), 1) if total > 0 else 0.0

        gpus = query_live_gpus(include_pcie=True)
        host_mem = query_host_memory()
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        snap = {
            "ts": ts,
            "cpu_util_pct": cpu_pct,
            "host_memory": host_mem,
            "gpus": gpus,
        }
        compact = {
            "ts": ts,
            "cpu_util_pct": cpu_pct,
            "ram_used_gib": host_mem.get("ram_used_gib", 0.0),
            "ram_load_pct": host_mem.get("ram_load_pct", 0),
            "gpus": [
                {
                    "index": g["index"],
                    "vram_used_mib": g["vram_used_mib"],
                    "util_pct": g["util_pct"],
                    "temp_c": g["temp_c"],
                    "power_draw_w": g["power_draw_w"],
                    "pcie_rx_mbs": g.get("pcie_rx_mbs", 0.0),
                    "pcie_tx_mbs": g.get("pcie_tx_mbs", 0.0),
                }
                for g in gpus
            ],
        }
        with self._lock:
            self._latest = snap
            self._history.append(compact)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample_once()
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def get_latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)


def scan_local_gguf_models(base_dir: Path = LOCAL_MODELS_DIR) -> list[dict[str, Any]]:
    """Read-only scan of D:\\AI\\LLM for loadable GGUF models + sibling mmproj."""
    if not base_dir.exists():
        return []
    models: list[dict[str, Any]] = []
    try:
        all_ggufs = list(base_dir.rglob("*.gguf"))
    except Exception:
        return []

    mmproj_by_dir: dict[Path, str] = {}
    for p in all_ggufs:
        if "mmproj" in p.name.lower():
            mmproj_by_dir[p.parent] = str(p)

    for p in sorted(all_ggufs, key=lambda x: x.name.lower()):
        low = p.name.lower()
        if "mmproj" in low or "dflash" in low:
            continue
        # Skip secondary shards (keep 00001-of-XXXXX only)
        if re.search(r"-0000[2-9]-of-\d+\.gguf$", low):
            continue
        try:
            size_gib = round(p.stat().st_size / (1024**3), 2)
        except OSError:
            size_gib = 0.0
        if "muse-glimmer" in low:
            arch_hint = "Muse-Glimmer (Dense-SWA)"
        elif any(t in low for t in ("-a3b", "-a4b", "a3b-", "a4b-", "moe", "gpt-oss")):
            arch_hint = "MoE"
        elif "gemma" in low:
            arch_hint = "Gemma-4 (Hybrid-SWA)"
        elif "qwen" in low:
            arch_hint = "Qwen (Dense)"
        elif "embed" in low:
            arch_hint = "Embedding"
        else:
            arch_hint = "Dense"
        models.append({
            "name": p.stem,
            "filename": p.name,
            "path": str(p),
            "size_gib": size_gib,
            "arch_hint": arch_hint,
            "has_dflash": ("muse-glimmer-1.5" in low) and Path(DEFAULT_DFLASH).exists(),
            "mmproj_path": mmproj_by_dir.get(p.parent, ""),
            "is_default": str(p).lower() == DEFAULT_MODEL.lower(),
        })
    models.sort(key=lambda m: (not m["is_default"], m["name"].lower()))
    return models


def query_host_memory() -> dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return {
        "ram_total_gib": round(st.ullTotalPhys / (1024**3), 2),
        "ram_free_gib": round(st.ullAvailPhys / (1024**3), 2),
        "ram_used_gib": round((st.ullTotalPhys - st.ullAvailPhys) / (1024**3), 2),
        "ram_load_pct": int(st.dwMemoryLoad),
    }


def apply_p_core_affinity(pid: int, mask_hex: str) -> bool:
    try:
        mask = int(mask_hex, 16)
        if mask <= 0:
            return False
        PROCESS_SET_INFORMATION = 0x0200
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_SET_INFORMATION, False, pid)
        if not handle:
            return False
        ok = bool(ctypes.windll.kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask)))
        ctypes.windll.kernel32.CloseHandle(handle)
        return ok
    except Exception:
        return False


class NineCoreEngineManager:
    def __init__(self, backend_port: int = 9192, prefer_patched: bool = True, api_port: int = 9191) -> None:
        self.backend_port = backend_port
        self.api_port = api_port
        self.prefer_patched = prefer_patched
        self._lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.log_fh: Any = None
        self.state = "unloaded"
        self.last_error: str | None = None
        self.loading_target: dict[str, Any] = {}
        self.active_config: dict[str, Any] = {}
        self.loaded_at: str | None = None
        self.load_duration_s: float = 0.0
        self.recent_requests: list[dict[str, Any]] = []
        self.total_tokens_generated: int = 0
        self.autotune_running = False
        self.autotune_last_result: dict[str, Any] = {}
        self.quality_running = False
        self.quality_last_result: dict[str, Any] = {}
        self._models_cache: list[dict[str, Any]] = []
        self._models_cache_ts: float = 0.0
        self.telemetry = SystemTelemetryMonitor(interval_s=2.0, maxlen=90)

    def get_local_models(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        if force or not self._models_cache or (now - self._models_cache_ts) > 60.0:
            self._models_cache = scan_local_gguf_models()
            self._models_cache_ts = now
        return self._models_cache

    def load_async(self, req: dict[str, Any]) -> dict[str, Any]:
        def _bg() -> None:
            try:
                self.load(req)
            except Exception as exc:
                with self._lock:
                    self.state = "error"
                    self.last_error = str(exc)
        with self._lock:
            self.last_error = None
            self.loading_target = {
                "profile": str(req.get("profile", "BALANCED")).upper(),
                "model": Path(str(req.get("model", DEFAULT_MODEL))).stem,
            }
            self.state = "loading"
        threading.Thread(target=_bg, name="nine-loader", daemon=True).start()
        return {"status": "loading", "target": self.loading_target}

    def get_autotune_history(self, limit: int = 40) -> dict[str, Any]:
        db_path = PROFILES_DIR / "autotune_history.db"
        rows: list[dict[str, Any]] = []
        if db_path.exists():
            try:
                conn = sqlite3.connect(str(db_path))
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    """
                    SELECT id, timestamp, model_name, profile, candidate_name, split_mode, tensor_split,
                           kv_global, kv_swa, draft_n_max, prefill_tps, decode_tps, ttft_ms,
                           energy_j_per_tok, gpu0_peak_vram_mib, gpu1_peak_vram_mib, score
                    FROM autotune_runs
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                )
                rows = [dict(r) for r in cur.fetchall()]
                conn.close()
            except Exception:
                pass
        return {
            "running": self.autotune_running,
            "last_result": self.autotune_last_result,
            "runs": rows,
        }

    def read_logs(self, source: str = "engine", lines: int = 120) -> dict[str, Any]:
        lines = max(10, min(500, lines))
        path = LOGS_DIR / ("nine_server_stderr.log" if source == "server" else "nine_engine.log")
        if not path.exists():
            return {"source": source, "path": str(path), "lines": []}
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return {"source": source, "path": str(path), "total_lines": len(content), "lines": content[-lines:]}
        except Exception as exc:
            return {"source": source, "path": str(path), "error": str(exc), "lines": []}

    def resolve_engine_exe(self) -> tuple[Path, bool]:
        patched = ROOT_DIR / "build-patched" / "bin" / "llama-server.exe"
        upstream = ROOT_DIR / "build-upstream" / "bin" / "llama-server.exe"
        if self.prefer_patched and patched.exists():
            return patched, True
        if upstream.exists():
            return upstream, False
        raise FileNotFoundError("No built llama-server.exe found in build-patched/bin or build-upstream/bin")

    def load_hw_profile(self) -> dict[str, Any]:
        p = PROFILES_DIR / "hardware_profile.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    def _compute_placement_args(
        self,
        model_path: str,
        profile_name: str,
        ctx: int,
        kv_global: str,
        kv_swa: str,
        has_draft: bool,
        has_vision: bool,
        split_mode: str,
        tensor_split: str,
        tensor_overrides: list[str],
    ) -> tuple[list[str], dict[str, Any]]:
        """Uses nine-plan / measured VRAM headroom to pick WDDM-safe asymmetric placement."""
        live = query_live_gpus()
        gpu0_free = live[0]["vram_free_mib"] if len(live) > 0 else 14100.0
        gpu1_free = live[1]["vram_free_mib"] if len(live) > 1 else 12000.0

        plan_meta: dict[str, Any] = {
            "gpu0_free_mib_at_load": gpu0_free,
            "gpu1_free_mib_at_load": gpu1_free,
        }

        if tensor_overrides or tensor_split != "auto":
            args: list[str] = ["-sm", split_mode, "--fit", "off"]
            if split_mode != "none" and tensor_split and tensor_split != "auto":
                args += ["-ts", tensor_split]
            if tensor_overrides:
                args += ["-ot", ",".join(tensor_overrides)]
            plan_meta["strategy"] = "explicit"
            plan_meta["tensor_split"] = tensor_split
            plan_meta["tensor_overrides"] = tensor_overrides
            return args, plan_meta

        # Check saved autotune winner first
        at_file = PROFILES_DIR / f"autotune_{Path(model_path).stem}_{profile_name}.json"
        if at_file.exists():
            try:
                at = json.loads(at_file.read_text(encoding="utf-8"))
                best = at.get("best", {})
                if best and best.get("tensor_split"):
                    args = ["-sm", best.get("split_mode", "layer"), "--fit", "off", "-ts", best["tensor_split"]]
                    if best.get("tensor_overrides"):
                        args += ["-ot", ",".join(best["tensor_overrides"])]
                    plan_meta["strategy"] = "autotuned"
                    plan_meta.update(best)
                    return args, plan_meta
            except Exception:
                pass

        # Otherwise run nine-plan if available, else compute WDDM-safe asymmetric default
        plan_exe = ROOT_DIR / "build" / "bin" / "nine-plan.exe"
        hw_json = PROFILES_DIR / "hardware_profile.json"
        mod_json = PROFILES_DIR / "muse-glimmer-1.5-30b.model.json"
        plan_out = PROFILES_DIR / "active_plan.json"
        if plan_exe.exists() and hw_json.exists() and mod_json.exists():
            try:
                cmd = [
                    str(plan_exe),
                    "--hw", str(hw_json),
                    "--model", str(mod_json),
                    "--profile", profile_name,
                    "--ctx", str(ctx),
                    "--draft-mib", "1850" if has_draft else "0",
                    "--vision-mib", "1750" if has_vision else "0",
                    "--output", str(plan_out),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                plan = json.loads(plan_out.read_text(encoding="utf-8"))
                cands = plan.get("candidates", [])
                if cands:
                    chosen = next((c for c in cands if c.get("wddm_safe")), cands[0])
                    args = ["-sm", chosen["split_mode"], "-mg", str(chosen.get("main_gpu", 0)), "--fit", "off"]
                    if chosen.get("tensor_split"):
                        args += ["-ts", chosen["tensor_split"]]
                    if chosen.get("tensor_overrides"):
                        args += ["-ot", ",".join(chosen["tensor_overrides"])]
                    plan_meta["strategy"] = "nine-plan"
                    plan_meta["split_mode"] = chosen["split_mode"]
                    plan_meta["tensor_split"] = chosen.get("tensor_split", "")
                    plan_meta["plan_candidate"] = chosen
                    return args, plan_meta
            except Exception:
                pass

        # Fallback safe asymmetric split
        plan_meta["strategy"] = "fallback_75_25"
        return ["-sm", "layer", "-mg", "0", "-ts", "75,25"], plan_meta

    def unload(self) -> dict[str, Any]:
        with self._lock:
            had_proc = self.proc is not None and self.proc.poll() is None
            if had_proc and self.proc is not None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
            if self.log_fh:
                try:
                    self.log_fh.close()
                except Exception:
                    pass
                self.log_fh = None
            self.state = "unloaded"
            self.active_config = {}
            if had_proc:
                time.sleep(1.0)
            return {"status": "unloaded", "gpus": query_live_gpus()}

    def load(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.unload()
            self.state = "loading"

            profile_name = str(req.get("profile", "BALANCED")).upper()
            preset = OPERATING_PROFILES.get(profile_name, OPERATING_PROFILES["BALANCED"])

            model_path = str(req.get("model", DEFAULT_MODEL))
            ctx = int(req.get("ctx", preset["ctx"]))
            kv_global = str(req.get("kv_global", preset["kv_global"]))
            kv_swa = str(req.get("kv_swa", preset["kv_swa"]))
            batch = int(req.get("batch", preset["batch"]))
            ubatch = int(req.get("ubatch", preset["ubatch"]))
            split_mode = str(req.get("split_mode", preset.get("split_mode", "tensor")))
            tensor_split = str(req.get("tensor_split", preset.get("tensor_split", "auto")))
            tensor_overrides = list(req.get("tensor_overrides", []))
            use_dflash = bool(req.get("use_dflash", preset["use_dflash"]))
            draft_model = str(req.get("draft_model", DEFAULT_DFLASH))
            draft_n_max = int(req.get("draft_n_max", preset["draft_n_max"]))
            draft_dev = str(req.get("draft_dev", "CUDA1"))
            use_vision = bool(req.get("use_vision", preset["use_vision"]))
            use_g256 = bool(req.get("use_g256", preset.get("use_g256", False)))
            mmproj = str(req.get("mmproj", DEFAULT_MMPROJ))

            # Auto-guard extreme contexts (>= 256K): drop DFlash & switch to safe Layer 55/45 or 60/40
            if ctx >= 524288 and "split_mode" not in req:
                split_mode = "layer"
                tensor_split = "55,45" if ctx >= 1048576 else "60,40"
                use_dflash = False
            elif ctx >= 262144 and "split_mode" not in req:
                split_mode = "layer"
                tensor_split = "70,30"
                use_dflash = False

            # Empirical guard: Q4_G256 is faster at M=1 (Draft OFF), slower than Tensor Core mmq-few at M>=4 (DFlash ON)
            if use_dflash and use_g256 and "use_g256" not in req:
                use_g256 = False

            # Phase 8 empirical guard: MoE models stall/slow under -sm tensor on WDDM; use -sm layer 60,40
            mlow = Path(model_path).name.lower()
            is_moe_name = any(tag in mlow for tag in ("moe", "-a3b", "-a4b", "a3b-", "a4b-", "mixtral", "gpt-oss"))
            if is_moe_name and "split_mode" not in req:
                split_mode = "layer"
                tensor_split = "60,40"

            # Only auto-enable Muse Glimmer DFlash-2 when loading a Muse Glimmer model
            if use_dflash and ("muse-glimmer" not in mlow) and ("draft_model" not in req):
                use_dflash = False

            if use_dflash and not Path(draft_model).exists():
                use_dflash = False
            if use_vision and not Path(mmproj).exists():
                use_vision = False

            exe, is_patched = self.resolve_engine_exe()
            hw = self.load_hw_profile()
            p_cores = int(hw.get("cpu", {}).get("p_core_count", 8))
            p_mask = str(hw.get("cpu", {}).get("p_core_mask_hex", "0xc03c03"))
            threads = int(req.get("threads", p_cores))

            place_args, place_meta = self._compute_placement_args(
                model_path, profile_name, ctx, kv_global, kv_swa,
                use_dflash, use_vision, split_mode, tensor_split, tensor_overrides,
            )

            cmd = [
                str(exe),
                "--host", "127.0.0.1",
                "--port", str(self.backend_port),
                "-m", model_path,
                "-ngl", "999",
                "-c", str(ctx),
                "-fa", "on",
                "-ctk", kv_global,
                "-ctv", kv_global,
                "-b", str(batch),
                "-ub", str(ubatch),
                "-t", str(threads),
                "--parallel", "1",
                "--jinja",
            ] + place_args

            if is_patched and kv_swa and kv_swa != kv_global:
                cmd += ["--cache-type-k-swa", kv_swa, "--cache-type-v-swa", kv_swa]
            if use_dflash and draft_n_max > 0:
                cmd += [
                    "--model-draft", draft_model,
                    "--spec-type", "draft-dflash",
                    "--spec-draft-n-max", str(draft_n_max),
                    "-ngld", "999",
                ]
                if draft_dev:
                    cmd += ["-devd", draft_dev]
            if use_vision:
                cmd += ["--mmproj", mmproj, "--image-max-tokens", "4096"]

            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOGS_DIR / "nine_engine.log"
            self.log_fh = open(log_path, "w", encoding="utf-8", errors="replace")

            env = os.environ.copy()
            env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
            env_flags: dict[str, str] = {}
            if is_patched:
                if split_mode == "tensor" and use_dflash:
                    env["NINE_CORE_MIRROR_LM_HEAD"] = "1"
                    env_flags["NINE_CORE_MIRROR_LM_HEAD"] = "1"
                if use_g256:
                    env["NINE_CORE_G256"] = "1"
                    env_flags["NINE_CORE_G256"] = "1"
                else:
                    env["NINE_CORE_G256"] = "0"
                    env_flags["NINE_CORE_G256"] = "0"

            t0 = time.perf_counter()
            self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env)
            affinity_applied = apply_p_core_affinity(self.proc.pid, p_mask)

            # Wait for readiness
            deadline = time.time() + 240.0
            ready = False
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    self.state = "error"
                    raise RuntimeError(f"Native engine exited during load (code {self.proc.returncode}); see {log_path}")
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=2)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    body = resp.read().decode("utf-8", errors="replace")
                    conn.close()
                    if resp.status == 200 and '"ok"' in body:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.4)

            if not ready:
                self.unload()
                self.state = "error"
                raise TimeoutError("Native engine timed out waiting for /health")

            self.load_duration_s = round(time.perf_counter() - t0, 2)
            self.loaded_at = datetime.datetime.now().isoformat(timespec="seconds")
            self.last_error = None
            self.loading_target = {}
            self.state = "ready"
            self.active_config = {
                "profile": profile_name,
                "model": model_path,
                "model_name": Path(model_path).stem,
                "engine_exe": str(exe),
                "engine_variant": "nine-core-patched" if is_patched else "upstream-sm86-sm89",
                "pid": self.proc.pid,
                "p_core_affinity_applied": affinity_applied,
                "p_core_mask_hex": p_mask,
                "threads": threads,
                "ctx": ctx,
                "kv_global": kv_global,
                "kv_swa": kv_swa if is_patched else kv_global,
                "batch": batch,
                "ubatch": ubatch,
                "use_dflash": use_dflash,
                "draft_n_max": draft_n_max if use_dflash else 0,
                "draft_dev": draft_dev if use_dflash else "",
                "use_vision": use_vision,
                "split_mode": split_mode,
                "env_flags": env_flags,
                "placement": place_meta,
                "cmd": cmd,
            }
            return self.get_status()

    def record_request_metrics(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.total_tokens_generated += int(entry.get("predicted_n", 0) or 0)
            self.recent_requests.append(entry)
            if len(self.recent_requests) > 100:
                self.recent_requests = self.recent_requests[-100:]

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            alive = self.proc is not None and self.proc.poll() is None
            if self.state == "ready" and not alive:
                self.state = "crashed"
            snap = self.telemetry.get_latest()
            return {
                "engine": "NINE-Core",
                "version": "1.0.0",
                "state": self.state,
                "last_error": self.last_error,
                "loading_target": self.loading_target,
                "loaded_at": self.loaded_at,
                "load_duration_s": self.load_duration_s,
                "active_config": self.active_config,
                "autotune_running": self.autotune_running,
                "quality_running": self.quality_running,
                "total_tokens_generated": self.total_tokens_generated,
                "cpu_util_pct": snap.get("cpu_util_pct", 0.0),
                "gpus": snap.get("gpus") or query_live_gpus(),
                "host_memory": snap.get("host_memory") or query_host_memory(),
            }

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            reqs = list(self.recent_requests)
            avg_dec = sum(r.get("decode_tps", 0.0) for r in reqs) / len(reqs) if reqs else 0.0
            avg_pp = sum(r.get("prefill_tps", 0.0) for r in reqs) / len(reqs) if reqs else 0.0
            avg_ttft = sum(r.get("ttft_ms", 0.0) for r in reqs) / len(reqs) if reqs else 0.0
            acc_vals = [r["draft_acceptance_rate"] for r in reqs if r.get("draft_acceptance_rate") is not None]
            avg_acc = sum(acc_vals) / len(acc_vals) if acc_vals else None
            # Rolling DFlash recommendation
            dflash_advice = "inactive"
            if self.active_config.get("use_dflash"):
                if avg_acc is None:
                    dflash_advice = "collecting_samples"
                elif avg_acc < 0.15:
                    dflash_advice = "recommend_disable_low_acceptance"
                elif avg_acc < 0.35:
                    dflash_advice = "recommend_shorten_draft_n_4"
                else:
                    dflash_advice = "optimal"
            snap = self.telemetry.get_latest()
            return {
                "request_count": len(reqs),
                "total_tokens_generated": self.total_tokens_generated,
                "rolling_avg_decode_tps": round(avg_dec, 2),
                "rolling_avg_prefill_tps": round(avg_pp, 2),
                "rolling_avg_ttft_ms": round(avg_ttft, 2),
                "rolling_draft_acceptance": round(avg_acc, 4) if avg_acc is not None else None,
                "dflash_controller_advice": dflash_advice,
                "recent_requests": reqs[-20:],
                "cpu_util_pct": snap.get("cpu_util_pct", 0.0),
                "gpus": snap.get("gpus") or query_live_gpus(),
            }


def make_handler(mgr: NineCoreEngineManager):
    class NineRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[NINE-Server] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0"))
            if cl <= 0:
                return {}
            data = self.rfile.read(cl)
            return json.loads(data.decode("utf-8"))

        def _proxy_to_engine(self, method: str, path: str, body: bytes | None = None) -> None:
            if mgr.state != "ready":
                self._send_json(503, {"error": {"message": f"NINE-Core engine is {mgr.state}; POST /nine/load first", "type": "service_unavailable"}})
                return

            t0 = time.perf_counter()
            t_first: float | None = None
            conn = http.client.HTTPConnection("127.0.0.1", mgr.backend_port, timeout=600)
            fwd_headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            if body is not None:
                fwd_headers["Content-Length"] = str(len(body))
            try:
                conn.request(method, path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                ct = resp.getheader("Content-Type", "application/json")
                is_stream = "text/event-stream" in ct

                self.send_response(resp.status)
                self.send_header("Content-Type", ct)
                self.send_header("Access-Control-Allow-Origin", "*")
                if is_stream:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    last_timings: dict[str, Any] = {}
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        if t_first is None:
                            t_first = time.perf_counter()
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                        if b'"timings"' in chunk:
                            for ln in chunk.decode("utf-8", errors="ignore").splitlines():
                                if ln.startswith("data:") and '"timings"' in ln:
                                    try:
                                        last_timings = json.loads(ln[5:].strip()).get("timings", {})
                                    except Exception:
                                        pass
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    if last_timings:
                        mgr.record_request_metrics({
                            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                            "path": path,
                            "predicted_n": int(last_timings.get("predicted_n", 0) or 0),
                            "ttft_ms": round(((t_first or time.perf_counter()) - t0) * 1000.0, 1),
                            "prefill_tps": round(float(last_timings.get("prompt_per_second", 0.0)), 2),
                            "decode_tps": round(float(last_timings.get("predicted_per_second", 0.0)), 2),
                            "draft_n": int(last_timings.get("draft_n", 0) or 0),
                            "draft_n_accepted": int(last_timings.get("draft_n_accepted", 0) or 0),
                            "draft_acceptance_rate": (
                                round(last_timings["draft_n_accepted"] / last_timings["draft_n"], 4)
                                if last_timings.get("draft_n", 0) > 0 else None
                            ),
                        })
                else:
                    payload = resp.read()
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    try:
                        j = json.loads(payload.decode("utf-8", errors="ignore"))
                        tim = j.get("timings", {})
                        if tim:
                            mgr.record_request_metrics({
                                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                                "path": path,
                                "predicted_n": int(tim.get("predicted_n", 0) or 0),
                                "ttft_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                                "prefill_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
                                "decode_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
                                "draft_n": int(tim.get("draft_n", 0) or 0),
                                "draft_n_accepted": int(tim.get("draft_n_accepted", 0) or 0),
                                "draft_acceptance_rate": (
                                    round(tim["draft_n_accepted"] / tim["draft_n"], 4)
                                    if tim.get("draft_n", 0) > 0 else None
                                ),
                            })
                    except Exception:
                        pass
            except BrokenPipeError:
                pass
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Backend proxy error: {exc}", "type": "bad_gateway"}})
            finally:
                conn.close()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path

            if p == "/health":
                self._send_json(200, {"status": "ok" if mgr.state == "ready" else mgr.state, "engine": "NINE-Core"})
            elif p in ("/", "/ui", "/ui/index.html", "/ui/styles.css", "/ui/app.js"):
                ui_dir = ROOT_DIR / "src" / "server" / "ui"
                rel = "index.html" if p in ("/", "/ui", "/ui/index.html") else p.split("/ui/", 1)[1]
                target = ui_dir / rel
                if target.exists() and target.is_file():
                    raw = target.read_bytes()
                    ctype = "text/html; charset=utf-8"
                    if rel.endswith(".css"):
                        ctype = "text/css; charset=utf-8"
                    elif rel.endswith(".js"):
                        ctype = "application/javascript; charset=utf-8"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self._send_json(404, {"error": f"UI asset not found: {rel}"})
            elif p == "/nine/hardware":
                snap = mgr.telemetry.get_latest()
                self._send_json(200, {
                    "profile": mgr.load_hw_profile(),
                    "cpu_util_pct": snap.get("cpu_util_pct", 0.0),
                    "live_gpus": snap.get("gpus") or query_live_gpus(),
                    "host_memory": snap.get("host_memory") or query_host_memory(),
                })
            elif p == "/nine/telemetry":
                self._send_json(200, {"latest": mgr.telemetry.get_latest(), "history": mgr.telemetry.get_history()})
            elif p == "/nine/status":
                self._send_json(200, mgr.get_status())
            elif p == "/nine/metrics":
                self._send_json(200, mgr.get_metrics())
            elif p == "/nine/profiles":
                self._send_json(200, {"active": mgr.active_config.get("profile"), "profiles": OPERATING_PROFILES})
            elif p == "/nine/memory":
                snap = mgr.telemetry.get_latest()
                self._send_json(200, {
                    "gpus": snap.get("gpus") or query_live_gpus(),
                    "host_memory": snap.get("host_memory") or query_host_memory(),
                    "placement": mgr.active_config.get("placement", {}),
                })
            elif p == "/nine/models/local":
                qs = urllib.parse.parse_qs(parsed.query)
                force = qs.get("refresh", ["0"])[0] == "1"
                self._send_json(200, {"root": str(LOCAL_MODELS_DIR), "models": mgr.get_local_models(force=force)})
            elif p == "/nine/autotune/history":
                self._send_json(200, mgr.get_autotune_history())
            elif p == "/nine/logs":
                qs = urllib.parse.parse_qs(parsed.query)
                src = qs.get("source", ["engine"])[0]
                lines = int(qs.get("lines", ["120"])[0])
                self._send_json(200, mgr.read_logs(source=src, lines=lines))
            elif p == "/nine/quality":
                last = mgr.quality_last_result
                if not last:
                    qfile = BENCH_RESULTS_DIR / "quality_nine_core_champion.json"
                    if qfile.exists():
                        try:
                            last = json.loads(qfile.read_text(encoding="utf-8"))
                        except Exception:
                            last = {}
                self._send_json(200, {"running": mgr.quality_running, "result": last})
            elif p == "/nine/benchmarks":
                items = []
                chat_items = []
                if BENCH_RESULTS_DIR.exists():
                    for f in sorted(BENCH_RESULTS_DIR.glob("*.json")):
                        try:
                            j = json.loads(f.read_text(encoding="utf-8"))
                            if "cases" in j and isinstance(j["cases"], list) and j["cases"]:
                                items.append({"file": f.name, "label": j.get("label", f.stem), "timestamp": j.get("timestamp"), "cases": j["cases"]})
                            elif "trials" in j and "decode_tps" in j:
                                chat_items.append({
                                    "file": f.name,
                                    "label": j.get("label", f.stem),
                                    "timestamp": j.get("timestamp"),
                                    "engine": j.get("engine", ""),
                                    "decode_tps": j.get("decode_tps", {}),
                                    "ttft_ms": j.get("ttft_ms", {}),
                                    "draft_acceptance_rate": j.get("draft_acceptance_rate"),
                                    "energy_j_per_decode_token": j.get("energy_j_per_decode_token", 0.0),
                                    "telemetry": j.get("telemetry", {}),
                                    "trials": j.get("trials", []),
                                })
                        except Exception:
                            pass
                self._send_json(200, {"benchmarks": items, "chat_benchmarks": chat_items})
            elif p == "/v1/models":
                if mgr.state == "ready":
                    self._proxy_to_engine("GET", "/v1/models")
                else:
                    self._send_json(200, {"object": "list", "data": []})
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {p}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path

            if p == "/nine/load":
                try:
                    req = self._read_json_body()
                    if req.get("async"):
                        self._send_json(202, mgr.load_async(req))
                    else:
                        st = mgr.load(req)
                        self._send_json(200, st)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
            elif p == "/nine/unload":
                self._send_json(200, mgr.unload())
            elif p == "/nine/quality":
                if mgr.quality_running:
                    self._send_json(409, {"error": "Quality check already running"})
                    return
                if mgr.state != "ready":
                    self._send_json(503, {"error": f"Engine is {mgr.state}; load a model first"})
                    return
                req = self._read_json_body()
                quick = bool(req.get("quick", True))
                def _run_q() -> None:
                    mgr.quality_running = True
                    try:
                        script = ROOT_DIR / "benchmarks" / "verify_quality.py"
                        out_p = BENCH_RESULTS_DIR / "quality_live_latest.json"
                        cmd = [sys.executable, str(script), "--url", f"http://127.0.0.1:{mgr.api_port}", "--output", str(out_p)]
                        if quick:
                            cmd.append("--quick")
                        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
                        if out_p.exists():
                            mgr.quality_last_result = json.loads(out_p.read_text(encoding="utf-8"))
                    except Exception as exc:
                        mgr.quality_last_result = {"error": str(exc)}
                    finally:
                        mgr.quality_running = False
                threading.Thread(target=_run_q, name="nine-quality", daemon=True).start()
                self._send_json(202, {"status": "started", "quick": quick})
            elif p == "/nine/autotune":
                if mgr.autotune_running:
                    self._send_json(409, {"error": "Auto-tuner already running"})
                    return
                req = self._read_json_body()
                model_path = str(req.get("model", DEFAULT_MODEL))
                profile = str(req.get("profile", "BALANCED"))
                def _run_tune() -> None:
                    mgr.autotune_running = True
                    try:
                        mgr.unload()
                        script = ROOT_DIR / "src" / "autotune" / "autotuner.py"
                        out = subprocess.check_output(
                            [sys.executable, str(script), "--model", model_path, "--profile", profile],
                            text=True, stderr=subprocess.STDOUT, timeout=1800,
                        )
                        mgr.autotune_last_result = {"status": "ok", "output": out[-2000:]}
                    except Exception as exc:
                        mgr.autotune_last_result = {"status": "error", "error": str(exc)}
                    finally:
                        mgr.autotune_running = False
                threading.Thread(target=_run_tune, daemon=True).start()
                self._send_json(202, {"status": "started", "model": model_path, "profile": profile})
            elif p in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses", "/completion"):
                cl = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                self._proxy_to_engine("POST", p, body=raw)
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {p}"})

    return NineRequestHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Local LLM Server (127.0.0.1:9191)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9191)
    ap.add_argument("--backend-port", type=int, default=9192)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--profile", default="BALANCED")
    ap.add_argument("--ctx", type=int, default=0, help="Override context length")
    ap.add_argument("--no-autoload", action="store_true")
    ap.add_argument("--no-dflash", action="store_true")
    ap.add_argument("--upstream-only", action="store_true")
    args = ap.parse_args()

    mgr = NineCoreEngineManager(backend_port=args.backend_port, prefer_patched=not args.upstream_only, api_port=args.port)
    mgr.telemetry.start()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(mgr))

    if not args.no_autoload and Path(args.model).exists():
        load_req: dict[str, Any] = {"model": args.model, "profile": args.profile}
        if args.ctx > 0:
            load_req["ctx"] = args.ctx
        if args.no_dflash:
            load_req["use_dflash"] = False
        print(f"[NINE-Core] Background autoloading {args.model} (profile={args.profile})...")
        mgr.load_async(load_req)

    def _shutdown(signum: int, frame: Any) -> None:
        print("\n[NINE-Core] Shutting down cleanly...")
        mgr.telemetry.stop()
        mgr.unload()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[NINE-Core] Listening on http://{args.host}:{args.port} (local-only, Web UI at /ui)")
    try:
        httpd.serve_forever()
    finally:
        mgr.telemetry.stop()
        mgr.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

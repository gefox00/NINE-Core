#!/usr/bin/env python3
"""
NINE-Core Local Inference & Management Server (127.0.0.1:9191)

Architecture & Reliability Guarantees:
  - Hot-path LLM inference runs natively in C++/CUDA via llama-server on a loopback port.
  - Shared configuration resolution (`src/core/engine_config.py`):
      * Pure resolution -> strict pre-validation (4xx on unknown profile, invalid types,
        or missing explicit model/draft/mmproj) BEFORE touching any running engine.
      * Profile-only POST `/nine/load` preserves the currently active model; `DEFAULT_MODEL`
        is only used on initial cold start when unloaded.
      * Identical effective config -> no-op (0 unloads, 0 restarts).
  - Unified management job reservation across `load`, `load_async`, `unload`, `autotune`:
      * At most 1 management job runs at a time (concurrent attempts receive HTTP 409).
      * Monotonic job generation counter prevents stale background completions from
        overwriting newer engine state.
      * In-flight inference counter + drain barrier prevents stopping the engine mid-request
        and blocks new inference requests from racing into a transitioning engine.
      * Fast `_state_lock` is never held across long process/network I/O so `/nine/status`,
        `/nine/metrics`, `/health`, and `/nine/telemetry` never stall during 240s loads.
      * Automatic rollback to previous config on load failure (never double-loads VRAM),
        with explicit `rollback` status, `kv_cache_invalidated`, and recovery guidance.
      * `/nine/autotune` restores prior running/unloaded state on completion, error, or
        timeout, terminates child subprocesses cleanly, and keeps `apply_winner=False` default.
  - Unbuffered SSE proxy (`src/server/sse_proxy.py`):
      * Forwards exact raw upstream bytes immediately without 4 KiB read buffering.
      * Separated byte-level incremental SSE parser tracks server-proxy milestones
        (`server_first_byte_ms`, `server_first_sse_event_ms`, `server_first_reasoning_ms`,
        `server_first_content_ms`, `server_first_tool_delta_ms`, `server_first_visible_ms`,
        `server_completed_ms`) and preserves missing `timings` as `None` (never `0`).
"""

from __future__ import annotations

import argparse
import base64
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
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.engine_config import (  # noqa: E402
    DEFAULT_DFLASH,
    DEFAULT_MMPROJ,
    DEFAULT_MODEL,
    MUSE_REASONING_STRENGTH_MAP,
    OPERATING_PROFILES,
    PROFILES_DIR,
    VALID_REASONING_EFFORTS,
    ConfigValidationError,
    build_engine_launch_spec,
    effective_config_fingerprint,
    is_glimmer_model_name,
    normalize_chat_completion_payload,
    resolve_engine_config,
)
from core.file_intel import (  # noqa: E402
    MAX_UPLOAD_BYTES,
    KnowledgeStore,
    analyze_file_bytes,
    estimate_tokens,
    sanitize_filename,
)
from backends.openvino.embed_service import EmbedWorkerClient  # noqa: E402
from sse_proxy import (  # noqa: E402
    IncrementalSSEMetricsParser,
    iter_unbuffered_http_chunks,
)

MAX_JSON_BODY_BYTES = 36 * 1024 * 1024  # 36 MiB (fits 25 MiB base64 payload)

BENCH_RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
LOGS_DIR = ROOT_DIR / "logs"
LOCAL_MODELS_DIR = Path(r"D:\AI\LLM")


class ManagementConflictError(RuntimeError):
    """Raised when a concurrent management operation or busy inference drain conflicts (HTTP 409)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class EngineLoadError(RuntimeError):
    """Raised when engine load fails (includes rollback & recovery metadata)."""

    def __init__(self, message: str, *, rollback: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.rollback = rollback or {}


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
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return {
            "ram_total_gib": round(st.ullTotalPhys / (1024**3), 2),
            "ram_free_gib": round(st.ullAvailPhys / (1024**3), 2),
            "ram_used_gib": round((st.ullTotalPhys - st.ullAvailPhys) / (1024**3), 2),
            "ram_load_pct": int(st.dwMemoryLoad),
        }
    except Exception:
        return {"ram_total_gib": 0.0, "ram_free_gib": 0.0, "ram_used_gib": 0.0, "ram_load_pct": 0}


class SystemTelemetryMonitor:
    """Background 2s telemetry sampler keeping a 90-sample ring buffer (zero HTTP blocking)."""

    def __init__(self, interval_s: float = 2.0, maxlen: int = 90, enable_gpu_poll: bool = True) -> None:
        self.interval_s = interval_s
        self.enable_gpu_poll = enable_gpu_poll
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._latest: dict[str, Any] = {
            "ts": datetime.datetime.now().strftime("%H:%M:%S"),
            "cpu_util_pct": 0.0,
            "host_memory": query_host_memory(),
            "gpus": query_live_gpus(include_pcie=False) if enable_gpu_poll else [],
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

        gpus = query_live_gpus(include_pcie=True) if self.enable_gpu_poll else []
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


def _terminate_proc(proc: subprocess.Popen | None, wait_s: float = 10.0, *, kill_tree: bool = False) -> bool:
    if proc is None:
        return False
    if proc.poll() is not None:
        return False
    if kill_tree and os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(5.0, wait_s),
            )
            proc.wait(timeout=5.0)
            return True
        except Exception:
            pass
    proc.terminate()
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    return True


def _opt_bool_field(req: dict[str, Any], field: str, default: bool) -> bool:
    if field not in req or req[field] is None:
        return default
    v = req[field]
    if not isinstance(v, bool):
        raise ConfigValidationError(f"Field '{field}' must be a boolean, got {type(v).__name__}", field=field)
    return v


def _opt_float_field(req: dict[str, Any], field: str, default: float, *, min_val: float = 0.0) -> float:
    if field not in req or req[field] is None:
        return default
    v = req[field]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigValidationError(f"Field '{field}' must be a number, got {type(v).__name__}", field=field)
    fv = float(v)
    if fv < min_val:
        raise ConfigValidationError(f"Field '{field}' must be >= {min_val}, got {fv}", field=field)
    return fv


def _lexical_features(text: str) -> set[str]:
    low = text.lower()
    feats: set[str] = set(re.findall(r"[a-z0-9_]{2,}", low))
    cjk = "".join(ch for ch in low if "\u3040" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff")
    if len(cjk) == 1:
        feats.add(cjk)
    for n in (2, 3):
        for i in range(max(0, len(cjk) - n + 1)):
            feats.add(cjk[i : i + n])
    return feats


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / ((na * nb) ** 0.5)


class NineCoreEngineManager:
    def __init__(
        self,
        backend_port: int = 9192,
        prefer_patched: bool = True,
        api_port: int = 9191,
        *,
        logs_dir: Path | None = None,
        autotune_db_path: Path | None = None,
        knowledge_db_path: Path | None = None,
        uploads_dir: Path | None = None,
        default_model: str = DEFAULT_MODEL,
        default_dflash: str = DEFAULT_DFLASH,
        default_mmproj: str = DEFAULT_MMPROJ,
        enable_gpu_poll: bool = True,
        unload_settle_s: float = 1.0,
        load_timeout_s: float = 240.0,
        default_drain_timeout_s: float = 15.0,
        engine_exe_override: tuple[Path, bool] | None = None,
        popen_factory: Callable[..., subprocess.Popen] | None = None,
        health_probe: Callable[[int, float], bool] | None = None,
        autotune_cmd_builder: Callable[[dict[str, Any]], list[str]] | None = None,
    ) -> None:
        self.backend_port = backend_port
        self.api_port = api_port
        self.prefer_patched = prefer_patched
        self.logs_dir = logs_dir or LOGS_DIR
        self.autotune_db_path = autotune_db_path or (PROFILES_DIR / "autotune_history.db")
        self.knowledge = KnowledgeStore(
            knowledge_db_path or (PROFILES_DIR / "knowledge.db"),
            uploads_dir or (PROFILES_DIR / "uploads"),
        )
        self.embed_worker = EmbedWorkerClient(preferred_backend="auto")
        self.default_model = default_model
        self.default_dflash = default_dflash
        self.default_mmproj = default_mmproj
        self.enable_gpu_poll = enable_gpu_poll
        self.unload_settle_s = unload_settle_s
        self.load_timeout_s = load_timeout_s
        self.default_drain_timeout_s = default_drain_timeout_s
        self._engine_exe_override = engine_exe_override
        self._popen_factory = popen_factory or subprocess.Popen
        self._health_probe = health_probe
        self._autotune_cmd_builder = autotune_cmd_builder

        # Fast state lock (NEVER held across long process startup, drain waits, or HTTP I/O!)
        self._state_lock = threading.RLock()
        self._inflight_cv = threading.Condition(self._state_lock)

        self.proc: subprocess.Popen | None = None
        self.log_fh: Any = None
        self.state = "unloaded"
        self.last_error: str | None = None
        self.loading_target: dict[str, Any] = {}
        self.active_config: dict[str, Any] = {}
        self._active_resolved: dict[str, Any] = {}
        self._active_fingerprint: str | None = None
        self.loaded_at: str | None = None
        self.load_duration_s: float = 0.0
        self.last_switch_cost_s: float = 0.0
        self.last_adjustments: list[dict[str, Any]] = []
        self.last_rollback: dict[str, Any] = {}
        self.kv_cache_invalidated: bool = False
        self.auto_switch_enabled: bool = False

        # Unified management job coordination (load / load_async / unload / autotune / shutdown)
        self._shutdown_lock = threading.Lock()
        self._shutting_down: bool = False
        self._shutdown_complete: bool = False
        self._spawning_procs: set[subprocess.Popen] = set()
        self._quality_proc: subprocess.Popen | None = None
        self._active_job: dict[str, Any] | None = None
        self._job_gen: int = 0
        self._inflight_requests: int = 0
        self._draining: bool = False
        self._autotune_proc: subprocess.Popen | None = None
        self.stop_count: int = 0
        self.start_count: int = 0

        self.recent_requests: list[dict[str, Any]] = []
        self.total_tokens_generated: int = 0
        self.autotune_running = False
        self.autotune_last_result: dict[str, Any] = {}
        self.quality_running = False
        self.quality_last_result: dict[str, Any] = {}
        self._models_cache: list[dict[str, Any]] = []
        self._models_cache_ts: float = 0.0
        self.telemetry = SystemTelemetryMonitor(interval_s=2.0, maxlen=90, enable_gpu_poll=enable_gpu_poll)

    # ---------- In-Flight Inference & Unified Management Reservation ----------

    @property
    def is_shutting_down(self) -> bool:
        with self._state_lock:
            return self._shutting_down

    def get_active_model_path(self) -> str:
        with self._state_lock:
            return str(self.active_config.get("model") or self.default_model or "")

    def mark_shutting_down(self) -> None:
        """Latches terminal shutdown fence, invalidates in-flight job generations, and wakes drain waiters."""
        with self._inflight_cv:
            self._shutting_down = True
            self._job_gen += 1
            self._draining = True
            if self.state != "unloaded":
                self.state = "shutting_down"
            self._inflight_cv.notify_all()

    def try_begin_inference(self) -> tuple[bool, int, str]:
        """Atomically checks readiness & reserves an in-flight inference slot."""
        with self._state_lock:
            if self._shutting_down:
                return False, 503, "NINE-Core engine is shutting down"
            if self._active_job is not None or self._draining:
                job_kind = self._active_job["kind"] if self._active_job else "draining"
                return False, 503, f"NINE-Core engine is busy with management operation ({job_kind}); retry shortly"
            if self.state != "ready" or self.proc is None or self.proc.poll() is not None:
                if self.state == "ready":
                    self.state = "crashed"
                return False, 503, f"NINE-Core engine is {self.state}; POST /nine/load first"
            self._inflight_requests += 1
            return True, 200, ""

    def end_inference(self) -> None:
        with self._inflight_cv:
            if self._inflight_requests > 0:
                self._inflight_requests -= 1
            if self._inflight_requests == 0:
                self._inflight_cv.notify_all()

    def _reserve_mgmt_job(self, kind: str, target: dict[str, Any] | None = None) -> int:
        with self._state_lock:
            if self._shutting_down:
                raise ManagementConflictError(
                    f"Cannot start management job '{kind}': NINE-Core is shutting down",
                    details={"shutting_down": True, "inflight_requests": self._inflight_requests},
                )
            if self._active_job is not None:
                raise ManagementConflictError(
                    f"Another management job is already running: {self._active_job['kind']} (gen={self._active_job['gen']})",
                    details={"active_job": dict(self._active_job), "inflight_requests": self._inflight_requests},
                )
            self._job_gen += 1
            gen = self._job_gen
            self._active_job = {
                "kind": kind,
                "gen": gen,
                "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "target": dict(target or {}),
            }
            self._draining = True
            if kind == "autotune":
                self.autotune_running = True
            return gen

    def _release_mgmt_job(self, gen: int) -> None:
        with self._inflight_cv:
            if self._active_job is not None and self._active_job["gen"] == gen:
                if self._active_job["kind"] == "autotune":
                    self.autotune_running = False
                self._active_job = None
            if not self._shutting_down:
                self._draining = False
            self._inflight_cv.notify_all()

    def _wait_for_inflight_drain(self, timeout_s: float, *, fail_if_busy: bool = False) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._inflight_cv:
            if self._shutting_down:
                raise ManagementConflictError(
                    "Aborted drain: NINE-Core is shutting down",
                    details={"shutting_down": True, "inflight_requests": self._inflight_requests},
                )
            if fail_if_busy and self._inflight_requests > 0:
                raise ManagementConflictError(
                    f"Engine has {self._inflight_requests} in-flight inference request(s); retry later or allow drain",
                    details={"inflight_requests": self._inflight_requests},
                )
            while self._inflight_requests > 0:
                if self._shutting_down:
                    raise ManagementConflictError(
                        "Aborted drain: NINE-Core is shutting down",
                        details={"shutting_down": True, "inflight_requests": self._inflight_requests},
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise ManagementConflictError(
                        f"Timed out waiting for {self._inflight_requests} in-flight inference request(s) to finish",
                        details={"inflight_requests": self._inflight_requests, "drain_timeout_s": timeout_s},
                    )
                self._inflight_cv.wait(timeout=min(0.1, rem))

    # ---------- Pure Resolution + Pre-Validation ----------

    def resolve_engine_exe(self) -> tuple[Path, bool]:
        if self._engine_exe_override is not None:
            return self._engine_exe_override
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
        resolved: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        """Uses nine-plan / measured VRAM headroom to pick WDDM-safe asymmetric placement."""
        live = self.telemetry.get_latest().get("gpus", []) if self.enable_gpu_poll else []
        gpu0_free = live[0]["vram_free_mib"] if len(live) > 0 else 14100.0
        gpu1_free = live[1]["vram_free_mib"] if len(live) > 1 else 12000.0

        plan_meta: dict[str, Any] = {
            "gpu0_free_mib_at_load": gpu0_free,
            "gpu1_free_mib_at_load": gpu1_free,
        }
        split_mode = resolved["split_mode"]
        tensor_split = resolved["tensor_split"]
        tensor_overrides = resolved["tensor_overrides"]
        main_gpu = int(resolved.get("main_gpu", 0))

        if tensor_overrides or tensor_split != "auto":
            args: list[str] = ["-sm", split_mode, "-mg", str(main_gpu), "--fit", "off"]
            if split_mode != "none" and tensor_split and tensor_split != "auto":
                args += ["-ts", tensor_split]
            if tensor_overrides:
                args += ["-ot", ",".join(tensor_overrides)]
            plan_meta["strategy"] = "explicit"
            plan_meta["split_mode"] = split_mode
            plan_meta["tensor_split"] = tensor_split
            plan_meta["tensor_overrides"] = tensor_overrides
            return args, plan_meta

        # Check saved autotune winner ONLY if explicitly opted into (auto-apply is OFF by default)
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
                    "--profile", resolved["profile"],
                    "--ctx", str(resolved["ctx"]),
                    "--draft-mib", "1850" if resolved["use_dflash"] else "0",
                    "--vision-mib", "1750" if resolved["use_vision"] else "0",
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

        plan_meta["strategy"] = "fallback_75_25"
        plan_meta["split_mode"] = "layer"
        plan_meta["tensor_split"] = "75,25"
        return ["-sm", "layer", "-mg", "0", "--fit", "off", "-ts", "75,25"], plan_meta

    def prepare_load_plan(self, req: dict[str, Any]) -> dict[str, Any]:
        """Pure resolution & validation BEFORE stopping any engine or reserving a job."""
        with self._state_lock:
            current_active = dict(self.active_config) if self.state == "ready" else {}
            current_fp = self._active_fingerprint if (
                self.state == "ready" and self.proc is not None and self.proc.poll() is None
            ) else None

        exe, is_patched = self.resolve_engine_exe()
        hw = self.load_hw_profile()
        p_cores = int(hw.get("cpu", {}).get("p_core_count", 8))
        p_mask = str(hw.get("cpu", {}).get("p_core_mask_hex", "0xc03c03"))

        resolved = resolve_engine_config(
            req,
            current_active_config=current_active,
            is_patched=is_patched,
            default_threads=p_cores,
            p_core_mask_hex=p_mask,
            validate_paths=True,
            default_model=self.default_model,
            default_dflash=self.default_dflash,
            default_mmproj=self.default_mmproj,
        )
        place_args, place_meta = self._compute_placement_args(resolved)
        cmd, env_flags = build_engine_launch_spec(
            resolved,
            engine_exe=exe,
            backend_port=self.backend_port,
            place_args=place_args,
        )
        fp = effective_config_fingerprint(
            resolved,
            engine_exe=exe,
            place_args=place_args,
            env_flags=env_flags,
        )
        return {
            "exe": exe,
            "is_patched": is_patched,
            "resolved": resolved,
            "place_args": place_args,
            "place_meta": place_meta,
            "cmd": cmd,
            "env_flags": env_flags,
            "fingerprint": fp,
            "identical_to_active": (current_fp is not None and current_fp == fp),
        }

    def _probe_backend_health(self, timeout_s: float = 2.0) -> bool:
        if self._health_probe is not None:
            return bool(self._health_probe(self.backend_port, timeout_s))
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=timeout_s)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            return resp.status == 200 and ('"ok"' in body or '"ready"' in body)
        except Exception:
            return False

    def _stop_current_process_unlocked(self) -> bool:
        """Stops currently running engine process without holding `_state_lock` across `wait()`."""
        with self._state_lock:
            proc = self.proc
            log_fh = self.log_fh
            self.proc = None
            self.log_fh = None

        stopped = _terminate_proc(proc, wait_s=10.0)
        if stopped:
            with self._state_lock:
                self.stop_count += 1
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        if stopped and self.unload_settle_s > 0:
            time.sleep(self.unload_settle_s)
        return stopped

    def _spawn_and_wait_ready(
        self,
        plan: dict[str, Any],
        *,
        expected_gen: int | None = None,
    ) -> tuple[subprocess.Popen, Any, bool, float]:
        with self._state_lock:
            if self._shutting_down or (expected_gen is not None and self._job_gen != expected_gen):
                raise ManagementConflictError(
                    "Engine spawn aborted: superseded or shutting down",
                    details={"shutting_down": self._shutting_down},
                )

        exe: Path = plan["exe"]
        resolved: dict[str, Any] = plan["resolved"]
        cmd: list[str] = plan["cmd"]
        env_flags: dict[str, str] = plan["env_flags"]

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / "nine_engine.log"
        log_fh = open(log_path, "w", encoding="utf-8", errors="replace")

        env = os.environ.copy()
        env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
        env.update(env_flags)

        t0 = time.perf_counter()
        try:
            proc = self._popen_factory(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        except BaseException:
            try:
                log_fh.close()
            except Exception:
                pass
            raise

        abort_immediately = False
        with self._state_lock:
            self.start_count += 1
            if self._shutting_down or (expected_gen is not None and self._job_gen != expected_gen):
                abort_immediately = True
            else:
                self._spawning_procs.add(proc)

        if abort_immediately:
            _terminate_proc(proc, wait_s=5.0)
            try:
                log_fh.close()
            except Exception:
                pass
            raise ManagementConflictError(
                "Engine spawn aborted immediately due to shutdown or newer management job",
                details={"shutting_down": self.is_shutting_down},
            )

        affinity_applied = apply_p_core_affinity(proc.pid, resolved["p_core_mask_hex"])

        deadline = time.monotonic() + self.load_timeout_s
        ready = False
        try:
            while time.monotonic() < deadline:
                with self._state_lock:
                    cancelled = self._shutting_down or (expected_gen is not None and self._job_gen != expected_gen)
                if cancelled:
                    raise ManagementConflictError(
                        "Engine load cancelled during health wait due to shutdown or newer management job",
                        details={"shutting_down": self.is_shutting_down},
                    )
                if proc.poll() is not None:
                    raise RuntimeError(f"Native engine exited during load (code {proc.returncode}); see {log_path}")
                if self._probe_backend_health(timeout_s=2.0):
                    ready = True
                    break
                time.sleep(0.08)

            if not ready:
                raise TimeoutError(f"Native engine timed out waiting for /health after {self.load_timeout_s:.0f}s")
        except BaseException:
            with self._state_lock:
                self._spawning_procs.discard(proc)
            _terminate_proc(proc, wait_s=5.0)
            try:
                log_fh.close()
            except Exception:
                pass
            raise

        elapsed_s = round(time.perf_counter() - t0, 3)
        return proc, log_fh, affinity_applied, elapsed_s

    def _build_active_config_dict(
        self,
        plan: dict[str, Any],
        pid: int,
        affinity_applied: bool,
    ) -> dict[str, Any]:
        resolved = plan["resolved"]
        return {
            "profile": resolved["profile"],
            "model": resolved["model"],
            "model_name": resolved["model_name"],
            "model_source": resolved["model_source"],
            "engine_exe": str(plan["exe"]),
            "engine_variant": "nine-core-patched" if plan["is_patched"] else "upstream-sm86-sm89",
            "pid": pid,
            "p_core_affinity_applied": affinity_applied,
            "p_core_mask_hex": resolved["p_core_mask_hex"],
            "threads": resolved["threads"],
            "parallel": resolved.get("parallel", 1),
            "ctx": resolved["ctx"],
            "kv_global": resolved["kv_global"],
            "kv_swa": resolved["kv_swa"],
            "batch": resolved["batch"],
            "ubatch": resolved["ubatch"],
            "use_dflash": resolved["use_dflash"],
            "draft_model": resolved["draft_model"],
            "draft_n_max": resolved["draft_n_max"],
            "draft_dev": resolved["draft_dev"],
            "use_vision": resolved["use_vision"],
            "mmproj": resolved["mmproj"],
            "use_g256": resolved["use_g256"],
            "mirror_lm_head": resolved["mirror_lm_head"],
            "reasoning_effort": resolved.get("reasoning_effort", "default"),
            "template_reasoning_effort": resolved.get("template_reasoning_effort", ""),
            "reasoning_strength": resolved.get("reasoning_strength"),
            "reasoning_budget": resolved.get("reasoning_budget", -1),
            "effective_reasoning_budget": resolved.get("effective_reasoning_budget", -1),
            "split_mode": resolved["split_mode"],
            "tensor_split": resolved["tensor_split"],
            "tensor_overrides": resolved["tensor_overrides"],
            "env_flags": dict(plan["env_flags"]),
            "placement": dict(plan["place_meta"]),
            "adjustments": list(resolved["adjustments"]),
            "effective_fingerprint": plan["fingerprint"],
            "cmd": list(plan["cmd"]),
        }

    def _execute_reserved_load(
        self,
        gen: int,
        plan: dict[str, Any],
        *,
        drain_timeout_s: float,
        fail_if_busy: bool,
    ) -> dict[str, Any]:
        t_switch0 = time.perf_counter()
        try:
            self._wait_for_inflight_drain(drain_timeout_s, fail_if_busy=fail_if_busy)

            with self._state_lock:
                if self._shutting_down or self._active_job is None or self._active_job["gen"] != gen:
                    raise ManagementConflictError(
                        "Stale or shutting-down load job aborted before execution",
                        details={"shutting_down": self._shutting_down},
                    )
                prev_was_ready = (
                    self.state == "ready"
                    and self.proc is not None
                    and self.proc.poll() is None
                    and bool(self._active_resolved)
                )
                prev_plan: dict[str, Any] | None = None
                if prev_was_ready:
                    prev_plan = {
                        "exe": Path(self.active_config["engine_exe"]),
                        "is_patched": self.active_config.get("engine_variant") == "nine-core-patched",
                        "resolved": dict(self._active_resolved),
                        "place_args": list(self.active_config.get("cmd", [])),
                        "place_meta": dict(self.active_config.get("placement", {})),
                        "cmd": list(self.active_config.get("cmd", [])),
                        "env_flags": dict(self.active_config.get("env_flags", {})),
                        "fingerprint": self._active_fingerprint,
                    }
                self.state = "loading"
                self.last_error = None
                self.loading_target = {
                    "profile": plan["resolved"]["profile"],
                    "model": plan["resolved"]["model_name"],
                    "model_source": plan["resolved"]["model_source"],
                }

            # Unload previous engine cleanly (NEVER double-load into VRAM!)
            had_prev_proc = self._stop_current_process_unlocked()
            with self._state_lock:
                self.active_config = {}
                self._active_resolved = {}
                self._active_fingerprint = None

            try:
                proc, log_fh, affinity_applied, load_s = self._spawn_and_wait_ready(plan, expected_gen=gen)
            except Exception as load_exc:
                with self._state_lock:
                    skip_rollback = self._shutting_down or self._job_gen != gen
                if skip_rollback:
                    if isinstance(load_exc, ManagementConflictError):
                        raise
                    raise ManagementConflictError(
                        f"Load aborted due to shutdown or newer management job: {load_exc}",
                        details={"shutting_down": self.is_shutting_down},
                    ) from load_exc

                rollback_info: dict[str, Any] = {
                    "attempted": False,
                    "succeeded": False,
                    "error": None,
                    "recovery_steps": [
                        "Inspect logs/nine_engine.log for CUDA/OOM/CLI errors.",
                        "Verify model path and VRAM headroom via GET /nine/memory.",
                        "Retry POST /nine/load with a lower-VRAM profile such as LOW_VRAM or BALANCED.",
                    ],
                }
                if prev_plan is not None:
                    rollback_info["attempted"] = True
                    rollback_info["target_profile"] = prev_plan["resolved"]["profile"]
                    rollback_info["target_model"] = prev_plan["resolved"]["model_name"]
                    try:
                        rb_proc, rb_log, rb_aff, rb_s = self._spawn_and_wait_ready(prev_plan, expected_gen=gen)
                        stale_rb = False
                        with self._state_lock:
                            self._spawning_procs.discard(rb_proc)
                            if (not self._shutting_down) and self._job_gen == gen:
                                self.proc = rb_proc
                                self.log_fh = rb_log
                                self.state = "ready"
                                self.loaded_at = datetime.datetime.now().isoformat(timespec="seconds")
                                self.load_duration_s = rb_s
                                self.last_switch_cost_s = round(time.perf_counter() - t_switch0, 3)
                                self.loading_target = {}
                                self.kv_cache_invalidated = True
                                self.active_config = self._build_active_config_dict(prev_plan, rb_proc.pid, rb_aff)
                                self._active_resolved = dict(prev_plan["resolved"])
                                self._active_fingerprint = prev_plan["fingerprint"]
                                self.last_error = f"Load failed ({load_exc}); rolled back to previous config"
                                rollback_info["succeeded"] = True
                                self.last_rollback = rollback_info
                            else:
                                stale_rb = True
                        if stale_rb:
                            _terminate_proc(rb_proc, wait_s=5.0)
                            try:
                                rb_log.close()
                            except Exception:
                                pass
                    except Exception as rb_exc:
                        rollback_info["succeeded"] = False
                        rollback_info["error"] = str(rb_exc)
                        with self._state_lock:
                            if (not self._shutting_down) and self._job_gen == gen:
                                self.state = "error"
                                self.loading_target = {}
                                self.last_error = f"Load failed ({load_exc}); rollback also failed ({rb_exc})"
                                self.last_rollback = rollback_info
                else:
                    with self._state_lock:
                        if (not self._shutting_down) and self._job_gen == gen:
                            self.state = "error"
                            self.loading_target = {}
                            self.last_error = str(load_exc)
                            self.last_rollback = rollback_info
                raise EngineLoadError(str(load_exc), rollback=rollback_info) from load_exc

            switch_cost_s = round(time.perf_counter() - t_switch0, 3)
            stale = False
            with self._state_lock:
                self._spawning_procs.discard(proc)
                # Generation + shutdown guard: never let a stale/shutting-down job overwrite state or leak proc
                if self._shutting_down or self._job_gen != gen:
                    stale = True
                else:
                    self.proc = proc
                    self.log_fh = log_fh
                    self.load_duration_s = load_s
                    self.last_switch_cost_s = switch_cost_s
                    self.loaded_at = datetime.datetime.now().isoformat(timespec="seconds")
                    self.last_error = None
                    self.loading_target = {}
                    self.last_adjustments = list(plan["resolved"]["adjustments"])
                    self.last_rollback = {}
                    self.kv_cache_invalidated = bool(had_prev_proc)
                    self.state = "ready"
                    self.active_config = self._build_active_config_dict(plan, proc.pid, affinity_applied)
                    self._active_resolved = dict(plan["resolved"])
                    self._active_fingerprint = plan["fingerprint"]

            if stale:
                _terminate_proc(proc, wait_s=5.0)
                try:
                    log_fh.close()
                except Exception:
                    pass
                raise ManagementConflictError(
                    "Stale load completion discarded due to shutdown or newer management job",
                    details={"shutting_down": self.is_shutting_down},
                )

            st = self.get_status()
            st["restarted"] = True
            st["kv_cache_invalidated"] = bool(had_prev_proc)
            st["switch_cost_s"] = switch_cost_s
            st["adjustments"] = list(plan["resolved"]["adjustments"])
            return st
        finally:
            with self._state_lock:
                if self.state in ("ready", "unloaded"):
                    self.loading_target = {}
            self._release_mgmt_job(gen)

    def load(self, req: dict[str, Any]) -> dict[str, Any]:
        """Synchronously validates, resolves, reserves, drains, and switches the native engine."""
        if not isinstance(req, dict):
            raise ConfigValidationError("Request payload must be a JSON object")
        if self.is_shutting_down:
            raise ManagementConflictError(
                "Cannot load engine: NINE-Core is shutting down",
                details={"shutting_down": True},
            )
        drain_timeout_s = _opt_float_field(req, "drain_timeout_s", self.default_drain_timeout_s, min_val=0.0)
        fail_if_busy = _opt_bool_field(req, "fail_if_busy", False)
        force_restart = _opt_bool_field(req, "force_restart", False)

        # Step 1: Pure config resolution & strict pre-validation (ZERO engine impact on 4xx!)
        plan = self.prepare_load_plan(req)

        # Step 2: Identical effective config -> no-op without stopping engine or losing KV cache!
        if plan["identical_to_active"] and not force_restart:
            with self._state_lock:
                if (
                    (not self._shutting_down)
                    and self._active_job is None
                    and self.state == "ready"
                    and self._active_fingerprint == plan["fingerprint"]
                ):
                    # Update profile label metadata if user requested alias with identical effective args
                    self.active_config["profile"] = plan["resolved"]["profile"]
                    self._active_resolved["profile"] = plan["resolved"]["profile"]
                    self.last_adjustments = list(plan["resolved"]["adjustments"])
                    self.kv_cache_invalidated = False
                    st = self.get_status()
                    st["restarted"] = False
                    st["reason"] = "identical_effective_config"
                    st["kv_cache_invalidated"] = False
                    st["switch_cost_s"] = 0.0
                    st["adjustments"] = list(plan["resolved"]["adjustments"])
                    return st

        # Step 3: Reserve exclusive management slot BEFORE any teardown or I/O
        gen = self._reserve_mgmt_job(
            "load",
            target={
                "profile": plan["resolved"]["profile"],
                "model": plan["resolved"]["model_name"],
            },
        )
        return self._execute_reserved_load(
            gen,
            plan,
            drain_timeout_s=drain_timeout_s,
            fail_if_busy=fail_if_busy,
        )

    def load_async(self, req: dict[str, Any]) -> dict[str, Any]:
        """Validates synchronously (4xx on error) and reserves job BEFORE spawning background thread."""
        if not isinstance(req, dict):
            raise ConfigValidationError("Request payload must be a JSON object")
        if self.is_shutting_down:
            raise ManagementConflictError(
                "Cannot load engine: NINE-Core is shutting down",
                details={"shutting_down": True},
            )
        drain_timeout_s = _opt_float_field(req, "drain_timeout_s", self.default_drain_timeout_s, min_val=0.0)
        fail_if_busy = _opt_bool_field(req, "fail_if_busy", False)
        force_restart = _opt_bool_field(req, "force_restart", False)

        plan = self.prepare_load_plan(req)
        if plan["identical_to_active"] and not force_restart:
            with self._state_lock:
                if (
                    (not self._shutting_down)
                    and self._active_job is None
                    and self.state == "ready"
                    and self._active_fingerprint == plan["fingerprint"]
                ):
                    self.active_config["profile"] = plan["resolved"]["profile"]
                    self._active_resolved["profile"] = plan["resolved"]["profile"]
                    self.kv_cache_invalidated = False
                    return {
                        "status": "ready",
                        "restarted": False,
                        "reason": "identical_effective_config",
                        "kv_cache_invalidated": False,
                        "target": {
                            "profile": plan["resolved"]["profile"],
                            "model": plan["resolved"]["model_name"],
                        },
                        "adjustments": list(plan["resolved"]["adjustments"]),
                    }

        target = {
            "profile": plan["resolved"]["profile"],
            "model": plan["resolved"]["model_name"],
            "model_source": plan["resolved"]["model_source"],
        }
        gen = self._reserve_mgmt_job("load_async", target=target)
        with self._state_lock:
            self.last_error = None
            self.loading_target = dict(target)

        def _bg() -> None:
            try:
                self._execute_reserved_load(
                    gen,
                    plan,
                    drain_timeout_s=drain_timeout_s,
                    fail_if_busy=fail_if_busy,
                )
            except Exception as exc:
                with self._state_lock:
                    if (not self._shutting_down) and self._job_gen == gen and self.state != "ready":
                        self.state = "error"
                        self.last_error = str(exc)
                    elif (not self._shutting_down) and self._job_gen == gen:
                        self.last_error = str(exc)

        threading.Thread(target=_bg, name=f"nine-loader-{gen}", daemon=True).start()
        return {
            "status": "loading",
            "job_gen": gen,
            "target": target,
            "effective_fingerprint": plan["fingerprint"],
            "adjustments": list(plan["resolved"]["adjustments"]),
        }

    def unload(self, *, drain_timeout_s: float | None = None, fail_if_busy: bool = False) -> dict[str, Any]:
        """Safely drains in-flight requests and releases VRAM cleanly."""
        gen = self._reserve_mgmt_job("unload")
        try:
            self._wait_for_inflight_drain(
                self.default_drain_timeout_s if drain_timeout_s is None else drain_timeout_s,
                fail_if_busy=fail_if_busy,
            )
            had_proc = self._stop_current_process_unlocked()
            with self._state_lock:
                self.state = "unloaded"
                self.active_config = {}
                self._active_resolved = {}
                self._active_fingerprint = None
                self.loading_target = {}
                self.kv_cache_invalidated = bool(had_proc)
            return {
                "status": "unloaded",
                "stopped": had_proc,
                "kv_cache_invalidated": bool(had_proc),
                "gpus": self.telemetry.get_latest().get("gpus", []) if self.enable_gpu_poll else [],
            }
        finally:
            self._release_mgmt_job(gen)

    def start_autotune(self, req: dict[str, Any]) -> dict[str, Any]:
        """Reserves unified management lock BEFORE starting autotune, restores prior state on exit."""
        if not isinstance(req, dict):
            raise ConfigValidationError("Autotune payload must be a JSON object")
        if self.is_shutting_down:
            raise ManagementConflictError(
                "Cannot start autotune: NINE-Core is shutting down",
                details={"shutting_down": True},
            )

        if "profile" in req and req["profile"] is not None:
            if not isinstance(req["profile"], str) or not req["profile"].strip():
                raise ConfigValidationError("Field 'profile' must be a non-empty string", field="profile")
            raw_profile = req["profile"].strip().upper()
        else:
            raw_profile = "BALANCED"
        if raw_profile not in OPERATING_PROFILES:
            raise ConfigValidationError(
                f"Unknown profile '{raw_profile}'. Valid profiles: {sorted(OPERATING_PROFILES.keys())}",
                field="profile",
            )

        with self._state_lock:
            current_model = self.active_config.get("model") if self.state == "ready" else None
        if "model" in req and req["model"] is not None:
            if not isinstance(req["model"], str) or not req["model"].strip():
                raise ConfigValidationError("Field 'model' must be a non-empty string", field="model")
            model_path = req["model"].strip()
            if not Path(model_path).exists():
                raise ConfigValidationError(f"Model file not found: {model_path}", field="model")
        elif current_model:
            model_path = str(current_model)
        else:
            model_path = self.default_model
            if not Path(model_path).exists():
                raise ConfigValidationError(f"Default model file not found: {model_path}", field="model", status_code=404)

        timeout_s = _opt_float_field(req, "timeout_s", 1800.0, min_val=0.05)
        # Winner auto-apply is strictly OFF by default!
        apply_winner = _opt_bool_field(req, "apply_winner", False)
        drain_timeout_s = _opt_float_field(req, "drain_timeout_s", self.default_drain_timeout_s, min_val=0.0)
        fail_if_busy = _opt_bool_field(req, "fail_if_busy", False)

        target = {"model": Path(model_path).stem, "profile": raw_profile, "apply_winner": apply_winner}
        gen = self._reserve_mgmt_job("autotune", target=target)

        # Wait for in-flight requests synchronously OR hand off cleanly after validating drain
        try:
            self._wait_for_inflight_drain(drain_timeout_s, fail_if_busy=fail_if_busy)
        except Exception:
            self._release_mgmt_job(gen)
            raise

        with self._state_lock:
            prev_was_ready = (
                self.state == "ready"
                and self.proc is not None
                and self.proc.poll() is None
                and bool(self._active_resolved)
            )
            prev_plan: dict[str, Any] | None = None
            if prev_was_ready:
                prev_plan = {
                    "exe": Path(self.active_config["engine_exe"]),
                    "is_patched": self.active_config.get("engine_variant") == "nine-core-patched",
                    "resolved": dict(self._active_resolved),
                    "place_meta": dict(self.active_config.get("placement", {})),
                    "cmd": list(self.active_config.get("cmd", [])),
                    "env_flags": dict(self.active_config.get("env_flags", {})),
                    "fingerprint": self._active_fingerprint,
                }
            self.autotune_last_result = {"status": "running", "job_gen": gen, "profile": raw_profile, "model": model_path}

        def _run_tune() -> None:
            restore_info: dict[str, Any] = {
                "prior_state": "ready" if prev_plan is not None else "unloaded",
                "restored": False,
                "error": None,
            }
            status_obj: dict[str, Any] = {"status": "cancelled", "error": "shutting_down"}
            try:
                # Release VRAM before running exclusive autotuner
                self._stop_current_process_unlocked()
                with self._state_lock:
                    if self._shutting_down or self._job_gen != gen:
                        return
                    self.state = "autotuning"
                    self.active_config = {}
                    self._active_resolved = {}
                    self._active_fingerprint = None

                if self._autotune_cmd_builder is not None:
                    cmd = self._autotune_cmd_builder({"model": model_path, "profile": raw_profile, "req": req})
                else:
                    script = ROOT_DIR / "src" / "autotune" / "autotuner.py"
                    cmd = [sys.executable, str(script), "--model", model_path, "--profile", raw_profile]
                    if req.get("mode"):
                        cmd += ["--mode", str(req["mode"])]
                    if req.get("max_candidates"):
                        cmd += ["--max-candidates", str(int(req["max_candidates"]))]
                    if req.get("time_budget_s"):
                        cmd += ["--time-budget-s", str(float(req["time_budget_s"]))]

                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                abort_tune = False
                with self._state_lock:
                    if self._shutting_down or self._job_gen != gen:
                        abort_tune = True
                    else:
                        self._autotune_proc = proc
                if abort_tune:
                    _terminate_proc(proc, wait_s=5.0, kill_tree=True)
                    return

                try:
                    out, _ = proc.communicate(timeout=timeout_s)
                    rc = proc.returncode
                    if rc == 0:
                        status_obj = {"status": "ok", "returncode": rc, "output": (out or "")[-2000:], "applied_winner": False}
                    else:
                        status_obj = {"status": "error", "returncode": rc, "error": f"autotuner exited with code {rc}", "output": (out or "")[-2000:]}
                except subprocess.TimeoutExpired:
                    _terminate_proc(proc, wait_s=5.0, kill_tree=True)
                    try:
                        out, _ = proc.communicate(timeout=5.0)
                    except Exception:
                        out = ""
                    status_obj = {"status": "timeout", "error": f"autotuner timed out after {timeout_s}s", "output": (out or "")[-2000:]}
                finally:
                    with self._state_lock:
                        if self._autotune_proc is proc:
                            self._autotune_proc = None
            except Exception as exc:
                status_obj = {"status": "error", "error": str(exc)}
            finally:
                with self._state_lock:
                    skip_restore = self._shutting_down or self._job_gen != gen
                if skip_restore:
                    restore_info["restored"] = False
                    restore_info["skipped_reason"] = "shutting_down_or_superseded"
                else:
                    # Restore prior operational state ONLY when not shutting down / superseded
                    try:
                        if prev_plan is not None:
                            rb_proc, rb_log, rb_aff, rb_s = self._spawn_and_wait_ready(prev_plan, expected_gen=gen)
                            stale_restore = False
                            with self._state_lock:
                                self._spawning_procs.discard(rb_proc)
                                if (not self._shutting_down) and self._job_gen == gen:
                                    self.proc = rb_proc
                                    self.log_fh = rb_log
                                    self.state = "ready"
                                    self.loaded_at = datetime.datetime.now().isoformat(timespec="seconds")
                                    self.load_duration_s = rb_s
                                    self.kv_cache_invalidated = True
                                    self.active_config = self._build_active_config_dict(prev_plan, rb_proc.pid, rb_aff)
                                    self._active_resolved = dict(prev_plan["resolved"])
                                    self._active_fingerprint = prev_plan["fingerprint"]
                                    restore_info["restored"] = True
                                else:
                                    stale_restore = True
                            if stale_restore:
                                _terminate_proc(rb_proc, wait_s=5.0)
                                try:
                                    rb_log.close()
                                except Exception:
                                    pass
                                restore_info["restored"] = False
                                restore_info["skipped_reason"] = "shutting_down_or_superseded"
                        else:
                            with self._state_lock:
                                if not self._shutting_down:
                                    self.state = "unloaded"
                            restore_info["restored"] = True
                    except Exception as rest_exc:
                        restore_info["restored"] = False
                        restore_info["error"] = str(rest_exc)
                        with self._state_lock:
                            if not self._shutting_down and self._job_gen == gen:
                                self.state = "error"
                                self.last_error = f"Autotune completed but failed to restore previous engine: {rest_exc}"

                status_obj["restore"] = restore_info
                with self._state_lock:
                    self.autotune_last_result = status_obj
                self._release_mgmt_job(gen)

        threading.Thread(target=_run_tune, name=f"nine-autotune-{gen}", daemon=True).start()
        return {
            "status": "started",
            "job_gen": gen,
            "model": model_path,
            "profile": raw_profile,
            "apply_winner": apply_winner,
        }

    def shutdown(self) -> None:
        self.mark_shutting_down()
        with self._shutdown_lock:
            self.telemetry.stop()
            try:
                self.embed_worker.shutdown()
            except Exception:
                pass
            # Two-pass reap ensures any subprocess crossing _popen_factory right at shutdown boundary is caught
            for _ in range(2):
                with self._state_lock:
                    at_proc = self._autotune_proc
                    self._autotune_proc = None
                    q_proc = self._quality_proc
                    self._quality_proc = None
                    spawning = list(self._spawning_procs)
                    self._spawning_procs.clear()
                _terminate_proc(at_proc, wait_s=5.0, kill_tree=True)
                _terminate_proc(q_proc, wait_s=3.0, kill_tree=True)
                for sp in spawning:
                    _terminate_proc(sp, wait_s=5.0)
                self._stop_current_process_unlocked()

            with self._inflight_cv:
                self.state = "unloaded"
                self.active_config = {}
                self._active_resolved = {}
                self._active_fingerprint = None
                self.loading_target = {}
                self._active_job = None
                self._draining = False
                self.autotune_running = False
                self.quality_running = False
                self._shutdown_complete = True
                self._inflight_cv.notify_all()

    # ---------- Read-Only Queries & Metrics ----------

    def get_local_models(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        if force or not self._models_cache or (now - self._models_cache_ts) > 60.0:
            self._models_cache = scan_local_gguf_models()
            self._models_cache_ts = now
        return self._models_cache

    def get_autotune_history(self, limit: int = 40) -> dict[str, Any]:
        db_path = self.autotune_db_path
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
        with self._state_lock:
            running = self.autotune_running
            last_res = dict(self.autotune_last_result)
        return {
            "running": running,
            "last_result": last_res,
            "runs": rows,
        }

    def get_capabilities(self) -> dict[str, Any]:
        st = self.get_status()
        active_cfg = st.get("active_config", {})
        active_model_path = str(active_cfg.get("model", "") or "")
        active_mmproj = bool(active_cfg.get("use_vision") and active_cfg.get("mmproj"))
        default_mmproj_ok = Path(self.default_mmproj).exists() if self.default_mmproj else False
        nomic_gguf = LOCAL_MODELS_DIR / "nomic-ai" / "nomic-embed-text-v1.5-GGUF" / "nomic-embed-text-v1.5.f32.gguf"
        emb_status = self.embed_worker.status(probe_start=False)
        engine_ready = st["state"] == "ready"
        return {
            "engine": "NINE-Core",
            "version": "1.1.0",
            "auxiliary_priority_policy": "llm_first",
            "llm": {
                "state": st["state"],
                "ready": engine_ready,
                "active_model": active_model_path or None,
                "active_ctx": active_cfg.get("ctx", 0),
                "active_profile": active_cfg.get("profile"),
                "is_patched": bool(active_cfg.get("is_patched", self.prefer_patched)),
                "is_embedding_model": "embed" in active_model_path.lower(),
            },
            "vision": {
                "supported_active": active_mmproj,
                "mmproj_loaded": active_mmproj,
                "mmproj_available_on_disk": default_mmproj_ok,
                "default_mmproj_path": self.default_mmproj if default_mmproj_ok else None,
            },
            "embeddings": {
                **emb_status,
                "llama_embed_gguf_available": nomic_gguf.exists(),
                "llama_embed_gguf_path": str(nomic_gguf) if nomic_gguf.exists() else None,
                "gpu_vram_used_mib": 0,
                "note": "Auxiliary OpenVINO worker uses NPU/CPU only (zero CUDA VRAM contention with LLM).",
            },
            "rerank": {
                "available": True,
                "mode": "hybrid_dense_lexical" if emb_status.get("available") else "lexical_only",
                "cross_encoder_loaded": False,
            },
            "tokenize": {
                "exact_available": engine_ready,
                "fallback_estimated": True,
            },
            "reasoning_controls": {
                "strength_and_budget_separated": True,
                "supported_reasoning_efforts": sorted(VALID_REASONING_EFFORTS),
                "muse_strength_map": dict(MUSE_REASONING_STRENGTH_MAP),
                "active_reasoning_effort": active_cfg.get("reasoning_effort", "default"),
                "active_effective_reasoning_budget": active_cfg.get("effective_reasoning_budget", -1),
            },
        }

    def compute_embeddings(self, texts: list[str], *, use_cache: bool = True) -> dict[str, Any]:
        if self.is_shutting_down:
            raise RuntimeError("NINE-Core is shutting down")
        if not texts:
            return {
                "object": "list",
                "data": [],
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "dim": 384,
                "backend": "none",
                "device": "none",
                "multilingual": False,
                "latency_ms": 0.0,
                "cached_count": 0,
                "computed_count": 0,
            }
        res = self.embed_worker.embed(texts, use_cache=use_cache)
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": vec}
                for i, vec in enumerate(res["embeddings"])
            ],
            "model": res["model"],
            "dim": res["dim"],
            "backend": res["backend"],
            "device": res["device"],
            "model_file": res.get("model_file"),
            "multilingual": res["multilingual"],
            "latency_ms": res["latency_ms"],
            "cached_count": res["cached_count"],
            "computed_count": res["computed_count"],
        }

    def rerank_documents(
        self,
        query: str,
        docs: list[str],
        *,
        top_n: int | None = None,
        use_dense: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not docs:
            return {
                "results": [],
                "method": "lexical_only",
                "cross_encoder_loaded": False,
                "latency_ms": 0.0,
            }
        q_low = query.lower().strip()
        q_feats = _lexical_features(q_low)
        lex_scores: list[float] = []
        for d in docs:
            d_low = d.lower()
            d_feats = _lexical_features(d_low)
            if not q_feats:
                lex_scores.append(0.0)
                continue
            overlap = len(q_feats & d_feats) / max(1, len(q_feats))
            phrase_bonus = 0.25 if (q_low and q_low in d_low) else 0.0
            lex_scores.append(round(min(1.0, overlap + phrase_bonus), 6))

        dense_scores: list[float | None] = [None] * len(docs)
        used_dense = False
        dense_backend = None
        if use_dense and len(docs) <= 63:
            try:
                emb_res = self.embed_worker.embed([query, *docs], use_cache=True)
                q_vec = emb_res["embeddings"][0]
                for i in range(len(docs)):
                    dense_scores[i] = round(max(0.0, _cosine_sim(q_vec, emb_res["embeddings"][i + 1])), 6)
                used_dense = True
                dense_backend = f"{emb_res['backend']}:{emb_res['device']}"
            except Exception:
                used_dense = False

        # Adaptive fusion: CJK-heavy queries lean more on lexical bigram/trigram overlap
        cjk_ratio = sum(1 for ch in query if "\u3040" <= ch <= "\u9fff") / max(1, len(query))
        lex_w = 0.7 if cjk_ratio > 0.25 else 0.4
        dense_w = 1.0 - lex_w

        scored: list[dict[str, Any]] = []
        for i, lex_s in enumerate(lex_scores):
            d_s = dense_scores[i]
            final_s = (lex_w * lex_s + dense_w * d_s) if (used_dense and d_s is not None) else lex_s
            scored.append({
                "index": i,
                "score": round(final_s, 6),
                "lexical_score": lex_s,
                "dense_score": d_s,
            })
        scored.sort(key=lambda r: r["score"], reverse=True)
        if top_n is not None and top_n > 0:
            scored = scored[:top_n]
        return {
            "results": scored,
            "method": "dense+lexical_hybrid" if used_dense else "lexical_only",
            "dense_backend": dense_backend,
            "lexical_weight": lex_w if used_dense else 1.0,
            "dense_weight": dense_w if used_dense else 0.0,
            "cross_encoder_loaded": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def tokenize_text(self, text: str) -> dict[str, Any]:
        st = self.get_status()
        if st["state"] == "ready":
            try:
                body = json.dumps({"content": text}).encode("utf-8")
                conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=10)
                conn.request("POST", "/tokenize", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
                resp = conn.getresponse()
                raw = resp.read()
                conn.close()
                if resp.status == 200:
                    parsed = json.loads(raw.decode("utf-8", errors="replace"))
                    tokens = parsed.get("tokens", [])
                    if isinstance(tokens, list):
                        return {
                            "count": len(tokens),
                            "is_estimated": False,
                            "source": "llama_server",
                        }
            except Exception:
                pass
        return {
            "count": estimate_tokens(text),
            "is_estimated": True,
            "source": "conservative_cjk_estimate",
        }

    def read_logs(self, source: str = "engine", lines: int = 120) -> dict[str, Any]:
        lines = max(10, min(500, lines))
        path = self.logs_dir / ("nine_server_stderr.log" if source == "server" else "nine_engine.log")
        if not path.exists():
            return {"source": source, "path": str(path), "lines": []}
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return {"source": source, "path": str(path), "total_lines": len(content), "lines": content[-lines:]}
        except Exception as exc:
            return {"source": source, "path": str(path), "error": str(exc), "lines": []}

    def record_request_metrics(self, entry: dict[str, Any]) -> None:
        with self._state_lock:
            pred = entry.get("predicted_n")
            if isinstance(pred, int) and pred > 0:
                self.total_tokens_generated += pred
            self.recent_requests.append(entry)
            if len(self.recent_requests) > 100:
                self.recent_requests = self.recent_requests[-100:]

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            alive = self.proc is not None and self.proc.poll() is None
            if self.state == "ready" and not alive:
                self.state = "crashed"
            state = self.state
            last_error = self.last_error
            loading_target = dict(self.loading_target)
            loaded_at = self.loaded_at
            load_duration_s = self.load_duration_s
            active_config = dict(self.active_config)
            active_job = dict(self._active_job) if self._active_job else None
            inflight = self._inflight_requests
            autotune_running = self.autotune_running
            quality_running = self.quality_running
            total_tok = self.total_tokens_generated
            switch_cost_s = self.last_switch_cost_s
            adjustments = list(self.last_adjustments)
            rollback = dict(self.last_rollback)
            kv_inv = self.kv_cache_invalidated

        snap = self.telemetry.get_latest()
        return {
            "engine": "NINE-Core",
            "version": "1.1.0",
            "state": state,
            "last_error": last_error,
            "loading_target": loading_target,
            "loaded_at": loaded_at,
            "load_duration_s": load_duration_s,
            "last_switch_cost_s": switch_cost_s,
            "kv_cache_invalidated": kv_inv,
            "auto_switch_enabled": self.auto_switch_enabled,
            "active_job": active_job,
            "inflight_requests": inflight,
            "last_adjustments": adjustments,
            "last_rollback": rollback,
            "active_config": active_config,
            "autotune_running": autotune_running,
            "quality_running": quality_running,
            "total_tokens_generated": total_tok,
            "cpu_util_pct": snap.get("cpu_util_pct", 0.0),
            "gpus": snap.get("gpus") if snap.get("gpus") else (query_live_gpus() if self.enable_gpu_poll else []),
            "host_memory": snap.get("host_memory") or query_host_memory(),
        }

    def get_metrics(self) -> dict[str, Any]:
        with self._state_lock:
            reqs = list(self.recent_requests)
            use_dflash = bool(self.active_config.get("use_dflash"))
            total_tok = self.total_tokens_generated

        dec_vals = [float(r["decode_tps"]) for r in reqs if r.get("decode_tps") is not None]
        pp_vals = [float(r["prefill_tps"]) for r in reqs if r.get("prefill_tps") is not None]
        ttft_vals = [float(r["ttft_ms"]) for r in reqs if r.get("ttft_ms") is not None]
        acc_vals = [float(r["draft_acceptance_rate"]) for r in reqs if r.get("draft_acceptance_rate") is not None]
        missing_timings = sum(1 for r in reqs if r.get("timings_present") is False)

        avg_dec = round(sum(dec_vals) / len(dec_vals), 2) if dec_vals else None
        avg_pp = round(sum(pp_vals) / len(pp_vals), 2) if pp_vals else None
        avg_ttft = round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else None
        avg_acc = round(sum(acc_vals) / len(acc_vals), 4) if acc_vals else None

        dflash_advice = "inactive"
        if use_dflash:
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
            "observation_point": "nine_server_proxy",
            "request_count": len(reqs),
            "missing_timings_count": missing_timings,
            "total_tokens_generated": total_tok,
            "rolling_avg_decode_tps": avg_dec if avg_dec is not None else 0.0,
            "rolling_avg_prefill_tps": avg_pp if avg_pp is not None else 0.0,
            "rolling_avg_ttft_ms": avg_ttft if avg_ttft is not None else 0.0,
            "rolling_avg_decode_tps_opt": avg_dec,
            "rolling_avg_prefill_tps_opt": avg_pp,
            "rolling_avg_ttft_ms_opt": avg_ttft,
            "rolling_draft_acceptance": avg_acc,
            "dflash_controller_advice": dflash_advice,
            "recent_requests": reqs[-20:],
            "cpu_util_pct": snap.get("cpu_util_pct", 0.0),
            "gpus": snap.get("gpus") if snap.get("gpus") else (query_live_gpus() if self.enable_gpu_poll else []),
        }


def make_handler(
    mgr: NineCoreEngineManager,
    shutdown_cb: Callable[[], None] | None = None,
):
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

        def _read_json_body(self, max_bytes: int = MAX_JSON_BODY_BYTES) -> dict[str, Any]:
            raw_cl = self.headers.get("Content-Length", "0")
            try:
                cl = int(raw_cl)
            except ValueError as exc:
                raise ConfigValidationError(f"Invalid Content-Length header: {raw_cl}") from exc
            if cl <= 0:
                return {}
            if cl > max_bytes:
                raise ConfigValidationError(
                    f"Request body too large ({cl} bytes > {max_bytes} bytes)",
                    status_code=413,
                )
            data = self.rfile.read(cl)
            try:
                parsed = json.loads(data.decode("utf-8"))
            except Exception as exc:
                raise ConfigValidationError(f"Invalid JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ConfigValidationError("JSON body must be an object")
            return parsed

        def _proxy_to_engine(self, method: str, path: str, body: bytes | None = None) -> None:
            ok, err_code, err_msg = mgr.try_begin_inference()
            if not ok:
                self._send_json(err_code, {"error": {"message": err_msg, "type": "service_unavailable"}})
                return

            t0 = time.perf_counter()
            conn = http.client.HTTPConnection("127.0.0.1", mgr.backend_port, timeout=600)
            fwd_headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            if body is not None:
                fwd_headers["Content-Length"] = str(len(body))

            headers_sent = False
            parser: IncrementalSSEMetricsParser | None = None
            is_stream = False
            try:
                conn.request(method, path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                ct = resp.getheader("Content-Type", "application/json")
                is_stream = "text/event-stream" in ct.lower()

                self.send_response(resp.status)
                self.send_header("Content-Type", ct)
                self.send_header("Access-Control-Allow-Origin", "*")

                if is_stream:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    headers_sent = True

                    parser = IncrementalSSEMetricsParser(t0=t0)
                    client_disconnected = False
                    upstream_err: str | None = None
                    try:
                        for chunk in iter_unbuffered_http_chunks(resp, max_chunk_bytes=4096):
                            # Feed metrics parser separately (NEVER mutates forwarded bytes!)
                            try:
                                parser.feed(chunk)
                            except Exception:
                                parser.parse_errors += 1
                            try:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                client_disconnected = True
                                conn.close()
                                break
                        if not client_disconnected:
                            try:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                client_disconnected = True
                    except Exception as stream_exc:
                        upstream_err = str(stream_exc)
                        self.close_connection = True
                    finally:
                        if client_disconnected:
                            self.close_connection = True
                        parser.finish(client_disconnected=client_disconnected, upstream_error=upstream_err)
                        entry = parser.build_metrics_entry(
                            path=path,
                            timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                        )
                        if entry.get("sse_error") or entry.get("incomplete_stream"):
                            print(
                                f"[NINE-Server] WARN incomplete SSE on {path}: "
                                f"finish_reason={entry.get('finish_reason')} done_seen={entry.get('done_seen')} "
                                f"sse_error={entry.get('sse_error')} upstream_error={entry.get('upstream_error')}",
                                file=sys.stderr,
                                flush=True,
                            )
                        mgr.record_request_metrics(entry)
                else:
                    payload = resp.read()
                    t_done = time.perf_counter()
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    headers_sent = True
                    try:
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass

                    tim: dict[str, Any] | None = None
                    usage: dict[str, Any] | None = None
                    try:
                        j = json.loads(payload.decode("utf-8", errors="replace"))
                        if isinstance(j, dict):
                            if isinstance(j.get("timings"), dict):
                                tim = j["timings"]
                            if isinstance(j.get("usage"), dict):
                                usage = j["usage"]
                    except Exception:
                        pass

                    if method == "POST":
                        tdict = tim or {}
                        udict = usage or {}
                        pred_raw = tdict.get("predicted_n", udict.get("completion_tokens"))
                        prompt_raw = tdict.get("prompt_n", udict.get("prompt_tokens"))
                        draft_n = int(tdict["draft_n"]) if tdict.get("draft_n") is not None else None
                        draft_acc = int(tdict["draft_n_accepted"]) if tdict.get("draft_n_accepted") is not None else None
                        completed_ms = round((t_done - t0) * 1000.0, 2)
                        mgr.record_request_metrics({
                            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                            "path": path,
                            "observation_point": "nine_server_proxy",
                            "stream": False,
                            "timings_present": tim is not None,
                            "server_completed_ms": completed_ms,
                            "ttft_ms": None,  # Non-stream response has no incremental TTFT observation
                            "prompt_n": int(prompt_raw) if prompt_raw is not None else None,
                            "predicted_n": int(pred_raw) if pred_raw is not None else None,
                            "prefill_tps": round(float(tdict["prompt_per_second"]), 2) if tdict.get("prompt_per_second") is not None else None,
                            "decode_tps": round(float(tdict["predicted_per_second"]), 2) if tdict.get("predicted_per_second") is not None else None,
                            "draft_n": draft_n,
                            "draft_n_accepted": draft_acc,
                            "draft_acceptance_rate": (
                                round(draft_acc / draft_n, 4)
                                if (draft_n is not None and draft_acc is not None and draft_n > 0)
                                else None
                            ),
                        })
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                if not headers_sent:
                    self._send_json(502, {"error": {"message": f"Backend proxy error: {exc}", "type": "bad_gateway"}})
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                mgr.end_inference()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            if p.startswith("/nine/files/"):
                try:
                    fid = int(p.split("/nine/files/", 1)[1])
                except ValueError:
                    self._send_json(400, {"error": "Invalid file id"})
                    return
                ok = mgr.knowledge.delete_file(fid)
                self._send_json(200 if ok else 404, {"deleted": ok, "id": fid})
            elif p.startswith("/nine/knowledge/"):
                try:
                    did = int(p.split("/nine/knowledge/", 1)[1])
                except ValueError:
                    self._send_json(400, {"error": "Invalid doc id"})
                    return
                ok = mgr.knowledge.delete_doc(did)
                self._send_json(200 if ok else 404, {"deleted": ok, "id": did})
            else:
                self._send_json(404, {"error": f"Unknown DELETE endpoint: {p}"})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path

            if p == "/health":
                st = mgr.get_status()
                self._send_json(200, {
                    "status": "ok" if st["state"] == "ready" else st["state"],
                    "engine": "NINE-Core",
                    "active_job": st["active_job"],
                    "inflight_requests": st["inflight_requests"],
                })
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
                    "live_gpus": snap.get("gpus") if snap.get("gpus") else (query_live_gpus() if mgr.enable_gpu_poll else []),
                    "host_memory": snap.get("host_memory") or query_host_memory(),
                })
            elif p == "/nine/telemetry":
                self._send_json(200, {"latest": mgr.telemetry.get_latest(), "history": mgr.telemetry.get_history()})
            elif p == "/nine/status":
                self._send_json(200, mgr.get_status())
            elif p == "/nine/capabilities":
                self._send_json(200, mgr.get_capabilities())
            elif p == "/nine/metrics":
                self._send_json(200, mgr.get_metrics())
            elif p == "/nine/profiles":
                st = mgr.get_status()
                self._send_json(200, {"active": st["active_config"].get("profile"), "profiles": OPERATING_PROFILES})
            elif p == "/nine/memory":
                snap = mgr.telemetry.get_latest()
                st = mgr.get_status()
                self._send_json(200, {
                    "gpus": snap.get("gpus") if snap.get("gpus") else (query_live_gpus() if mgr.enable_gpu_poll else []),
                    "host_memory": snap.get("host_memory") or query_host_memory(),
                    "placement": st["active_config"].get("placement", {}),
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
                                    "power_scope": j.get("power_scope", "gpu_only_nvidia_smi"),
                                    "telemetry": j.get("telemetry", {}),
                                    "trials": j.get("trials", []),
                                })
                        except Exception:
                            pass
                self._send_json(200, {"benchmarks": items, "chat_benchmarks": chat_items})
            elif p == "/nine/files":
                self._send_json(200, {"files": mgr.knowledge.list_files()})
            elif p == "/nine/knowledge/export":
                qs = urllib.parse.parse_qs(parsed.query)
                col = qs.get("collection", [None])[0] or None
                payload = mgr.knowledge.export_sft_jsonl(collection=col).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="nine_core_knowledge_sft.jsonl"')
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(payload)
            elif p == "/nine/knowledge":
                qs = urllib.parse.parse_qs(parsed.query)
                q = qs.get("q", [""])[0].strip()
                col = qs.get("collection", [None])[0] or None
                try:
                    top_k = max(1, min(30, int(qs.get("top_k", ["6"])[0])))
                except ValueError:
                    top_k = 6
                hits = mgr.knowledge.search(q, collection=col, top_k=top_k) if q else []
                self._send_json(200, {
                    "stats": mgr.knowledge.stats(),
                    "documents": mgr.knowledge.list_docs(collection=col),
                    "hits": hits,
                })
            elif p == "/v1/models":
                if mgr.get_status()["state"] == "ready":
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
                    is_async = _opt_bool_field(req, "async", False)
                    if is_async:
                        res = mgr.load_async(req)
                        code = 200 if res.get("restarted") is False else 202
                        self._send_json(code, res)
                    else:
                        st = mgr.load(req)
                        self._send_json(200, st)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except ManagementConflictError as exc:
                    self._send_json(409, {"error": str(exc), "type": "conflict", **exc.details})
                except EngineLoadError as exc:
                    self._send_json(500, {"error": str(exc), "type": "load_error", "rollback": exc.rollback})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/unload":
                try:
                    req = self._read_json_body()
                    drain_s = _opt_float_field(req, "drain_timeout_s", mgr.default_drain_timeout_s, min_val=0.0) if "drain_timeout_s" in req else None
                    fail_busy = _opt_bool_field(req, "fail_if_busy", False)
                    res = mgr.unload(
                        drain_timeout_s=drain_s,
                        fail_if_busy=fail_busy,
                    )
                    self._send_json(200, res)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "type": "validation_error"})
                except ManagementConflictError as exc:
                    self._send_json(409, {"error": str(exc), "type": "conflict", **exc.details})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/quality":
                try:
                    req = self._read_json_body()
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "type": "validation_error"})
                    return
                if mgr.is_shutting_down:
                    self._send_json(503, {"error": "NINE-Core is shutting down"})
                    return
                if mgr.quality_running:
                    self._send_json(409, {"error": "Quality check already running"})
                    return
                if mgr.get_status()["state"] != "ready":
                    self._send_json(503, {"error": f"Engine is {mgr.state}; load a model first"})
                    return
                quick = bool(req.get("quick", True))

                def _run_q() -> None:
                    with mgr._state_lock:
                        if mgr._shutting_down or mgr.quality_running:
                            return
                        mgr.quality_running = True
                    q_proc: subprocess.Popen | None = None
                    try:
                        script = ROOT_DIR / "benchmarks" / "verify_quality.py"
                        out_p = BENCH_RESULTS_DIR / "quality_live_latest.json"
                        cmd = [sys.executable, str(script), "--url", f"http://127.0.0.1:{mgr.api_port}", "--output", str(out_p)]
                        if quick:
                            cmd.append("--quick")
                        q_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        abort_q = False
                        with mgr._state_lock:
                            if mgr._shutting_down:
                                abort_q = True
                            else:
                                mgr._quality_proc = q_proc
                        if abort_q:
                            _terminate_proc(q_proc, wait_s=3.0, kill_tree=True)
                            return
                        try:
                            q_proc.wait(timeout=300)
                        except subprocess.TimeoutExpired:
                            _terminate_proc(q_proc, wait_s=3.0, kill_tree=True)
                            raise
                        if (not mgr.is_shutting_down) and out_p.exists():
                            mgr.quality_last_result = json.loads(out_p.read_text(encoding="utf-8"))
                    except Exception as exc:
                        if not mgr.is_shutting_down:
                            mgr.quality_last_result = {"error": str(exc)}
                    finally:
                        with mgr._state_lock:
                            if mgr._quality_proc is q_proc:
                                mgr._quality_proc = None
                            mgr.quality_running = False

                threading.Thread(target=_run_q, name="nine-quality", daemon=True).start()
                self._send_json(202, {"status": "started", "quick": quick})
            elif p == "/nine/autotune":
                try:
                    req = self._read_json_body()
                    res = mgr.start_autotune(req)
                    self._send_json(202, res)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except ManagementConflictError as exc:
                    self._send_json(409, {"error": str(exc), "type": "conflict", **exc.details})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/files/analyze":
                try:
                    req = self._read_json_body()
                    fname = sanitize_filename(str(req.get("filename", "attachment.bin")))
                    b64 = str(req.get("content_base64", "")).strip()
                    if not b64:
                        raise ConfigValidationError("content_base64 is required", field="content_base64")
                    if "," in b64 and b64.startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    try:
                        data = base64.b64decode(b64, validate=True)
                    except Exception as exc:
                        raise ConfigValidationError(f"Invalid base64 payload: {exc}", field="content_base64") from exc
                    if len(data) > MAX_UPLOAD_BYTES:
                        raise ConfigValidationError(
                            f"File exceeds {MAX_UPLOAD_BYTES} bytes limit",
                            field="content_base64",
                            status_code=413,
                        )
                    analysis = analyze_file_bytes(fname, data, req.get("mime_type"))
                    saved = None
                    if bool(req.get("save", False)):
                        saved = mgr.knowledge.save_uploaded_file(fname, data, analysis)
                    self._send_json(200, {"analysis": analysis, "saved": saved})
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/knowledge/learn":
                try:
                    req = self._read_json_body()
                    col = str(req.get("collection", "default") or "default")
                    tags = req.get("tags") if isinstance(req.get("tags"), list) else []
                    title_override = str(req.get("title", "")).strip()
                    saved = None
                    analysis = None
                    if req.get("content_base64"):
                        fname = sanitize_filename(str(req.get("filename", "attachment.txt")))
                        b64 = str(req["content_base64"]).strip()
                        if "," in b64 and b64.startswith("data:"):
                            b64 = b64.split(",", 1)[1]
                        try:
                            data = base64.b64decode(b64, validate=True)
                        except Exception as exc:
                            raise ConfigValidationError(f"Invalid base64 payload: {exc}", field="content_base64") from exc
                        if len(data) > MAX_UPLOAD_BYTES:
                            raise ConfigValidationError(
                                f"File exceeds {MAX_UPLOAD_BYTES} bytes limit",
                                field="content_base64",
                                status_code=413,
                            )
                        analysis = analyze_file_bytes(fname, data, req.get("mime_type"))
                        text_to_learn = str(analysis.get("text_extracted", "")).strip()
                        if not text_to_learn:
                            raise ConfigValidationError(
                                f"No extractable text found in {fname} ({analysis.get('extraction_status')})",
                                field="content_base64",
                                status_code=422,
                            )
                        if bool(req.get("save", True)):
                            saved = mgr.knowledge.save_uploaded_file(fname, data, analysis)
                        outcome = mgr.knowledge.learn_document(
                            collection=col,
                            source_type="file",
                            source_uri=f"file://{fname}",
                            title=title_override or fname,
                            content=text_to_learn,
                            tags=[str(t) for t in tags],
                        )
                    else:
                        text_to_learn = str(req.get("text", "")).strip()
                        if not text_to_learn:
                            raise ConfigValidationError("Either content_base64 or text is required", field="text")
                        note_title = title_override or str(req.get("filename", "学習メモ")).strip() or "学習メモ"
                        outcome = mgr.knowledge.learn_document(
                            collection=col,
                            source_type="note",
                            source_uri=f"note://{sanitize_filename(note_title)}",
                            title=note_title,
                            content=text_to_learn,
                            tags=[str(t) for t in tags],
                        )
                    self._send_json(200, {
                        "learned": outcome,
                        "saved": saved,
                        "analysis_summary": analysis.get("summary") if analysis else None,
                        "stats": mgr.knowledge.stats(),
                    })
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except ValueError as exc:
                    self._send_json(422, {"error": str(exc), "type": "validation_error"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/shutdown":
                try:
                    req = self._read_json_body()
                    kill_engine = _opt_bool_field(req, "kill_engine", True)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "type": "validation_error"})
                    return
                if kill_engine:
                    mgr.mark_shutting_down()
                self._send_json(200, {
                    "status": "shutting_down",
                    "engine_stop_requested": kill_engine,
                })

                def _do_shutdown() -> None:
                    time.sleep(0.18)
                    if kill_engine:
                        try:
                            mgr.shutdown()
                        except Exception:
                            pass
                    if shutdown_cb is not None:
                        shutdown_cb()

                threading.Thread(target=_do_shutdown, name="nine-kill-switch", daemon=True).start()
            elif p == "/nine/embeddings":
                try:
                    req = self._read_json_body()
                    raw_in = req.get("input", [])
                    if isinstance(raw_in, str):
                        texts = [raw_in]
                    elif isinstance(raw_in, list) and all(isinstance(x, str) for x in raw_in):
                        texts = raw_in
                    else:
                        raise ConfigValidationError("'input' must be a string or list of strings", field="input")
                    if len(texts) > 64:
                        raise ConfigValidationError("Maximum batch size is 64 texts", field="input", status_code=413)
                    use_cache = _opt_bool_field(req, "use_cache", True)
                    res = mgr.compute_embeddings(texts, use_cache=use_cache)
                    self._send_json(200, res)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except RuntimeError as exc:
                    self._send_json(503, {"error": str(exc), "type": "auxiliary_unavailable"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/rerank":
                try:
                    req = self._read_json_body()
                    query = str(req.get("query", ""))
                    raw_docs = req.get("documents", [])
                    if not isinstance(raw_docs, list):
                        raise ConfigValidationError("'documents' must be a list", field="documents")
                    docs: list[str] = []
                    for d in raw_docs:
                        if isinstance(d, str):
                            docs.append(d)
                        elif isinstance(d, dict) and isinstance(d.get("text"), str):
                            docs.append(d["text"])
                        else:
                            raise ConfigValidationError("Each document must be a string or {text: str}", field="documents")
                    top_n = int(req["top_n"]) if req.get("top_n") is not None else None
                    use_dense = _opt_bool_field(req, "use_dense", True)
                    res = mgr.rerank_documents(query, docs, top_n=top_n, use_dense=use_dense)
                    self._send_json(200, res)
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/nine/tokenize":
                try:
                    req = self._read_json_body()
                    txt = req.get("content") if req.get("content") is not None else req.get("text", "")
                    if not isinstance(txt, str):
                        raise ConfigValidationError("'content' or 'text' must be a string", field="content")
                    self._send_json(200, mgr.tokenize_text(txt))
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p == "/v1/embeddings":
                try:
                    req = self._read_json_body()
                    req_model = str(req.get("model", "")).lower()
                    st = mgr.get_status()
                    active_is_embed = st["state"] == "ready" and "embed" in str(st.get("active_config", {}).get("model", "")).lower()
                    if active_is_embed and "minilm" not in req_model:
                        raw = json.dumps(req).encode("utf-8")
                        self._proxy_to_engine("POST", p, body=raw)
                    else:
                        raw_in = req.get("input", [])
                        if isinstance(raw_in, str):
                            texts = [raw_in]
                        elif isinstance(raw_in, list) and all(isinstance(x, str) for x in raw_in):
                            texts = raw_in
                        else:
                            raise ConfigValidationError("'input' must be a string or list of strings", field="input")
                        if len(texts) > 64:
                            raise ConfigValidationError("Maximum batch size is 64 texts", field="input", status_code=413)
                        self._send_json(200, mgr.compute_embeddings(texts, use_cache=True))
                except ConfigValidationError as exc:
                    self._send_json(exc.status_code, {"error": str(exc), "field": exc.field, "type": "validation_error"})
                except RuntimeError as exc:
                    self._send_json(503, {"error": str(exc), "type": "auxiliary_unavailable"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc), "type": "internal_error"})
            elif p in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/completion"):
                try:
                    cl = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return
                if cl > MAX_JSON_BODY_BYTES:
                    self._send_json(413, {"error": f"Request body exceeds {MAX_JSON_BODY_BYTES} bytes"})
                    return
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                if p == "/v1/chat/completions" and any(
                    k in raw
                    for k in (
                        b"reasoning_effort",
                        b"reasoning_budget",
                        b"thinking_budget_tokens",
                        b"enable_thinking",
                    )
                ):
                    try:
                        parsed_body = json.loads(raw.decode("utf-8"))
                        if not isinstance(parsed_body, dict):
                            raise ConfigValidationError("Chat completion payload must be a JSON object")
                        norm_body = normalize_chat_completion_payload(
                            parsed_body,
                            is_glimmer=is_glimmer_model_name(mgr.get_active_model_path()),
                        )
                        raw = json.dumps(norm_body, ensure_ascii=False).encode("utf-8")
                    except ConfigValidationError as exc:
                        self._send_json(
                            exc.status_code,
                            {"error": {"message": str(exc), "type": "invalid_request_error", "param": exc.field}},
                        )
                        return
                    except UnicodeDecodeError as exc:
                        self._send_json(400, {"error": {"message": f"Invalid UTF-8 body: {exc}", "type": "invalid_request_error"}})
                        return
                    except json.JSONDecodeError as exc:
                        self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
                        return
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

    httpd_ref: list[ThreadingHTTPServer] = []

    def _trigger_exit() -> None:
        if httpd_ref:
            try:
                httpd_ref[0].shutdown()
            except Exception:
                pass

        def _force_exit() -> None:
            time.sleep(2.0)
            os._exit(0)

        threading.Thread(target=_force_exit, daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(mgr, shutdown_cb=_trigger_exit))
    httpd_ref.append(httpd)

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
        mgr.shutdown()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[NINE-Core] Listening on http://{args.host}:{args.port} (local-only, Web UI at /ui)")
    try:
        httpd.serve_forever()
    finally:
        mgr.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

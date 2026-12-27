#!/usr/bin/env python3
"""
NINE-Core Local Auxiliary Embedding Service (OpenVINO NPU / CPU & ONNX Runtime CPU).

Responsibilities:
  - Discovers locally cached embedding models (read-only; NEVER downloads from the internet).
  - Default target: `all-MiniLM-L6-v2` (384-dim, English/code-strong; NOT natively multilingual
    for Japanese — NINE-Agent / NINE-Core pair it with CJK bigram/trigram + SQLite FTS5 RRF).
  - Runs either:
      1. Directly inside Python 3.11 (where `openvino`, `onnxruntime`, `tokenizers` live), OR
      2. As a lazy persistent JSONL stdio worker (`--worker`) spawned directly via resolved
         Python 3.11 `python.exe` (never `py.exe`, bound to a Windows Kill-On-Job-Close Job Object).
  - Priority policy: LLM-first. Uses Intel NPU or CPU ONLY (never allocates GPU.0 / GPU.1 VRAM).
  - Includes bounded LRU embedding cache, max-batch clamping, backpressure semaphore,
    and a real `--benchmark` mode comparing NPU / OpenVINO-CPU / ONNX-CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

DEFAULT_MAX_SEQ_LEN = 128
DEFAULT_CACHE_CAPACITY = 4096
DEFAULT_MAX_BATCH = 64


def discover_minilm_snapshot(override_dir: str | None = None) -> Path | None:
    """Locate cached `all-MiniLM-L6-v2` snapshot directory without network access."""
    candidates: list[Path] = []
    env_dir = override_dir or os.environ.get("NINE_EMBED_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    hub_snaps = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--sentence-transformers--all-MiniLM-L6-v2"
        / "snapshots"
    )
    if hub_snaps.exists():
        for child in sorted(hub_snaps.iterdir(), reverse=True):
            if child.is_dir():
                candidates.append(child)

    for snap in candidates:
        if (snap / "tokenizer.json").exists() and (
            (snap / "openvino" / "openvino_model_qint8_quantized.xml").exists()
            or (snap / "openvino" / "openvino_model.xml").exists()
            or (snap / "onnx" / "model_qint8_avx512_vnni.onnx").exists()
            or (snap / "onnx" / "model.onnx").exists()
        ):
            return snap
    return None


_ORIG_SUBPROCESS_RUN = subprocess.run
_PY311_RESOLVED_CACHE: dict[str, str] = {}
_PY311_PROBE_CODE = (
    "import json, sys, openvino, tokenizers; "
    "assert sys.version_info[:2] == (3, 11); "
    "print(json.dumps({'executable': sys.executable}))"
)


def _probe_py311_executable(cmd_prefix: list[str]) -> str | None:
    """Runs a one-shot probe and extracts the direct Python 3.11 `sys.executable` path."""
    try:
        rc = subprocess.run(
            [*cmd_prefix, "-c", _PY311_PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if rc.returncode != 0 or not rc.stdout:
            return None
        lines = [ln.strip() for ln in rc.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        data = json.loads(lines[-1])
        exe = data.get("executable") if isinstance(data, dict) else None
        if isinstance(exe, str) and exe:
            p = Path(exe)
            if p.is_file() and p.name.lower() not in ("py.exe", "py"):
                return os.path.abspath(exe)
    except Exception:
        return None
    return None


def resolve_py311_executable() -> str | None:
    """
    Resolve the direct Python 3.11 `python.exe` binary capable of running OpenVINO/ORT worker.
    Never returns `py.exe` (`py -3.11`), avoiding intermediate launcher processes on Windows.
    """
    env_py = (os.environ.get("NINE_AUX_PYTHON") or "").strip()
    use_cache = subprocess.run is _ORIG_SUBPROCESS_RUN
    if use_cache and env_py in _PY311_RESOLVED_CACHE:
        cached = _PY311_RESOLVED_CACHE[env_py]
        if Path(cached).is_file() and Path(cached).name.lower() not in ("py.exe", "py"):
            return cached
        _PY311_RESOLVED_CACHE.pop(env_py, None)

    resolved: str | None = None
    if env_py and Path(env_py).is_file():
        abs_env = os.path.abspath(env_py)
        if Path(abs_env).name.lower() in ("py.exe", "py"):
            resolved = _probe_py311_executable([abs_env, "-3.11"])
        else:
            resolved = abs_env

    if resolved is None and sys.version_info[:2] == (3, 11):
        if Path(sys.executable).is_file() and Path(sys.executable).name.lower() not in ("py.exe", "py"):
            try:
                import openvino  # noqa: F401
                import tokenizers  # noqa: F401

                resolved = os.path.abspath(sys.executable)
            except Exception:
                pass

    if resolved is None and shutil.which("py"):
        resolved = _probe_py311_executable(["py", "-3.11"])

    if resolved is None:
        direct_candidates: list[str] = []
        for env_root in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles")):
            if env_root:
                direct_candidates.append(str(Path(env_root) / "Programs" / "Python" / "Python311" / "python.exe"))
                direct_candidates.append(str(Path(env_root) / "Python311" / "python.exe"))
        which_311 = shutil.which("python3.11")
        if which_311:
            direct_candidates.append(which_311)
        for cand in direct_candidates:
            p = Path(cand)
            if p.is_file() and p.name.lower() not in ("py.exe", "py"):
                resolved = _probe_py311_executable([os.path.abspath(cand)])
                if resolved is not None:
                    break

    if resolved is not None and use_cache:
        _PY311_RESOLVED_CACHE[env_py] = resolved
    return resolved


def discover_py311_command() -> list[str] | None:
    """Find a direct 1-element Python 3.11 interpreter command (`[python.exe]`, never `['py', '-3.11']`)."""
    exe = resolve_py311_executable()
    return [exe] if exe else None


def _l2_normalize(vec: Any) -> Any:
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _mean_pool(last_hidden: Any, attention_mask: Any) -> Any:
    import numpy as np

    mask = np.asarray(attention_mask, dtype=np.float32)[..., None]
    summed = np.sum(last_hidden * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
    return summed / counts


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _rss_mib() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        k32_gpm = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if k32_gpm is None:
            k32_gpm = ctypes.windll.psapi.GetProcessMemoryInfo
        k32_gpm.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32_gpm.restype = wintypes.BOOL
        h = kernel32.GetCurrentProcess()
        if k32_gpm(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


class LocalEmbeddingEngine:
    """In-process embedding engine supporting OpenVINO NPU/CPU and ONNX Runtime CPU."""

    def __init__(
        self,
        snapshot_dir: Path | None = None,
        preferred_backend: str = "auto",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        cache_capacity: int = DEFAULT_CACHE_CAPACITY,
    ) -> None:
        self.snapshot_dir = snapshot_dir or discover_minilm_snapshot()
        if self.snapshot_dir is None:
            raise FileNotFoundError("No cached all-MiniLM-L6-v2 snapshot found locally")
        self.max_seq_len = max(32, min(512, int(max_seq_len)))
        self.cache_capacity = max(0, int(cache_capacity))
        self.model_id = "sentence-transformers/all-MiniLM-L6-v2"
        self.dim = 384
        self.multilingual = False
        self.backend_name = ""
        self.device = ""
        self.model_file = ""
        self.fallback_reason: str | None = None
        self.load_ms: float = 0.0
        self.available_ov_devices: list[str] = []

        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0
        self._requests = 0

        from tokenizers import Tokenizer

        tok_path = self.snapshot_dir / "tokenizer.json"
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        self._tokenizer.enable_truncation(max_length=self.max_seq_len)
        self._tokenizer.enable_padding(length=self.max_seq_len, pad_id=0, pad_token="[PAD]")

        self._ov_compiled = None
        self._ov_input_names: list[str] = []
        self._ort_session = None
        self._ort_input_names: list[str] = []

        self._init_backend(preferred_backend)

    def _init_backend(self, preferred: str) -> None:
        reasons: list[str] = []
        pref = (preferred or "auto").lower().strip()

        if pref == "auto":
            order = ["openvino-npu", "openvino-cpu", "onnx-cpu"]
        else:
            order = [pref]

        for choice in order:
            t0 = time.perf_counter()
            try:
                if choice == "openvino-npu":
                    self._load_openvino("NPU", static_batch=1)
                elif choice == "openvino-npu-fp32":
                    self._load_openvino("NPU", static_batch=1, force_fp32=True)
                elif choice == "openvino-cpu":
                    self._load_openvino("CPU", static_batch=None)
                elif choice == "onnx-cpu":
                    self._load_onnx_cpu()
                else:
                    raise ValueError(f"Unknown embedding backend: {choice}")
                self.load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.backend_name = choice
                if reasons:
                    self.fallback_reason = "; ".join(reasons)
                return
            except Exception as exc:
                reasons.append(f"{choice}: {type(exc).__name__}: {exc}")

        raise RuntimeError("Failed to initialize any local embedding backend: " + "; ".join(reasons))

    def _load_openvino(self, device: str, static_batch: int | None, force_fp32: bool = False) -> None:
        import numpy as np
        import openvino as ov

        core = ov.Core()
        self.available_ov_devices = list(core.available_devices)
        if device not in self.available_ov_devices:
            raise RuntimeError(f"OpenVINO device '{device}' not in {self.available_ov_devices}")

        ov_dir = self.snapshot_dir / "openvino"  # type: ignore[operator]
        q_xml = ov_dir / "openvino_model_qint8_quantized.xml"
        f_xml = ov_dir / "openvino_model.xml"
        # NPU compiler on OpenVINO 2024.0 sometimes rejects quantized graph nodes; try preferred IR then fallback
        candidates = [f_xml] if force_fp32 else ([f_xml, q_xml] if device == "NPU" else [q_xml, f_xml])
        candidates = [p for p in candidates if p.exists()]
        if not candidates:
            raise FileNotFoundError(f"No OpenVINO XML model found in {ov_dir}")

        last_err: Exception | None = None
        for xml_path in candidates:
            try:
                model = core.read_model(str(xml_path))
                if static_batch is not None:
                    shapes = {inp.any_name: [static_batch, self.max_seq_len] for inp in model.inputs}
                    model.reshape(shapes)
                config: dict[str, Any] = {}
                if device == "CPU":
                    config["PERFORMANCE_HINT"] = "LATENCY"
                compiled = core.compile_model(model, device, config)
                # Warmup / numeric sanity check
                dummy = {
                    inp.any_name: np.zeros((static_batch or 1, self.max_seq_len), dtype=np.int64)
                    for inp in model.inputs
                }
                if "attention_mask" in dummy:
                    dummy["attention_mask"][:, :4] = 1
                res = compiled(dummy)
                out = next(iter(res.values()))
                if not np.all(np.isfinite(out)):
                    raise RuntimeError(f"Non-finite output from {xml_path.name} on {device}")
                self._ov_compiled = compiled
                self._ov_input_names = [inp.any_name for inp in model.inputs]
                self.device = device
                self.model_file = xml_path.name
                return
            except Exception as exc:
                last_err = exc
        raise RuntimeError(str(last_err) if last_err else "OpenVINO compile failed")

    def _load_onnx_cpu(self) -> None:
        import onnxruntime as ort

        onnx_dir = self.snapshot_dir / "onnx"  # type: ignore[operator]
        for name in ("model_qint8_avx512_vnni.onnx", "model_quint8_avx2.onnx", "model.onnx"):
            path = onnx_dir / name
            if path.exists():
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 4))
                sess = ort.InferenceSession(
                    str(path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._ort_session = sess
                self._ort_input_names = [i.name for i in sess.get_inputs()]
                self.device = "CPU"
                self.model_file = name
                return
        raise FileNotFoundError(f"No ONNX model found in {onnx_dir}")

    def _encode_uncached(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        if not texts:
            return []
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

        if self._ov_compiled is not None:
            if self.device == "NPU":
                # Static batch=1 execution on NPU
                vecs: list[list[float]] = []
                for idx in range(len(texts)):
                    feed: dict[str, Any] = {}
                    for name in self._ov_input_names:
                        if name == "input_ids":
                            feed[name] = input_ids[idx : idx + 1]
                        elif name == "attention_mask":
                            feed[name] = attention_mask[idx : idx + 1]
                        elif name == "token_type_ids":
                            feed[name] = token_type_ids[idx : idx + 1]
                    raw_out = next(iter(self._ov_compiled(feed).values()))
                    pooled = _mean_pool(raw_out, attention_mask[idx : idx + 1])
                    normed = _l2_normalize(pooled)[0]
                    vecs.append([float(x) for x in normed])
                return vecs

            feed_b: dict[str, Any] = {}
            for name in self._ov_input_names:
                if name == "input_ids":
                    feed_b[name] = input_ids
                elif name == "attention_mask":
                    feed_b[name] = attention_mask
                elif name == "token_type_ids":
                    feed_b[name] = token_type_ids
            raw_out = next(iter(self._ov_compiled(feed_b).values()))
            pooled = _mean_pool(raw_out, attention_mask)
            normed = _l2_normalize(pooled)
            return [[float(x) for x in row] for row in normed]

        if self._ort_session is not None:
            feed_o: dict[str, Any] = {}
            for name in self._ort_input_names:
                if name == "input_ids":
                    feed_o[name] = input_ids
                elif name == "attention_mask":
                    feed_o[name] = attention_mask
                elif name == "token_type_ids":
                    feed_o[name] = token_type_ids
            raw_out = self._ort_session.run(None, feed_o)[0]
            pooled = _mean_pool(raw_out, attention_mask)
            normed = _l2_normalize(pooled)
            return [[float(x) for x in row] for row in normed]

        raise RuntimeError("Embedding backend not initialized")

    def embed(self, texts: list[str], *, use_cache: bool = True) -> dict[str, Any]:
        if len(texts) > DEFAULT_MAX_BATCH:
            raise ValueError(f"Batch size {len(texts)} exceeds max {DEFAULT_MAX_BATCH}")
        t0 = time.perf_counter()
        results: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_idxs: list[int] = []
        missing_keys: list[str] = []

        with self._lock:
            self._requests += 1
            for i, txt in enumerate(texts):
                key = _text_hash(txt)
                if use_cache and self.cache_capacity > 0 and key in self._cache:
                    self._cache.move_to_end(key)
                    results[i] = self._cache[key]
                    self._cache_hits += 1
                else:
                    self._cache_misses += 1
                    missing_texts.append(txt)
                    missing_idxs.append(i)
                    missing_keys.append(key)

            if missing_texts:
                computed = self._encode_uncached(missing_texts)
                for idx, key, vec in zip(missing_idxs, missing_keys, computed):
                    results[idx] = vec
                    if use_cache and self.cache_capacity > 0:
                        self._cache[key] = vec
                        self._cache.move_to_end(key)
                        while len(self._cache) > self.cache_capacity:
                            self._cache.popitem(last=False)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "embeddings": results,
            "model": self.model_id,
            "dim": self.dim,
            "backend": self.backend_name,
            "device": self.device,
            "model_file": self.model_file,
            "multilingual": self.multilingual,
            "latency_ms": elapsed_ms,
            "computed_count": len(missing_texts),
            "cached_count": len(texts) - len(missing_texts),
        }

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": True,
                "model": self.model_id,
                "dim": self.dim,
                "max_seq_len": self.max_seq_len,
                "backend": self.backend_name,
                "device": self.device,
                "model_file": self.model_file,
                "multilingual": self.multilingual,
                "language_note": "English/code-optimized; pair with CJK bigram + FTS5 hybrid RRF for Japanese.",
                "fallback_reason": self.fallback_reason,
                "load_ms": self.load_ms,
                "openvino_devices": self.available_ov_devices,
                "cache_size": len(self._cache),
                "cache_capacity": self.cache_capacity,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "requests": self._requests,
                "rss_mib": _rss_mib(),
                "worker_pid": os.getpid(),
                "executable": sys.executable,
            }


def _win32_bind_kill_on_close_job(proc: Any) -> int | None:
    """
    Binds `proc` to an anonymous Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    Guarantees zero orphan worker PIDs both when `reap()` closes the job handle (even behind
    wrapper launchers) and when the parent host (`nine_server.py`) exits abnormally.
    """
    if os.name != "nt":
        return None
    proc_handle = getattr(proc, "_handle", None)
    if not isinstance(proc_handle, int) or int(proc_handle) <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
        JobObjectExtendedLimitInformation = 9

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            h_job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(h_job)
            return None
        if not kernel32.AssignProcessToJobObject(h_job, wintypes.HANDLE(int(proc_handle))):
            kernel32.CloseHandle(h_job)
            return None
        return int(h_job)
    except Exception:
        return None


def _win32_close_job(job_handle: int | None) -> None:
    if os.name != "nt" or not job_handle:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(int(job_handle)))
    except Exception:
        pass


def _win32_ensure_pid_terminated(pid: int | None, timeout_s: float) -> None:
    """Ensures a specific real worker PID has exited in the Windows kernel before returning."""
    if os.name != "nt" or not isinstance(pid, int) or pid <= 0:
        return
    try:
        import ctypes
        from ctypes import wintypes

        PROCESS_TERMINATE = 0x0001
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        h = kernel32.OpenProcess(
            PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
            False,
            int(pid),
        )
        if not h:
            h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
        if not h:
            return
        try:
            if int(kernel32.WaitForSingleObject(h, 0)) == WAIT_TIMEOUT:
                kernel32.TerminateProcess(h, 1)
                wait_ms = max(20, int(min(1.5, max(0.05, timeout_s)) * 1000))
                kernel32.WaitForSingleObject(h, wait_ms)
        finally:
            kernel32.CloseHandle(h)
    except Exception:
        pass


class _EmbedWorkerHandle:
    """Per-process unbuffered stdio pipes + dedicated stdin writer, stdout reader, and stderr drainer."""

    def __init__(self, proc: subprocess.Popen[Any]) -> None:
        self.proc = proc
        self.worker_pid: int | None = getattr(proc, "pid", None)
        self._job_handle: int | None = _win32_bind_kill_on_close_job(proc)
        self._stdin_q: queue.Queue[tuple[bytes, threading.Event, list[BaseException | None]] | None] = queue.Queue()
        self._stdout_q: queue.Queue[str | BaseException | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._err_lock = threading.Lock()
        self._reap_lock = threading.Lock()
        self._abort_io = threading.Event()
        self._reaped = False

        self._stdin_thread = threading.Thread(
            target=self._write_stdin_loop,
            name=f"nine-embed-stdin-{proc.pid}",
            daemon=True,
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout_loop,
            name=f"nine-embed-stdout-{proc.pid}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr_loop,
            name=f"nine-embed-stderr-{proc.pid}",
            daemon=True,
        )
        self._stdin_thread.start()
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _write_stdin_loop(self) -> None:
        pipe = self.proc.stdin
        while True:
            item = self._stdin_q.get()
            if item is None:
                return
            payload, done_evt, err_box = item
            try:
                if pipe is None:
                    raise BrokenPipeError("Embed worker stdin pipe is unavailable")
                if self._abort_io.is_set():
                    raise BrokenPipeError("Embed worker stdin aborted")
                # Support both binary pipe (bufsize=0) and any text-mode mock pipe
                if isinstance(getattr(pipe, "mode", ""), str) and "b" not in getattr(pipe, "mode", "wb"):
                    pipe.write(payload.decode("utf-8"))
                    pipe.flush()
                else:
                    mv = memoryview(payload)
                    offset = 0
                    total = len(mv)
                    while offset < total:
                        if self._abort_io.is_set():
                            raise BrokenPipeError("Embed worker stdin aborted during write")
                        written = pipe.write(mv[offset : offset + 32768])
                        if written is None or written <= 0:
                            raise BrokenPipeError("Embed worker stdin write returned 0 bytes")
                        offset += written
                    try:
                        pipe.flush()
                    except Exception:
                        pass
            except BaseException as exc:
                err_box[0] = exc
            finally:
                done_evt.set()

    def _read_stdout_loop(self) -> None:
        pipe = self.proc.stdout
        if pipe is None:
            self._stdout_q.put(None)
            return
        try:
            while True:
                raw_line = pipe.readline()
                if not raw_line:
                    self._stdout_q.put(None)
                    return
                line = (
                    raw_line.decode("utf-8", errors="replace")
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line)
                )
                self._stdout_q.put(line)
        except BaseException as exc:
            self._stdout_q.put(exc)

    def _drain_stderr_loop(self) -> None:
        pipe = self.proc.stderr
        if pipe is None:
            return
        try:
            read_fn = getattr(pipe, "read1", None) or pipe.read
            while True:
                raw_chunk = read_fn(4096)
                if not raw_chunk:
                    return
                text = (
                    raw_chunk.decode("utf-8", errors="replace")
                    if isinstance(raw_chunk, (bytes, bytearray))
                    else str(raw_chunk)
                )
                for ln in text.splitlines():
                    trimmed = ln.strip()[:400]
                    if trimmed:
                        with self._err_lock:
                            self._stderr_tail.append(trimmed)
        except BaseException:
            return

    def stderr_summary(self) -> str:
        with self._err_lock:
            lines = list(self._stderr_tail)[-8:]
        return " | ".join(lines)

    def write_line(self, payload: bytes, timeout_s: float) -> None:
        if self._abort_io.is_set() or self.proc.poll() is not None:
            rc = self.proc.poll()
            raise RuntimeError(f"Embed worker is not accepting stdin (code={rc})")
        done_evt = threading.Event()
        err_box: list[BaseException | None] = [None]
        self._stdin_q.put((payload, done_evt, err_box))
        if not done_evt.wait(timeout=max(0.01, timeout_s)):
            self._abort_io.set()
            raise TimeoutError(
                f"Embed worker stdin write timed out after {timeout_s:.2f}s (pipe saturated / worker unresponsive)"
            )
        if err_box[0] is not None:
            raise RuntimeError(f"Embed worker stdin write error: {err_box[0]}") from err_box[0]

    def readline(self, timeout_s: float) -> str:
        try:
            item = self._stdout_q.get(timeout=max(0.01, timeout_s))
        except queue.Empty as exc:
            raise TimeoutError(f"Embed worker timed out after {timeout_s:.2f}s") from exc
        if item is None:
            rc = self.proc.poll()
            err = self.stderr_summary()
            suffix = f": {err}" if err else ""
            raise RuntimeError(f"Embed worker exited unexpectedly (code={rc}){suffix}")
        if isinstance(item, BaseException):
            raise RuntimeError(f"Embed worker stdout error: {item}") from item
        return item

    def reap(self, *, try_graceful: bool = False, timeout_s: float = 3.0) -> None:
        with self._reap_lock:
            if self._reaped:
                return
            deadline = time.monotonic() + max(0.2, timeout_s)
            proc = self.proc

            # Only attempt graceful RPC if idle and stdin is not already wedged; strictly bounded by <=0.25s!
            if try_graceful and (not self._abort_io.is_set()) and proc.poll() is None and self._stdin_q.empty():
                try:
                    write_budget = min(0.25, max(0.05, (deadline - time.monotonic()) * 0.25))
                    self.write_line(b'{"op":"shutdown"}\n', timeout_s=write_budget)
                    grace_wait = min(0.35, max(0.05, (deadline - time.monotonic()) * 0.25))
                    proc.wait(timeout=grace_wait)
                except Exception:
                    pass

            self._abort_io.set()
            try:
                self._stdin_q.put_nowait(None)
            except Exception:
                pass

            # CRITICAL (FIX-01B / FIX-01C): Terminate the entire worker job/process tree BEFORE closing pipes!
            # Closing `self._job_handle` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) atomically terminates `proc`
            # and any child/grandchild worker PIDs in kernel mode so inherited pipe handles release in <1ms.
            job_h = self._job_handle
            self._job_handle = None
            if job_h is not None:
                _win32_close_job(job_h)

            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                term_wait = min(0.35, max(0.05, (deadline - time.monotonic()) * 0.35))
                try:
                    proc.wait(timeout=term_wait)
                except Exception:
                    pass

            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                if os.name == "nt" and proc.poll() is None:
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=min(1.0, max(0.2, deadline - time.monotonic())),
                        )
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=max(0.15, deadline - time.monotonic()))
                except Exception:
                    pass

            if os.name == "nt" and isinstance(self.worker_pid, int) and self.worker_pid > 0:
                _win32_ensure_pid_terminated(self.worker_pid, max(0.1, deadline - time.monotonic()))

            self._stdin_thread.join(timeout=0.15)
            self._stdout_thread.join(timeout=0.15)
            self._stderr_thread.join(timeout=0.15)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._reaped = True


class EmbedWorkerClient:
    """
    Pure-stdlib client managing a lazy persistent Python 3.11 `embed_service.py --worker` process
    invoked directly via resolved `python.exe` (bypassing `py.exe`).
    Safe to import and use from Python 3.14 `nine_server.py` with zero extra dependencies.

    Guarantees (FIX-01 / FIX-01B / FIX-01C):
      - Direct Python 3.11 `python.exe` resolution (`popen_pid == worker_pid`, no `py.exe` launcher)
      - Windows `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` binding so neither timeouts nor abnormal parent crashes orphan worker PIDs
      - Bounded startup timeout, non-blocking `stdin` pipe saturation timeout, and per-RPC timeout
      - Continuous background `stderr` draining so large OpenVINO/ORT warnings never deadlock
      - Deterministic hung-process termination & reaping (`_proc = None`) so subsequent calls recover
      - Finite-time `stop()` / `shutdown()` completion even when an RPC or 1 MiB `stdin` write is wedged
    """

    def __init__(
        self,
        preferred_backend: str = "auto",
        max_pending: int = 4,
        request_timeout_s: float = 30.0,
        *,
        startup_timeout_s: float | None = None,
        shutdown_timeout_s: float = 3.0,
    ) -> None:
        self.preferred_backend = preferred_backend
        self.request_timeout_s = max(0.05, float(request_timeout_s))
        self.startup_timeout_s = max(
            0.05,
            float(self.request_timeout_s if startup_timeout_s is None else startup_timeout_s),
        )
        self.shutdown_timeout_s = max(0.2, float(shutdown_timeout_s))
        self._sem = threading.BoundedSemaphore(max(1, max_pending))
        self._state_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._handle: _EmbedWorkerHandle | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._closed: bool = False
        self._stopping_gen: int = 0
        self._req_seq: int = 0
        self._last_info: dict[str, Any] = {}
        self._last_error: str | None = None

    def _detach_handle(self, expected: _EmbedWorkerHandle | None = None) -> _EmbedWorkerHandle | None:
        with self._state_lock:
            cur = self._handle
            if cur is None:
                self._proc = None
                return None
            if expected is not None and cur is not expected:
                return expected
            self._handle = None
            self._proc = None
            return cur

    def _ensure_started(self) -> _EmbedWorkerHandle:
        dead_handle: _EmbedWorkerHandle | None = None
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Embed worker is shut down")
            cur = self._handle
            if cur is not None and cur.proc.poll() is None:
                return cur
            if cur is not None:
                dead_handle = cur
                self._handle = None
                self._proc = None
            gen = self._stopping_gen

        if dead_handle is not None:
            dead_handle.reap(try_graceful=False, timeout_s=0.5)

        py_cmd = discover_py311_command()
        if not py_cmd:
            raise RuntimeError("Python 3.11 with openvino & tokenizers not found")
        script = Path(__file__).resolve()
        cmd = [*py_cmd, str(script), "--worker", "--backend", self.preferred_backend]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
        )
        handle = _EmbedWorkerHandle(proc)

        # Publish immediately under _state_lock so concurrent stop()/shutdown() can kill in-progress startup
        aborted = False
        with self._state_lock:
            if self._closed or self._stopping_gen != gen:
                aborted = True
            else:
                self._handle = handle
                self._proc = proc
        if aborted:
            handle.reap(try_graceful=False, timeout_s=self.shutdown_timeout_s)
            raise RuntimeError("Embed worker stopped during startup")

        try:
            banner_line = handle.readline(self.startup_timeout_s)
            banner = json.loads(banner_line)
            if not isinstance(banner, dict) or not banner.get("ok"):
                err_msg = banner.get("error") if isinstance(banner, dict) else "invalid startup banner"
                raise RuntimeError(f"Embed worker init error: {err_msg}")
            info_obj = banner.get("info")
            if isinstance(info_obj, dict):
                raw_wpid = info_obj.get("worker_pid")
                if isinstance(raw_wpid, int) and raw_wpid > 0:
                    handle.worker_pid = raw_wpid
        except BaseException as exc:
            self._detach_handle(handle)
            handle.reap(try_graceful=False, timeout_s=self.shutdown_timeout_s)
            self._last_error = str(exc)
            if isinstance(exc, (TimeoutError, RuntimeError)):
                raise
            raise RuntimeError(f"Embed worker failed to start: {exc}") from exc

        with self._state_lock:
            if self._closed or self._stopping_gen != gen or self._handle is not handle:
                aborted = True
            else:
                self._last_info = banner.get("info", {})
                self._last_error = None
        if aborted:
            self._detach_handle(handle)
            handle.reap(try_graceful=False, timeout_s=self.shutdown_timeout_s)
            raise RuntimeError("Embed worker stopped during startup")
        return handle

    def embed(self, texts: list[str], *, use_cache: bool = True) -> dict[str, Any]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Embed worker is shut down")

        sem_wait = min(2.0, self.request_timeout_s)
        if not self._sem.acquire(blocking=True, timeout=sem_wait):
            raise RuntimeError("Embedding queue saturated (backpressure limit reached)")
        try:
            if not self._io_lock.acquire(blocking=True, timeout=self.request_timeout_s):
                err = TimeoutError(f"Timed out waiting for embed worker lock after {self.request_timeout_s:.2f}s")
                self._last_error = str(err)
                raise err
            handle: _EmbedWorkerHandle | None = None
            reap_needed = False
            try:
                rpc_deadline = time.monotonic() + self.request_timeout_s
                handle = self._ensure_started()
                self._req_seq += 1
                req_id = self._req_seq
                req_bytes = (
                    json.dumps(
                        {"id": req_id, "op": "embed", "texts": texts, "use_cache": use_cache},
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
                try:
                    rem_write = max(0.01, rpc_deadline - time.monotonic())
                    handle.write_line(req_bytes, timeout_s=rem_write)
                    rem_read = max(0.01, rpc_deadline - time.monotonic())
                    line = handle.readline(rem_read)
                    resp = json.loads(line)
                except BaseException:
                    reap_needed = True
                    raise

                if not isinstance(resp, dict):
                    reap_needed = True
                    raise RuntimeError("Invalid non-object JSON response from embed worker")
                if "id" in resp and resp["id"] != req_id:
                    reap_needed = True
                    raise RuntimeError(f"Embed worker RPC id mismatch ({resp.get('id')} != {req_id})")
                if not resp.get("ok"):
                    raise RuntimeError(str(resp.get("error", "embed error")))
                return resp["result"]
            except Exception as exc:
                self._last_error = str(exc)
                if reap_needed and handle is not None:
                    self._detach_handle(handle)
                    handle.reap(try_graceful=False, timeout_s=self.shutdown_timeout_s)
                raise
            finally:
                self._io_lock.release()
        finally:
            self._sem.release()

    def status(self, *, probe_start: bool = False) -> dict[str, Any]:
        snap = discover_minilm_snapshot()
        py_ok = discover_py311_command() is not None
        with self._state_lock:
            closed = self._closed
            cur = self._handle
        running = (not closed) and cur is not None and cur.proc.poll() is None
        if probe_start and (not closed) and (not running) and snap is not None and py_ok:
            if self._io_lock.acquire(blocking=True, timeout=self.startup_timeout_s):
                try:
                    h = self._ensure_started()
                    running = h.proc.poll() is None
                except Exception as exc:
                    self._last_error = str(exc)
                finally:
                    self._io_lock.release()
        return {
            "available": (not closed) and snap is not None and py_ok,
            "running": running,
            "shut_down": closed,
            "model_found": snap is not None,
            "model": "sentence-transformers/all-MiniLM-L6-v2" if snap else None,
            "dim": 384 if snap else None,
            "multilingual": False,
            "python_311_ready": py_ok,
            "preferred_backend": self.preferred_backend,
            "last_error": self._last_error,
            "info": dict(self._last_info) if self._last_info else None,
        }

    def stop(self, *, permanent: bool = False, timeout_s: float | None = None) -> None:
        eff_timeout = self.shutdown_timeout_s if timeout_s is None else max(0.2, float(timeout_s))
        deadline = time.monotonic() + eff_timeout
        with self._state_lock:
            if permanent:
                self._closed = True
            self._stopping_gen += 1
            handle = self._handle
            self._handle = None
            self._proc = None

        got_io = self._io_lock.acquire(blocking=True, timeout=0.05)
        try:
            if handle is not None:
                rem = max(0.2, deadline - time.monotonic())
                handle.reap(try_graceful=got_io, timeout_s=rem)
        finally:
            if got_io:
                self._io_lock.release()
            else:
                rem_join = max(0.05, min(0.5, deadline - time.monotonic()))
                if self._io_lock.acquire(blocking=True, timeout=rem_join):
                    self._io_lock.release()

    def shutdown(self, *, timeout_s: float | None = None) -> None:
        """Permanently shuts down the worker client, preventing post-shutdown respawns."""
        self.stop(permanent=True, timeout_s=timeout_s)


def _run_worker(preferred_backend: str, max_seq_len: int) -> int:
    try:
        eng = LocalEmbeddingEngine(preferred_backend=preferred_backend, max_seq_len=max_seq_len)
        sys.stdout.write(json.dumps({"ok": True, "info": eng.info()}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            req_id = msg.get("id") if isinstance(msg, dict) else None
            op = msg.get("op")
            if op == "shutdown":
                out: dict[str, Any] = {"ok": True}
                if req_id is not None:
                    out["id"] = req_id
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                return 0
            if op == "info":
                out = {"ok": True, "info": eng.info()}
                if req_id is not None:
                    out["id"] = req_id
                sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            if op == "embed":
                texts = msg.get("texts")
                if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                    raise ValueError("texts must be a list of strings")
                res = eng.embed(texts, use_cache=bool(msg.get("use_cache", True)))
                out = {"ok": True, "result": res}
                if req_id is not None:
                    out["id"] = req_id
                sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            raise ValueError(f"Unknown op: {op}")
        except Exception as exc:
            err_out: dict[str, Any] = {"ok": False, "error": str(exc)}
            if "req_id" in locals() and req_id is not None:
                err_out["id"] = req_id
            sys.stdout.write(json.dumps(err_out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def _run_benchmark(backends: list[str], max_seq_len: int) -> int:
    sample_texts = [
        "Asymmetric multi-GPU layer split across RTX 4070 Ti SUPER and RTX 3060.",
        "Rust tokio broadcast lag detection with sequence-numbered WebSocket replay.",
        "Blender armature bone hierarchy for a red fox tail with fluffy volume.",
        "Hybrid RAG fusion combining SQLite FTS5 BM25 and Reciprocal Rank Fusion.",
        "OpenVINO NPU inference offloads embeddings without consuming CUDA VRAM.",
        "Structured context summary preserves confirmed decisions and rejected specs.",
        "STL manifold validation measures bounding box, volume, and overhang triangles.",
        "Security audit blocks path traversal, ZIP slip, and prompt injection payloads.",
    ]
    report: dict[str, Any] = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "max_seq_len": max_seq_len,
        "results": [],
        "cosine_parity": {},
    }
    baseline_vecs: list[list[float]] | None = None
    baseline_name = ""

    for b in backends:
        rss_before = _rss_mib()
        entry: dict[str, Any] = {"backend": b}
        try:
            eng = LocalEmbeddingEngine(preferred_backend=b, max_seq_len=max_seq_len, cache_capacity=0)
            entry["info"] = eng.info()
            # Warmup
            _ = eng.embed(sample_texts[:2], use_cache=False)
            # Single latency (16 runs)
            single_ms: list[float] = []
            for i in range(16):
                out = eng.embed([sample_texts[i % len(sample_texts)]], use_cache=False)
                single_ms.append(out["latency_ms"])
            # Batch latency (8 texts x 5 runs)
            batch_ms: list[float] = []
            last_vecs: list[list[float]] = []
            for _ in range(5):
                out = eng.embed(sample_texts, use_cache=False)
                batch_ms.append(out["latency_ms"])
                last_vecs = out["embeddings"]
            avg_batch_ms = sum(batch_ms) / len(batch_ms)
            entry["ok"] = True
            entry["single_p50_ms"] = _percentile(single_ms, 50)
            entry["single_p95_ms"] = _percentile(single_ms, 95)
            entry["batch8_p50_ms"] = _percentile(batch_ms, 50)
            entry["batch8_p95_ms"] = _percentile(batch_ms, 95)
            entry["texts_per_sec_batch8"] = round((len(sample_texts) * 1000.0) / max(avg_batch_ms, 1e-6), 2)
            entry["rss_delta_mib"] = round(_rss_mib() - rss_before, 2)

            if baseline_vecs is None:
                baseline_vecs = last_vecs
                baseline_name = b
            else:
                import numpy as np

                sims = [
                    float(np.dot(np.array(a, dtype=np.float32), np.array(c, dtype=np.float32)))
                    for a, c in zip(baseline_vecs, last_vecs)
                ]
                report["cosine_parity"][f"{baseline_name}_vs_{b}"] = {
                    "min": round(min(sims), 6),
                    "mean": round(sum(sims) / len(sims), 6),
                }
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["results"].append(entry)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Local Embedding Service")
    ap.add_argument("--worker", action="store_true", help="Run JSONL stdio RPC worker")
    ap.add_argument("--benchmark", action="store_true", help="Benchmark local backends")
    ap.add_argument("--backend", default="auto", help="auto|openvino-npu|openvino-cpu|onnx-cpu")
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    args = ap.parse_args()

    if args.benchmark:
        return _run_benchmark(["openvino-npu", "openvino-cpu", "onnx-cpu"], args.max_seq_len)
    if args.worker:
        return _run_worker(args.backend, args.max_seq_len)

    eng = LocalEmbeddingEngine(preferred_backend=args.backend, max_seq_len=args.max_seq_len)
    print(json.dumps(eng.info(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

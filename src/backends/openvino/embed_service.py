#!/usr/bin/env python3
"""
NINE-Core Local Auxiliary Embedding Service (OpenVINO NPU / CPU & ONNX Runtime CPU).

Responsibilities:
  - Discovers locally cached embedding models (read-only; NEVER downloads from the internet).
  - Default target: `all-MiniLM-L6-v2` (384-dim, English/code-strong; NOT natively multilingual
    for Japanese — NINE-Agent / NINE-Core pair it with CJK bigram/trigram + SQLite FTS5 RRF).
  - Runs either:
      1. Directly inside Python 3.11 (where `openvino`, `onnxruntime`, `tokenizers` live), OR
      2. As a lazy persistent JSONL stdio worker (`--worker`) spawned by `nine_server.py`
         on Python 3.14 via `py -3.11`.
  - Priority policy: LLM-first. Uses Intel NPU or CPU ONLY (never allocates GPU.0 / GPU.1 VRAM).
  - Includes bounded LRU embedding cache, max-batch clamping, backpressure semaphore,
    and a real `--benchmark` mode comparing NPU / OpenVINO-CPU / ONNX-CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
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


def discover_py311_command() -> list[str] | None:
    """Find a Python 3.11 interpreter command capable of running OpenVINO/ORT worker."""
    env_py = os.environ.get("NINE_AUX_PYTHON")
    if env_py and Path(env_py).exists():
        return [env_py]
    if shutil.which("py"):
        try:
            rc = subprocess.run(
                ["py", "-3.11", "-c", "import openvino, tokenizers"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            if rc.returncode == 0:
                return ["py", "-3.11"]
        except Exception:
            pass
    if sys.version_info[:2] == (3, 11):
        return [sys.executable]
    return None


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
            }


class EmbedWorkerClient:
    """
    Pure-stdlib client managing a lazy persistent `py -3.11 embed_service.py --worker` process.
    Safe to import and use from Python 3.14 `nine_server.py` with zero extra dependencies.
    """

    def __init__(
        self,
        preferred_backend: str = "auto",
        max_pending: int = 4,
        request_timeout_s: float = 30.0,
    ) -> None:
        self.preferred_backend = preferred_backend
        self.request_timeout_s = request_timeout_s
        self._sem = threading.BoundedSemaphore(max(1, max_pending))
        self._io_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_info: dict[str, Any] = {}
        self._last_error: str | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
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
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        # First line from worker is readiness banner
        banner_line = proc.stdout.readline() if proc.stdout else ""
        if not banner_line:
            err = proc.stderr.read() if proc.stderr else ""
            proc.terminate()
            raise RuntimeError(f"Embed worker failed to start: {err.strip()}")
        banner = json.loads(banner_line)
        if not banner.get("ok"):
            proc.terminate()
            raise RuntimeError(f"Embed worker init error: {banner.get('error')}")
        self._last_info = banner.get("info", {})
        self._last_error = None
        self._proc = proc
        return proc

    def embed(self, texts: list[str], *, use_cache: bool = True) -> dict[str, Any]:
        if not self._sem.acquire(blocking=True, timeout=2.0):
            raise RuntimeError("Embedding queue saturated (backpressure limit reached)")
        try:
            with self._io_lock:
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                req = json.dumps({"op": "embed", "texts": texts, "use_cache": use_cache}, ensure_ascii=False)
                proc.stdin.write(req + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    self._proc = None
                    raise RuntimeError("Embed worker exited unexpectedly")
                resp = json.loads(line)
                if not resp.get("ok"):
                    raise RuntimeError(str(resp.get("error", "embed error")))
                return resp["result"]
        except Exception as exc:
            self._last_error = str(exc)
            raise
        finally:
            self._sem.release()

    def status(self, *, probe_start: bool = False) -> dict[str, Any]:
        snap = discover_minilm_snapshot()
        py_ok = discover_py311_command() is not None
        running = self._proc is not None and self._proc.poll() is None
        if probe_start and not running and snap is not None and py_ok:
            try:
                with self._io_lock:
                    self._ensure_started()
                running = True
            except Exception as exc:
                self._last_error = str(exc)
        return {
            "available": snap is not None and py_ok,
            "running": running,
            "model_found": snap is not None,
            "model": "sentence-transformers/all-MiniLM-L6-v2" if snap else None,
            "dim": 384 if snap else None,
            "multilingual": False,
            "python_311_ready": py_ok,
            "preferred_backend": self.preferred_backend,
            "last_error": self._last_error,
            "info": dict(self._last_info) if self._last_info else None,
        }

    def stop(self) -> None:
        with self._io_lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and proc.poll() is None:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=3.0)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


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
            op = msg.get("op")
            if op == "shutdown":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                return 0
            if op == "info":
                sys.stdout.write(json.dumps({"ok": True, "info": eng.info()}, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            if op == "embed":
                texts = msg.get("texts")
                if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                    raise ValueError("texts must be a list of strings")
                res = eng.embed(texts, use_cache=bool(msg.get("use_cache", True)))
                sys.stdout.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            raise ValueError(f"Unknown op: {op}")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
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

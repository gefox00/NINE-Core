#!/usr/bin/env python3
"""
NINE-Core R1.4 STABILIZATION-01 Bug-Reproduction & Regression Suite

Covers:
  - FIX-01: EmbedWorkerClient startup timeout, RPC timeout, stderr pipe draining,
            hung-process reaping & recovery, and finite-time stop()/shutdown() under hung RPC.
  - FIX-02: Muse-Glimmer reasoning strength (`reasoning_effort`) vs token budget
            (`reasoning_budget`) separation, effective `reasoning_effort=none/off`
            handling (no Jinja exception and no silent fallback to `xhigh`=512),
            and deterministic FAILURE of thought-only (`content=""`, `reasoning_content!=""`)
            outputs across `verify_quality.py`, `bench_chat_realworld.py`, and
            `bench_long_context_niah.py`.
  - FIX-03: Shutdown race & orphan prevention across `load`, `load_async`, `unload`,
            `start_autotune` (`finally:` restore block), `/nine/quality`, `/nine/embeddings`,
            and in-flight inference drain.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SERVER_DIR = SRC_DIR / "server"
BENCH_DIR = ROOT_DIR / "benchmarks"
for p in (str(SRC_DIR), str(SERVER_DIR), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import backends.openvino.embed_service as embed_service  # noqa: E402
from backends.openvino.embed_service import EmbedWorkerClient  # noqa: E402
from bench_chat_realworld import evaluate_task_output, run_chat_stream  # noqa: E402
from bench_long_context_niah import build_staged_niah_prompt, run_staged_niah  # noqa: E402
from core.engine_config import (  # noqa: E402
    DEFAULT_MODEL,
    ConfigValidationError,
    build_engine_launch_spec,
    normalize_chat_completion_payload,
    resolve_engine_config,
)
from nine_server import NineCoreEngineManager, make_handler  # noqa: E402
from verify_quality import (  # noqa: E402
    chat as vq_chat,
    msg_text,
    run_agentic_mock_tool_workflow,
    run_suite,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    conn.request(method, path, body=raw, headers=headers)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", errors="replace")
    status = resp.status
    conn.close()
    return status, json.loads(data) if data.strip() else {}


def _force_kill_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.kill()
        proc.wait(timeout=3.0)
    except Exception:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _is_windows_pid_alive(pid: int) -> bool:
    """Checks Windows kernel process object termination state directly via OpenProcess + WaitForSingleObject."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SYNCHRONIZE = 0x00100000
    WAIT_TIMEOUT = 0x00000102
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
    if not h:
        return False
    try:
        return int(kernel32.WaitForSingleObject(h, 0)) == WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(h)


def _force_kill_pid(pid: int | None) -> None:
    if not pid or pid <= 0 or not _is_windows_pid_alive(pid):
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


FAKE_EMBED_WORKER_CODE = textwrap.dedent(
    """\
    import json
    import pathlib
    import sys
    import time

    mode = sys.argv[1]
    state_file = pathlib.Path(sys.argv[2])
    marker_file = pathlib.Path(sys.argv[3])

    count = int(state_file.read_text(encoding="utf-8")) if state_file.exists() else 0
    count += 1
    state_file.write_text(str(count), encoding="utf-8")

    if mode == "startup_hang":
        marker_file.write_text("started", encoding="utf-8")
        time.sleep(30.0)
        sys.exit(0)

    if mode == "stderr_flood":
        chunk = ("W" * 1023 + "\\n") * 512  # 512 KiB > Windows 64 KiB pipe buffer
        sys.stderr.write(chunk)
        sys.stderr.flush()

    banner = {"ok": True, "info": {"backend": "mock-ov", "device": "CPU", "spawn_seq": count}}
    sys.stdout.write(json.dumps(banner) + "\\n")
    sys.stdout.flush()

    if mode == "stdin_unread_forever" or (mode == "stdin_unread_first_then_ok" and count == 1):
        marker_file.write_text("ready_unread_stdin", encoding="utf-8")
        time.sleep(30.0)
        sys.exit(0)

    while True:
        try:
            line = sys.stdin.readline()
        except Exception:
            line = ""
        if not line:
            if mode == "rpc_hang_forever":
                time.sleep(30.0)
            break
        req = json.loads(line)
        op = req.get("op")
        if op == "shutdown":
            sys.stdout.write(json.dumps({"ok": True}) + "\\n")
            sys.stdout.flush()
            break
        if mode == "stderr_flood":
            sys.stderr.write(("E" * 1023 + "\\n") * 512)
            sys.stderr.flush()
        if mode == "rpc_hang_forever" or (mode == "hang_first_rpc_then_ok" and count == 1):
            marker_file.write_text("in_rpc", encoding="utf-8")
            time.sleep(30.0)
            continue
        texts = req.get("texts") or []
        res = {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "dim": 4,
            "backend": "mock-ov",
            "device": "CPU",
            "multilingual": False,
            "latency_ms": 0.5,
            "cached_count": 0,
            "computed_count": len(texts),
            "embeddings": [[0.25, 0.5, 0.75, 1.0] for _ in texts],
        }
        resp = {"ok": True, "result": res}
        if "id" in req:
            resp["id"] = req["id"]
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    """
)


class TestFix01EmbedWorkerStability(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.worker_py = self.tmp_path / "fake_embed_worker.py"
        self.worker_py.write_text(FAKE_EMBED_WORKER_CODE, encoding="utf-8")
        self.state_file = self.tmp_path / "spawn_count.txt"
        self.marker_file = self.tmp_path / "marker.txt"
        self.spawned: list[subprocess.Popen[Any]] = []
        self._real_popen = subprocess.Popen

    def tearDown(self) -> None:
        for p in self.spawned:
            _force_kill_proc(p)

    def _patch_worker_mode(self, mode: str):
        real_popen = self._real_popen
        spawned = self.spawned
        worker_py = self.worker_py
        state_file = self.state_file
        marker_file = self.marker_file

        def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
            if any("embed_service.py" in str(c) for c in cmd):
                override_cmd = [sys.executable, "-u", str(worker_py), mode, str(state_file), str(marker_file)]
                p = real_popen(override_cmd, *args, **kwargs)
                spawned.append(p)
                return p
            return real_popen(cmd, *args, **kwargs)

        return mock.patch.multiple(
            embed_service,
            discover_py311_command=lambda: [sys.executable],
            subprocess=mock.Mock(
                Popen=_fake_popen,
                PIPE=subprocess.PIPE,
                DEVNULL=subprocess.DEVNULL,
                TimeoutExpired=subprocess.TimeoutExpired,
                run=subprocess.run,
            ),
        )

    def test_fix01_startup_hang_times_out_and_reaps_process(self) -> None:
        with self._patch_worker_mode("startup_hang"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=0.3)
            self.addCleanup(lambda: _force_kill_proc(self.spawned[0]) if self.spawned else None)

            err_box: list[BaseException] = []
            t0 = time.perf_counter()

            def _call() -> None:
                try:
                    client.embed(["startup timeout probe"])
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_call, daemon=True)
            th.start()
            th.join(timeout=1.6)
            elapsed_s = time.perf_counter() - t0

            self.assertFalse(th.is_alive(), "EmbedWorkerClient hung past startup timeout!")
            self.assertEqual(len(err_box), 1)
            self.assertGreaterEqual(elapsed_s, 0.2)
            self.assertLess(elapsed_s, 1.5)
            self.assertEqual(len(self.spawned), 1)
            self.assertIsNotNone(self.spawned[0].poll(), "Hung startup worker process was NOT reaped!")

    def test_fix01_heavy_stderr_flood_does_not_deadlock(self) -> None:
        with self._patch_worker_mode("stderr_flood"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=3.0)
            res_box: list[dict[str, Any]] = []
            err_box: list[BaseException] = []

            def _call() -> None:
                try:
                    res_box.append(client.embed(["alpha", "beta"]))
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_call, daemon=True)
            th.start()
            th.join(timeout=3.5)

            self.assertFalse(th.is_alive(), "EmbedWorkerClient deadlocked on 1 MiB stderr output!")
            self.assertEqual(err_box, [])
            self.assertEqual(len(res_box), 1)
            self.assertEqual(len(res_box[0]["embeddings"]), 2)
            client.stop()
            self.assertIsNotNone(self.spawned[0].poll())

    def test_fix01_rpc_hang_times_out_reaps_worker_and_recovers(self) -> None:
        with self._patch_worker_mode("hang_first_rpc_then_ok"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=0.35)
            err_box: list[BaseException] = []
            t0 = time.perf_counter()

            def _call_first() -> None:
                try:
                    client.embed(["first_rpc_hangs"])
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_call_first, daemon=True)
            th.start()
            th.join(timeout=1.8)
            elapsed_s = time.perf_counter() - t0

            self.assertFalse(th.is_alive(), "EmbedWorkerClient hung past RPC request_timeout_s!")
            self.assertEqual(len(err_box), 1)
            self.assertGreaterEqual(elapsed_s, 0.25)
            self.assertLess(elapsed_s, 1.6)
            self.assertEqual(len(self.spawned), 1)
            self.assertIsNotNone(self.spawned[0].poll(), "Hung RPC worker PID was NOT terminated/reaped!")

            # Next request must cleanly spawn a fresh worker and succeed
            rec_box: list[dict[str, Any]] = []
            rec_err: list[BaseException] = []

            def _call_second() -> None:
                try:
                    rec_box.append(client.embed(["second_rpc_recovers"]))
                except BaseException as exc:
                    rec_err.append(exc)

            th2 = threading.Thread(target=_call_second, daemon=True)
            th2.start()
            th2.join(timeout=2.0)
            self.assertFalse(th2.is_alive())
            self.assertEqual(rec_err, [])
            self.assertEqual(len(rec_box), 1)
            self.assertEqual(len(self.spawned), 2)
            client.stop()

    def test_fix01_stop_completes_in_finite_time_while_rpc_is_hung(self) -> None:
        with self._patch_worker_mode("rpc_hang_forever"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=20.0)
            rpc_err: list[BaseException] = []

            def _inflight_rpc() -> None:
                try:
                    client.embed(["wedged_in_npu"])
                except BaseException as exc:
                    rpc_err.append(exc)

            th_rpc = threading.Thread(target=_inflight_rpc, daemon=True)
            th_rpc.start()

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not self.marker_file.exists():
                time.sleep(0.02)
            self.assertTrue(self.marker_file.exists(), "Fake worker did not reach in-flight RPC state")

            t_stop0 = time.perf_counter()
            th_stop = threading.Thread(target=client.stop, daemon=True)
            th_stop.start()
            th_stop.join(timeout=2.0)
            stop_elapsed_s = time.perf_counter() - t_stop0

            self.assertFalse(
                th_stop.is_alive(),
                "EmbedWorkerClient.stop() deadlocked waiting on _io_lock held by hung RPC!",
            )
            self.assertLess(stop_elapsed_s, 1.8)
            th_rpc.join(timeout=1.0)
            self.assertFalse(th_rpc.is_alive(), "In-flight embed() thread did not unblock after stop()!")
            self.assertIsNotNone(self.spawned[0].poll(), "Worker process survived stop()!")

    def test_fix01_shutdown_during_startup_hang_completes_quickly_and_blocks_respawn(self) -> None:
        with self._patch_worker_mode("startup_hang"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=20.0)
            start_err: list[BaseException] = []

            def _starting_rpc() -> None:
                try:
                    client.embed(["hung_in_startup"])
                except BaseException as exc:
                    start_err.append(exc)

            th_start = threading.Thread(target=_starting_rpc, daemon=True)
            th_start.start()

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not self.marker_file.exists():
                time.sleep(0.02)
            self.assertTrue(self.marker_file.exists())

            t0 = time.perf_counter()
            client.shutdown(timeout_s=1.5)
            elapsed_s = time.perf_counter() - t0
            th_start.join(timeout=1.0)

            self.assertLess(elapsed_s, 1.8)
            self.assertFalse(th_start.is_alive())
            self.assertEqual(len(self.spawned), 1)
            self.assertIsNotNone(self.spawned[0].poll())

            # Permanent shutdown MUST prevent subsequent embed() calls from respawning any child process
            with self.assertRaises(RuntimeError):
                client.embed(["must_not_respawn"])
            self.assertEqual(len(self.spawned), 1)

    def test_fix01b_unread_stdin_1mib_pipe_saturation_rpc_timeout_reap_and_recovery(self) -> None:
        """FIX-01B: Worker never reads stdin while RPC writes 1 MiB (saturating OS pipe buffer)."""
        with self._patch_worker_mode("stdin_unread_first_then_ok"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=0.40)
            big_1mib_text = "X" * (1024 * 1024)
            err_box: list[BaseException] = []
            t0 = time.perf_counter()

            def _call_jammed() -> None:
                try:
                    client.embed([big_1mib_text])
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_call_jammed, daemon=True)
            th.start()
            th.join(timeout=2.0)
            elapsed_s = time.perf_counter() - t0

            self.assertFalse(
                th.is_alive(),
                "EmbedWorkerClient blocked indefinitely inside 1 MiB stdin.write() when worker stopped reading stdin!",
            )
            self.assertEqual(len(err_box), 1)
            self.assertGreaterEqual(elapsed_s, 0.25)
            self.assertLess(elapsed_s, 1.9)
            self.assertEqual(len(self.spawned), 1)
            self.assertIsNotNone(
                self.spawned[0].poll(),
                "stdin-unresponsive worker process was NOT terminated and reaped!",
            )

            # Next RPC MUST cleanly spawn a fresh worker and succeed
            rec_box: list[dict[str, Any]] = []
            rec_err: list[BaseException] = []

            def _call_recover() -> None:
                try:
                    rec_box.append(client.embed(["recovered after 1 MiB stdin pipe jam"]))
                except BaseException as exc:
                    rec_err.append(exc)

            th2 = threading.Thread(target=_call_recover, daemon=True)
            th2.start()
            th2.join(timeout=2.0)
            self.assertFalse(th2.is_alive())
            self.assertEqual(rec_err, [])
            self.assertEqual(len(rec_box), 1)
            self.assertEqual(len(rec_box[0]["embeddings"]), 1)
            self.assertEqual(len(self.spawned), 2)
            client.shutdown(timeout_s=1.5)
            self.assertIsNotNone(self.spawned[1].poll())

    def test_fix01b_shutdown_completes_quickly_while_1mib_stdin_write_is_blocked(self) -> None:
        """FIX-01B: shutdown() completes in finite time even while an in-flight 1 MiB stdin write is blocked."""
        with self._patch_worker_mode("stdin_unread_forever"):
            client = EmbedWorkerClient(preferred_backend="auto", request_timeout_s=20.0, shutdown_timeout_s=1.5)
            big_1mib_text = "Y" * (1024 * 1024)
            rpc_err: list[BaseException] = []

            def _jammed_write_rpc() -> None:
                try:
                    client.embed([big_1mib_text])
                except BaseException as exc:
                    rpc_err.append(exc)

            th_rpc = threading.Thread(target=_jammed_write_rpc, daemon=True)
            th_rpc.start()

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not self.marker_file.exists():
                time.sleep(0.02)
            self.assertTrue(self.marker_file.exists())
            time.sleep(0.15)  # Ensure 1 MiB write has saturated OS pipe buffer

            t_sd0 = time.perf_counter()
            th_sd = threading.Thread(target=lambda: client.shutdown(timeout_s=1.5), daemon=True)
            th_sd.start()
            th_sd.join(timeout=2.0)
            sd_elapsed_s = time.perf_counter() - t_sd0

            self.assertFalse(
                th_sd.is_alive(),
                "EmbedWorkerClient.shutdown() deadlocked on saturated 1 MiB stdin pipe!",
            )
            self.assertLess(sd_elapsed_s, 1.9)
            th_rpc.join(timeout=1.0)
            self.assertFalse(th_rpc.is_alive(), "Blocked 1 MiB embed() call did not unblock after shutdown()!")
            self.assertEqual(len(self.spawned), 1)
            self.assertIsNotNone(self.spawned[0].poll(), "Worker process survived shutdown()!")

            with self.assertRaises(RuntimeError):
                client.embed(["must_not_respawn_after_shutdown"])
            self.assertEqual(len(self.spawned), 1)

    @unittest.skipUnless(os.name == "nt", "Windows real worker PID & py.exe launcher test")
    def test_fix01c_discover_py311_resolves_direct_python311_exe_without_py_launcher(self) -> None:
        """FIX-01C (R1.7): discover_py311_command() must resolve direct python.exe (never py.exe)."""
        cmd = embed_service.discover_py311_command()
        if cmd is None:
            self.skipTest("Python 3.11 with openvino & tokenizers not installed")
        self.assertEqual(
            len(cmd),
            1,
            f"Expected direct 1-element python.exe path without py.exe flags, got {cmd}",
        )
        exe_path = Path(cmd[0])
        self.assertTrue(exe_path.is_file(), f"Resolved executable does not exist: {exe_path}")
        self.assertNotIn(
            exe_path.name.lower(),
            ("py.exe", "py"),
            f"Must NOT launch via py.exe launcher: {exe_path}",
        )

        snap = embed_service.discover_minilm_snapshot()
        if snap is None:
            self.skipTest("Cached all-MiniLM-L6-v2 snapshot not present")

        client = EmbedWorkerClient(preferred_backend="openvino-cpu", request_timeout_s=15.0)
        worker_pid: int | None = None
        try:
            res = client.embed(["direct python311 worker pid verification"], use_cache=False)
            self.assertEqual(res["dim"], 384)
            st = client.status()
            info = st.get("info") or {}
            worker_pid = info.get("worker_pid")
            self.assertIsInstance(worker_pid, int, f"Worker info missing worker_pid: {info}")
            self.addCleanup(lambda: _force_kill_pid(worker_pid))
            assert client._proc is not None
            popen_pid = client._proc.pid
            self.assertEqual(
                popen_pid,
                worker_pid,
                f"Popen PID ({popen_pid}) != real worker PID ({worker_pid}); intermediate launcher detected!",
            )
            self.assertTrue(_is_windows_pid_alive(worker_pid))
        finally:
            client.shutdown(timeout_s=3.0)

        assert worker_pid is not None
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and _is_windows_pid_alive(worker_pid):
            time.sleep(0.02)
        self.assertFalse(
            _is_windows_pid_alive(worker_pid),
            f"Real worker PID {worker_pid} remained alive after shutdown()!",
        )

    @unittest.skipUnless(os.name == "nt", "Windows real worker PID timeout & wrapper reap test")
    def test_fix01c_windows_real_worker_pid_reaped_on_rpc_timeout_stdin_jam_and_launcher_wrapper(self) -> None:
        """FIX-01C (R1.7): Real Windows worker PIDs must never remain after RPC/stdin timeout, even behind a wrapper."""
        cmd = embed_service.discover_py311_command()
        if cmd is None:
            self.skipTest("Python 3.11 with openvino & tokenizers not installed")
        real_py311_probe = subprocess.run(
            [*cmd, "-c", "import sys; print(sys.executable)"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        real_py311_exe = real_py311_probe.stdout.strip()
        self.assertTrue(Path(real_py311_exe).is_file())

        real_worker_script = self.tmp_path / "real_win_worker.py"
        pid_log = self.tmp_path / "real_worker_pids.jsonl"
        mode_file = self.tmp_path / "real_worker_mode.txt"
        real_worker_script.write_text(
            textwrap.dedent(
                """\
                import json, os, pathlib, sys, time

                pid_log = pathlib.Path(os.environ["NINE_TEST_PID_LOG"])
                mode_file = pathlib.Path(os.environ["NINE_TEST_MODE_FILE"])
                seq = len(pid_log.read_text(encoding="utf-8").splitlines()) + 1 if pid_log.exists() else 1
                rec = {"seq": seq, "worker_pid": os.getpid(), "ppid": os.getppid(), "exe": sys.executable}
                with pid_log.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(rec) + "\\n")

                mode = mode_file.read_text(encoding="utf-8").strip()
                banner = {
                    "ok": True,
                    "info": {
                        "backend": "openvino-cpu",
                        "device": "CPU",
                        "worker_pid": os.getpid(),
                        "executable": sys.executable,
                        "seq": seq,
                    },
                }
                sys.stdout.write(json.dumps(banner) + "\\n")
                sys.stdout.flush()

                if mode == "stdin_jam_first" and seq == 1:
                    time.sleep(30.0)
                    sys.exit(0)

                for raw in sys.stdin:
                    req = json.loads(raw)
                    if req.get("op") == "shutdown":
                        sys.stdout.write(json.dumps({"ok": True}) + "\\n")
                        sys.stdout.flush()
                        sys.exit(0)
                    if (mode == "rpc_hang_first" and seq == 1) or mode == "rpc_hang_always":
                        time.sleep(30.0)
                        sys.exit(0)
                    texts = req.get("texts") or []
                    out = {
                        "id": req.get("id"),
                        "ok": True,
                        "result": {
                            "embeddings": [[1.0, 0.0, 0.0, 0.0] for _ in texts],
                            "model": "sentence-transformers/all-MiniLM-L6-v2",
                            "dim": 4,
                            "backend": "openvino-cpu",
                            "device": "CPU",
                            "multilingual": False,
                            "latency_ms": 0.2,
                            "computed_count": len(texts),
                            "cached_count": 0,
                        },
                    }
                    sys.stdout.write(json.dumps(out) + "\\n")
                    sys.stdout.flush()
                """
            ),
            encoding="utf-8",
        )

        def _cleanup_logged_pids() -> None:
            if pid_log.exists():
                for ln in pid_log.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        d = json.loads(ln)
                        _force_kill_pid(d.get("worker_pid"))
                        _force_kill_pid(d.get("ppid") if d.get("ppid") != os.getpid() else None)

        self.addCleanup(_cleanup_logged_pids)

        env_patch = {
            "NINE_TEST_PID_LOG": str(pid_log),
            "NINE_TEST_MODE_FILE": str(mode_file),
        }

        # (a) Real Python 3.11 RPC timeout -> real worker_pid must be dead -> next RPC recovers
        mode_file.write_text("rpc_hang_first", encoding="utf-8")
        with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(
            embed_service, "__file__", str(real_worker_script)
        ):
            client = EmbedWorkerClient(preferred_backend="openvino-cpu", request_timeout_s=0.45, shutdown_timeout_s=1.5)
            self.addCleanup(lambda: client.shutdown(timeout_s=1.5))
            with self.assertRaises(TimeoutError):
                client.embed(["trigger real win32 rpc timeout"])
            recs = [json.loads(x) for x in pid_log.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(recs), 1)
            hung_worker_pid = recs[0]["worker_pid"]
            self.assertFalse(
                _is_windows_pid_alive(hung_worker_pid),
                f"Real worker PID {hung_worker_pid} survived RPC timeout!",
            )

            # Recovery RPC spawns seq=2 and succeeds
            ok_res = client.embed(["recovered on real python 3.11"])
            self.assertEqual(len(ok_res["embeddings"]), 1)
            recs = [json.loads(x) for x in pid_log.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(recs), 2)
            rec_worker_pid = recs[1]["worker_pid"]
            self.assertNotEqual(rec_worker_pid, hung_worker_pid)
            client.shutdown(timeout_s=1.5)
            self.assertFalse(_is_windows_pid_alive(rec_worker_pid))

        # (b) Real Python 3.11 1 MiB unread-stdin saturation timeout -> real worker_pid must be dead
        pid_log.unlink(missing_ok=True)
        mode_file.write_text("stdin_jam_first", encoding="utf-8")
        with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(
            embed_service, "__file__", str(real_worker_script)
        ):
            client2 = EmbedWorkerClient(preferred_backend="openvino-cpu", request_timeout_s=0.45, shutdown_timeout_s=1.5)
            self.addCleanup(lambda: client2.shutdown(timeout_s=1.5))
            with self.assertRaises((TimeoutError, RuntimeError)):
                client2.embed(["Z" * (1024 * 1024)])
            recs2 = [json.loads(x) for x in pid_log.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(recs2), 1)
            jammed_pid = recs2[0]["worker_pid"]
            self.assertFalse(
                _is_windows_pid_alive(jammed_pid),
                f"Real worker PID {jammed_pid} survived 1 MiB stdin timeout!",
            )
            client2.shutdown(timeout_s=1.5)

        # (c) Non-Job-Object launcher wrapper (simulating classic py.exe / wrapper stub where launcher_pid != worker_pid)
        pid_log.unlink(missing_ok=True)
        mode_file.write_text("rpc_hang_always", encoding="utf-8")
        wrapper_py = self.tmp_path / "non_job_launcher_wrapper.py"
        wrapper_py.write_text(
            textwrap.dedent(
                f"""\
                import subprocess, sys
                p = subprocess.Popen([{real_py311_exe!r}, *sys.argv[1:]])
                raise SystemExit(p.wait())
                """
            ),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(
            embed_service, "__file__", str(real_worker_script)
        ), mock.patch.object(
            embed_service, "discover_py311_command", return_value=[sys.executable, str(wrapper_py)]
        ):
            client3 = EmbedWorkerClient(preferred_backend="openvino-cpu", request_timeout_s=0.45, shutdown_timeout_s=1.5)
            self.addCleanup(lambda: client3.shutdown(timeout_s=1.5))
            # Register PID force-kill AFTER client3.shutdown so LIFO runs _cleanup_logged_pids FIRST!
            self.addCleanup(_cleanup_logged_pids)
            c3_err: list[BaseException] = []

            def _run_c3() -> None:
                try:
                    client3.embed(["trigger timeout behind non-job wrapper launcher"])
                except BaseException as exc:
                    c3_err.append(exc)

            th3 = threading.Thread(target=_run_c3, daemon=True)
            th3.start()
            th3.join(timeout=2.5)
            recs3 = (
                [json.loads(x) for x in pid_log.read_text(encoding="utf-8").splitlines() if x.strip()]
                if pid_log.exists()
                else []
            )
            self.assertEqual(len(recs3), 1)
            wrapper_pid = recs3[0]["ppid"]
            grandchild_worker_pid = recs3[0]["worker_pid"]
            self.assertNotEqual(wrapper_pid, grandchild_worker_pid)
            self.assertFalse(
                th3.is_alive(),
                f"reap() blocked >2.5s because grandchild worker PID {grandchild_worker_pid} survived as orphan holding stdio pipes!",
            )
            self.assertEqual(len(c3_err), 1)
            self.assertIsInstance(c3_err[0], TimeoutError)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and (
                _is_windows_pid_alive(wrapper_pid) or _is_windows_pid_alive(grandchild_worker_pid)
            ):
                time.sleep(0.02)
            self.assertFalse(
                _is_windows_pid_alive(wrapper_pid),
                f"Wrapper launcher PID {wrapper_pid} survived timeout!",
            )
            self.assertFalse(
                _is_windows_pid_alive(grandchild_worker_pid),
                f"Grandchild real worker PID {grandchild_worker_pid} survived as orphan after launcher termination!",
            )

    @unittest.skipUnless(os.name == "nt", "Windows parent abnormal termination orphan-prevention test")
    def test_fix01c_windows_real_worker_pid_does_not_survive_parent_abnormal_crash(self) -> None:
        """FIX-01C (R1.7): When parent host crashes abnormally (TerminateProcess), real worker PID must not remain."""
        if embed_service.discover_py311_command() is None:
            self.skipTest("Python 3.11 with openvino & tokenizers not installed")

        hung_worker_py = self.tmp_path / "hung_on_parent_crash_worker.py"
        hung_worker_py.write_text(
            textwrap.dedent(
                """\
                import json, os, sys, time
                banner = {
                    "ok": True,
                    "info": {"backend": "openvino-cpu", "device": "CPU", "worker_pid": os.getpid()},
                }
                sys.stdout.write(json.dumps(banner) + "\\n")
                sys.stdout.flush()
                # Ignore stdin EOF completely to simulate worker wedged inside native C++/NPU inference
                time.sleep(30.0)
                """
            ),
            encoding="utf-8",
        )

        parent_host_py = self.tmp_path / "fake_nine_server_host.py"
        openvino_dir = str((ROOT_DIR / "src" / "backends" / "openvino").resolve())
        parent_host_py.write_text(
            textwrap.dedent(
                f"""\
                import json, os, sys, time
                sys.path.insert(0, {openvino_dir!r})
                import embed_service
                embed_service.__file__ = {str(hung_worker_py)!r}
                client = embed_service.EmbedWorkerClient(preferred_backend="openvino-cpu", request_timeout_s=10.0)
                client._ensure_started()
                info = client._last_info or {{}}
                assert client._proc is not None
                out = {{
                    "parent_pid": os.getpid(),
                    "popen_pid": client._proc.pid,
                    "worker_pid": info.get("worker_pid"),
                }}
                sys.stdout.write(json.dumps(out) + "\\n")
                sys.stdout.flush()
                time.sleep(30.0)
                """
            ),
            encoding="utf-8",
        )

        parent_proc = subprocess.Popen(
            [sys.executable, "-u", str(parent_host_py)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        pids: dict[str, Any] = {}
        try:
            assert parent_proc.stdout is not None
            line = parent_proc.stdout.readline().strip()
            if not line:
                err_txt = parent_proc.stderr.read() if parent_proc.stderr else ""
                self.fail(f"Parent host failed to start: {err_txt}")
            pids = json.loads(line)
            self.addCleanup(lambda: _force_kill_pid(pids.get("popen_pid")))
            self.addCleanup(lambda: _force_kill_pid(pids.get("worker_pid")))

            worker_pid = int(pids["worker_pid"])
            popen_pid = int(pids["popen_pid"])
            self.assertTrue(_is_windows_pid_alive(worker_pid))

            # Abruptly kill parent host (TerminateProcess — no shutdown(), no finally, no atexit!)
            parent_proc.kill()
            parent_proc.wait(timeout=3.0)

            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and (
                _is_windows_pid_alive(worker_pid) or _is_windows_pid_alive(popen_pid)
            ):
                time.sleep(0.02)

            self.assertFalse(
                _is_windows_pid_alive(popen_pid),
                f"Worker popen PID {popen_pid} survived parent abnormal crash as orphan!",
            )
            self.assertFalse(
                _is_windows_pid_alive(worker_pid),
                f"Real worker PID {worker_pid} survived parent abnormal crash as orphan!",
            )
        finally:
            _force_kill_proc(parent_proc)


class FakeEngineProc:
    """Deterministic fake engine process tracking live count for shutdown race checks."""

    live_count = 0
    _pid_seq = 70000
    _lock = threading.Lock()

    def __init__(self, cmd: list[str], *, startup_delay_s: float = 0.03, fail_code: int | None = None) -> None:
        with FakeEngineProc._lock:
            FakeEngineProc._pid_seq += 1
            self.pid = FakeEngineProc._pid_seq
            FakeEngineProc.live_count += 1
        self.cmd = list(cmd)
        self.ready_at = time.monotonic() + startup_delay_s
        self.fail_code = fail_code
        self.returncode: int | None = None

    def _finish(self, code: int) -> None:
        with FakeEngineProc._lock:
            if self.returncode is None:
                self.returncode = code
                FakeEngineProc.live_count = max(0, FakeEngineProc.live_count - 1)

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        if self.fail_code is not None and time.monotonic() >= self.ready_at:
            self._finish(self.fail_code)
            return self.returncode
        return None

    def is_healthy(self) -> bool:
        return self.poll() is None and time.monotonic() >= self.ready_at

    def terminate(self) -> None:
        self._finish(0)

    def kill(self) -> None:
        self._finish(-9)

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self._finish(0)
        return self.returncode


class TestFix02MuseReasoningAndThoughtOnlyRejection(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.muse_model = self.tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.draft_model = self.tmp_path / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.fake_exe = self.tmp_path / "llama-server.exe"
        for f in (self.muse_model, self.draft_model, self.fake_exe):
            f.write_bytes(b"GGUF_FAKE")

    def test_fix02_muse_strength_and_budget_separated_in_engine_config(self) -> None:
        # 1. High strength (256) paired with small independent token budget (128)
        r_hi = resolve_engine_config(
            {
                "model": str(self.muse_model),
                "profile": "BALANCED",
                "reasoning_effort": "high",
                "reasoning_budget": 128,
            },
            validate_paths=False,
        )
        self.assertEqual(r_hi.get("reasoning_effort"), "high")
        self.assertEqual(r_hi.get("reasoning_strength"), 256)
        self.assertEqual(r_hi.get("reasoning_budget"), 128)
        cmd_hi, _ = build_engine_launch_spec(r_hi, engine_exe=self.fake_exe, backend_port=9192)
        self.assertIn("--reasoning-effort", cmd_hi)
        self.assertEqual(cmd_hi[cmd_hi.index("--reasoning-effort") + 1], "high")
        self.assertIn("--reasoning-budget", cmd_hi)
        self.assertEqual(cmd_hi[cmd_hi.index("--reasoning-budget") + 1], "128")

        # 2. Low strength (8) paired with larger independent token budget (1024)
        r_lo = resolve_engine_config(
            {
                "model": str(self.muse_model),
                "profile": "BALANCED",
                "reasoning_effort": "low",
                "reasoning_budget": 1024,
            },
            validate_paths=False,
        )
        self.assertEqual(r_lo.get("reasoning_effort"), "low")
        self.assertEqual(r_lo.get("reasoning_strength"), 8)
        self.assertEqual(r_lo.get("reasoning_budget"), 1024)

        # 3. reasoning_effort="none" and "off" on Muse map template kwarg to "low" + budget 0
        # (avoiding both Muse Jinja exception on "none"/"off" AND server-common.cpp erase -> 'xhigh'=512!)
        for off_val in ("none", "off"):
            r_off = resolve_engine_config(
                {"model": str(self.muse_model), "profile": "BALANCED", "reasoning_effort": off_val},
                validate_paths=False,
            )
            self.assertEqual(r_off.get("reasoning_effort"), off_val)
            self.assertEqual(r_off.get("template_reasoning_effort"), "low")
            self.assertEqual(r_off.get("effective_reasoning_budget"), 0)
            cmd_off, _ = build_engine_launch_spec(r_off, engine_exe=self.fake_exe, backend_port=9192)
            self.assertIn("--reasoning-effort", cmd_off)
            self.assertEqual(cmd_off[cmd_off.index("--reasoning-effort") + 1], "low")
            self.assertIn("--reasoning-budget", cmd_off)
            self.assertEqual(cmd_off[cmd_off.index("--reasoning-budget") + 1], "0")

        # 4. Invalid effort or conflicting none + positive budget -> ConfigValidationError (400)
        with self.assertRaises(ConfigValidationError):
            resolve_engine_config(
                {"model": str(self.muse_model), "profile": "BALANCED", "reasoning_effort": "invalid_level"},
                validate_paths=False,
            )
        with self.assertRaises(ConfigValidationError):
            resolve_engine_config(
                {"model": str(self.muse_model), "profile": "BALANCED", "reasoning_effort": "none", "reasoning_budget": 64},
                validate_paths=False,
            )

    def test_fix02_proxy_normalizes_reasoning_effort_none_off_and_budget_for_muse(self) -> None:
        captured_bodies: list[dict[str, Any]] = []
        backend_port = _free_port()
        api_port = _free_port()

        class MockLlamaHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    raw = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                captured_bodies.append(body)
                # Emulate Muse Jinja template strict check on chat_template_kwargs.reasoning_effort!
                ctk = body.get("chat_template_kwargs") or {}
                eff = ctk.get("reasoning_effort")
                if eff is not None and eff not in ("low", "medium", "high", "xhigh"):
                    err = json.dumps({"error": f"Unsupported reasoning_effort: {eff}"}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                out = json.dumps({
                    "id": "cmpl-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", backend_port), MockLlamaHandler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (upstream.shutdown(), upstream.server_close()))

        procs: list[FakeEngineProc] = []
        mgr = NineCoreEngineManager(
            backend_port=backend_port,
            api_port=api_port,
            logs_dir=self.tmp_path / "logs",
            autotune_db_path=self.tmp_path / "autotune.db",
            default_model=str(self.muse_model),
            default_dflash=str(self.draft_model),
            enable_gpu_poll=False,
            unload_settle_s=0.0,
            engine_exe_override=(self.fake_exe, True),
            popen_factory=lambda cmd, **kw: (procs.append(FakeEngineProc(cmd, startup_delay_s=0.01)) or procs[-1]),
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", api_port), make_handler(mgr))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), mgr.shutdown()))

        code, _ = _http_json(api_port, "POST", "/nine/load", {"model": str(self.muse_model), "profile": "BALANCED"})
        self.assertEqual(code, 200)

        # Case 1: top-level reasoning_effort="none"
        c1, _ = _http_json(
            api_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ping"}], "reasoning_effort": "none"},
        )
        # Case 2: top-level reasoning_effort="off"
        c2, _ = _http_json(
            api_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ping"}], "reasoning_effort": "off"},
        )
        # Case 3: chat_template_kwargs.reasoning_effort="none" (previously crashed Muse Jinja with 500!)
        c3, _ = _http_json(
            api_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ping"}], "chat_template_kwargs": {"reasoning_effort": "none"}},
        )
        # Case 4: separated strength ("medium" -> 32) and token budget (96)
        c4, _ = _http_json(
            api_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ping"}], "reasoning_effort": "medium", "reasoning_budget": 96},
        )

        self.assertEqual((c1, c2, c3, c4), (200, 200, 200, 200))
        self.assertEqual(len(captured_bodies), 4)
        for idx in (0, 1, 2):
            fwd = captured_bodies[idx]
            self.assertNotIn(fwd.get("reasoning_effort"), ("none", "off"))
            self.assertEqual((fwd.get("chat_template_kwargs") or {}).get("reasoning_effort"), "low")
            self.assertEqual(fwd.get("reasoning_budget_tokens"), 0)

        fwd4 = captured_bodies[3]
        self.assertEqual((fwd4.get("chat_template_kwargs") or {}).get("reasoning_effort"), "medium")
        self.assertEqual(fwd4.get("reasoning_budget_tokens"), 96)

    def test_fix02_thought_only_responses_fail_verify_quality_realworld_and_niah(self) -> None:
        # Thought-only payload containing EVERY golden answer inside reasoning_content while content == ""
        golden_thought = (
            "129. RTX 4070 Ti SUPERのメモリ帯域は広くDecode速度が向上します。これに対しRTX 3060は帯域が狭いため律速になります。\n"
            '{"engine": "NINE-Core", "gpus": 2, "vram_gb": 28}\n'
            "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
        )
        thought_only_resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": golden_thought,
                    },
                    "finish_reason": "length",
                }
            ]
        }

        # (a) verify_quality.msg_text MUST NOT substitute reasoning_content for empty content!
        self.assertEqual(msg_text(thought_only_resp), "")

        # (b) verify_quality.run_agentic_mock_tool_workflow with thought-only final turn MUST FAIL!
        turns_thought_only = [
            {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "set_kv_policy", "arguments": '{"global_kv":"q4_1","swa_kv":"f16"}'}}]}}]},
            {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "verify_kv_policy", "arguments": "{}"}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "Verified: global_kv is q4_1 and swa_kv is f16."}, "finish_reason": "length"}]},
        ]
        t_idx = [0]

        def _agentic_chat(_msgs: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
            cur = t_idx[0]
            t_idx[0] += 1
            return turns_thought_only[min(cur, len(turns_thought_only) - 1)]

        ag_res = run_agentic_mock_tool_workflow(_agentic_chat)
        self.assertFalse(ag_res["passed"], "Agentic workflow falsely passed a thought-only final turn!")

        # Spin up a mock OpenAI server serving ONLY thought-only responses (both stream and non-stream)
        mock_port = _free_port()
        niah_spec = build_staged_niah_prompt(configured_ctx=8192, seed=42)
        niah_exp = niah_spec["expected"]
        niah_golden_json = json.dumps({
            "early_key": niah_exp["early_key"],
            "mid_key": niah_exp["mid_key"],
            "late_key": niah_exp["late_key"],
            "latest_config_token": niah_exp["updated_val"],
        })

        class ThoughtOnlyServer(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                req_body = json.loads(self.rfile.read(cl).decode("utf-8"))
                user_txt = str((req_body.get("messages") or [{}])[-1].get("content", ""))
                thought_payload = niah_golden_json if "latest_config_token" in user_txt or niah_exp["early_key"] in user_txt else golden_thought

                if req_body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    ev1 = json.dumps({
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "reasoning_content": thought_payload}, "finish_reason": None}]
                    })
                    ev2 = json.dumps({
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                        "timings": {"prompt_n": 7744, "predicted_n": 160, "prompt_per_second": 1500.0, "predicted_per_second": 50.0},
                    })
                    self.wfile.write(f"data: {ev1}\n\ndata: {ev2}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    raw = json.dumps({
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "", "reasoning_content": thought_payload},
                            "finish_reason": "length",
                        }],
                        "timings": {"prompt_n": 7744, "predicted_n": 160},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", mock_port), ThoughtOnlyServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        base_url = f"http://127.0.0.1:{mock_port}"

        # (c) verify_quality.run_suite(..., quick=True) MUST fail every single check!
        suite_res = run_suite(base_url, quick=True)
        self.assertTrue(
            all(not c["passed"] for c in suite_res["checks"]),
            f"verify_quality.run_suite passed thought-only checks: {suite_res['checks']}",
        )

        # (d) bench_chat_realworld.run_chat_stream + evaluate_task_output MUST fail!
        st_res = run_chat_stream(base_url, "Write fib(n)", max_tokens=160)
        self.assertEqual(st_res["full_text"], "")
        self.assertTrue(st_res.get("reasoning_only"))
        ok_rw, meta_rw = evaluate_task_output(
            "python_code",
            st_res["full_text"],
            reasoning_only=bool(st_res.get("reasoning_only")),
        )
        self.assertFalse(ok_rw, "bench_chat_realworld passed a thought-only stream!")
        self.assertFalse(meta_rw.get("passed", True))

        # (e) bench_long_context_niah.run_staged_niah MUST fail thought-only response!
        niah_res = run_staged_niah(
            base_url=base_url,
            stages=[8192],
            seeds=[42],
            reload_via_nine_api=False,
            mem_fn=lambda: {"gpus": [{"index": 0, "dedicated_free_mib": 4096.0}], "wddm_shared_usage_total_mib": 0.0},
        )
        st0 = niah_res["stages"][0]
        self.assertFalse(st0["seed_runs"][0]["all_passed"], "NIAH passed a thought-only response!")
        self.assertTrue(st0["seed_runs"][0].get("reasoning_only"))
        self.assertEqual(st0["avg_accuracy"], 0.0)

    def test_fix02_live_muse_gguf_jinja_render_none_off_and_strength_vs_budget(self) -> None:
        """Verifies normalized payloads against Muse-Glimmer's actual GGUF Jinja chat template."""
        gguf_path = Path(DEFAULT_MODEL)
        py311 = embed_service.discover_py311_command()
        if not gguf_path.exists() or not py311:
            self.skipTest("Local Muse GGUF or py -3.11 not available on this host")

        # Read tokenizer.chat_template directly from GGUF KV header (zero VRAM / zero tensor read)
        sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        tmpl_src = ""
        with open(gguf_path, "rb") as fh:
            magic, _ver, _n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
            self.assertEqual(magic, b"GGUF")

            def _r_str() -> str:
                (ln,) = struct.unpack("<Q", fh.read(8))
                return fh.read(ln).decode("utf-8", errors="replace")

            def _skip_val(vtype: int) -> None:
                if vtype in sz_map:
                    fh.seek(sz_map[vtype], 1)
                elif vtype == 8:
                    (ln,) = struct.unpack("<Q", fh.read(8))
                    fh.seek(ln, 1)
                elif vtype == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    if et in sz_map:
                        fh.seek(sz_map[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            _skip_val(et)

            for _ in range(n_kv):
                key = _r_str()
                (vt,) = struct.unpack("<I", fh.read(4))
                if key == "tokenizer.chat_template" and vt == 8:
                    tmpl_src = _r_str()
                    break
                _skip_val(vt)

        self.assertGreater(len(tmpl_src), 5000)
        tmpl_file = self.tmp_path / "muse_gguf.jinja"
        tmpl_file.write_text(tmpl_src, encoding="utf-8")

        norm_none = normalize_chat_completion_payload(
            {"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "none"},
            is_glimmer=True,
        )
        norm_off = normalize_chat_completion_payload(
            {"messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"reasoning_effort": "off"}},
            is_glimmer=True,
        )
        norm_hi_128 = normalize_chat_completion_payload(
            {"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "high", "reasoning_budget": 128},
            is_glimmer=True,
        )
        self.assertEqual(norm_none["reasoning_budget_tokens"], 0)
        self.assertEqual(norm_off["reasoning_budget_tokens"], 0)
        self.assertEqual(norm_hi_128["reasoning_budget_tokens"], 128)

        probe_py = self.tmp_path / "jinja_probe.py"
        probe_py.write_text(
            textwrap.dedent(
                """\
                import json, pathlib, sys
                import jinja2, jinja2.ext, jinja2.nodes

                class GenerationExt(jinja2.ext.Extension):
                    tags = {"generation"}
                    def parse(self, parser):
                        lineno = next(parser.stream).lineno
                        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                        return jinja2.nodes.Scope(body).set_lineno(lineno)

                src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
                cases = json.loads(sys.argv[2])
                env = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, GenerationExt])
                env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
                tmpl = env.from_string(src)
                out = {}
                for name, kwargs in cases.items():
                    try:
                        rendered = tmpl.render(
                            messages=[{"role": "user", "content": "Hello"}],
                            bos_token="<|begin_of_text|>",
                            add_generation_prompt=True,
                            **kwargs,
                        )
                        out[name] = {"ok": True, "rendered": rendered}
                    except Exception as exc:
                        out[name] = {"ok": False, "error": str(exc)}
                print(json.dumps(out))
                """
            ),
            encoding="utf-8",
        )
        cases = {
            "raw_none_kwarg": {"reasoning_effort": "none"},
            "raw_off_kwarg": {"reasoning_effort": "off"},
            "upstream_erased_kwarg": {},
            "normalized_none": norm_none["chat_template_kwargs"],
            "normalized_off": norm_off["chat_template_kwargs"],
            "normalized_high_128": norm_hi_128["chat_template_kwargs"],
        }
        proc = subprocess.run(
            [*py311, str(probe_py), str(tmpl_file), json.dumps(cases)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0 and "No module named 'jinja2'" in proc.stderr:
            self.skipTest("jinja2 not installed in py -3.11")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout)

        # Raw none/off crash Muse Jinja; erased kwarg silently escalates to 512 ('xhigh')
        self.assertFalse(res["raw_none_kwarg"]["ok"])
        self.assertIn("Unsupported reasoning_effort: none", res["raw_none_kwarg"]["error"])
        self.assertFalse(res["raw_off_kwarg"]["ok"])
        self.assertIn("Unsupported reasoning_effort: off", res["raw_off_kwarg"]["error"])
        self.assertIn("Reasoning strength: 512.", res["upstream_erased_kwarg"]["rendered"])

        # Normalized none/off render cleanly with minimum strength 8 + generation prompt <|start|>assistant
        for k in ("normalized_none", "normalized_off"):
            self.assertTrue(res[k]["ok"])
            self.assertIn("Reasoning strength: 8.", res[k]["rendered"])
            self.assertNotIn("Reasoning strength: 512.", res[k]["rendered"])
            self.assertTrue(res[k]["rendered"].endswith("<|start|>assistant"))

        # Normalized high+128 renders strength 256 while budget remains independently 128
        self.assertTrue(res["normalized_high_128"]["ok"])
        self.assertIn("Reasoning strength: 256.", res["normalized_high_128"]["rendered"])

    def _start_muse_proxy_harness(self) -> tuple[int, list[dict[str, Any]]]:
        captured: list[dict[str, Any]] = []
        backend_port = _free_port()
        api_port = _free_port()

        class StrictMuseUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    raw = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                captured.append(body)
                ctk = body.get("chat_template_kwargs") or {}
                eff = ctk.get("reasoning_effort")
                top_eff = body.get("reasoning_effort")
                if eff is not None and eff not in ("low", "medium", "high", "xhigh"):
                    err = json.dumps({"error": f"Unsupported template reasoning_effort: {eff}"}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if top_eff is not None and top_eff not in ("low", "medium", "high", "xhigh"):
                    err = json.dumps({"error": f"Unnormalized top-level reasoning_effort for Muse: {top_eff}"}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    ev1 = json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]})
                    ev2 = json.dumps({
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "timings": {"prompt_n": 16, "predicted_n": 1, "prompt_per_second": 500.0, "predicted_per_second": 80.0},
                    })
                    self.wfile.write(f"data: {ev1}\n\ndata: {ev2}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    out = json.dumps({
                        "id": "cmpl-proxy",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 1, "total_tokens": 17},
                        "timings": {"prompt_n": 16, "predicted_n": 1},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", backend_port), StrictMuseUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (upstream.shutdown(), upstream.server_close()))

        procs: list[FakeEngineProc] = []
        mgr = NineCoreEngineManager(
            backend_port=backend_port,
            api_port=api_port,
            logs_dir=self.tmp_path / f"logs_{api_port}",
            autotune_db_path=self.tmp_path / f"autotune_{api_port}.db",
            default_model=str(self.muse_model),
            default_dflash=str(self.draft_model),
            enable_gpu_poll=False,
            unload_settle_s=0.0,
            engine_exe_override=(self.fake_exe, True),
            popen_factory=lambda cmd, **kw: (procs.append(FakeEngineProc(cmd, startup_delay_s=0.01)) or procs[-1]),
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", api_port), make_handler(mgr))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), mgr.shutdown()))

        code, _ = _http_json(api_port, "POST", "/nine/load", {"model": str(self.muse_model), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        return api_port, captured

    def test_fix02b_benchmarks_through_real_nine_server_proxy_boundary_none_off_and_budgets(self) -> None:
        """FIX-02B: verify_quality and bench_chat_realworld calls must pass cleanly through nine_server proxy."""
        api_port, captured = self._start_muse_proxy_harness()
        base_url = f"http://127.0.0.1:{api_port}"

        # 1. verify_quality.chat (non-streaming) through nine_server proxy
        r_vq_none, _ = vq_chat(base_url, "ping", reasoning_effort="none")
        r_vq_off, _ = vq_chat(base_url, "ping", reasoning_effort="off")
        r_vq_hi96, _ = vq_chat(base_url, "ping", reasoning_effort="high", reasoning_budget=96)
        r_vq_none0, _ = vq_chat(base_url, "ping", reasoning_effort="none", reasoning_budget=0)
        self.assertEqual(msg_text(r_vq_none), "OK")
        self.assertEqual(msg_text(r_vq_off), "OK")
        self.assertEqual(msg_text(r_vq_hi96), "OK")
        self.assertEqual(msg_text(r_vq_none0), "OK")

        # 2. bench_chat_realworld.run_chat_stream (SSE) through nine_server proxy
        r_rw_none = run_chat_stream(base_url, "ping", reasoning_effort="none")
        r_rw_off = run_chat_stream(base_url, "ping", reasoning_effort="off")
        r_rw_med64 = run_chat_stream(base_url, "ping", reasoning_effort="medium", reasoning_budget=64)
        self.assertEqual(r_rw_none["full_text"], "OK")
        self.assertEqual(r_rw_off["full_text"], "OK")
        self.assertEqual(r_rw_med64["full_text"], "OK")

        self.assertEqual(len(captured), 7)
        # none / off calls (indices 0, 1, 3, 4, 5)
        for idx in (0, 1, 3, 4, 5):
            fwd = captured[idx]
            self.assertEqual((fwd.get("chat_template_kwargs") or {}).get("reasoning_effort"), "low")
            self.assertEqual(fwd.get("reasoning_budget_tokens"), 0)
            self.assertNotIn("reasoning_budget", fwd)
            self.assertNotIn("thinking_budget_tokens", fwd)
        # high + 96 (index 2)
        self.assertEqual((captured[2].get("chat_template_kwargs") or {}).get("reasoning_effort"), "high")
        self.assertEqual(captured[2].get("reasoning_budget_tokens"), 96)
        # medium + 64 (index 6)
        self.assertEqual((captured[6].get("chat_template_kwargs") or {}).get("reasoning_effort"), "medium")
        self.assertEqual(captured[6].get("reasoning_budget_tokens"), 64)

    def test_fix02b_proxy_boundary_combinations_of_none_off_budgets_and_alias_fields(self) -> None:
        """FIX-02B: Full matrix of none/off, budget values, and alias fields through POST /v1/chat/completions."""
        api_port, captured = self._start_muse_proxy_harness()
        msgs = [{"role": "user", "content": "matrix probe"}]

        valid_cases: list[tuple[dict[str, Any], str | None, int | None]] = [
            ({"messages": msgs, "reasoning_effort": "none", "reasoning_budget": 0}, "low", 0),
            ({"messages": msgs, "reasoning_effort": "off", "thinking_budget_tokens": 0}, "low", 0),
            ({"messages": msgs, "reasoning_effort": "none", "thinking_budget_tokens": -1}, "low", 0),
            ({"messages": msgs, "chat_template_kwargs": {"reasoning_effort": "off"}, "reasoning_budget": 0}, "low", 0),
            ({"messages": msgs, "thinking_budget_tokens": 48}, None, 48),
            ({"messages": msgs, "reasoning_effort": "high", "thinking_budget_tokens": 128}, "high", 128),
            (
                {
                    "messages": msgs,
                    "reasoning_effort": "low",
                    "reasoning_budget": 32,
                    "reasoning_budget_tokens": 32,
                    "thinking_budget_tokens": 32,
                },
                "low",
                32,
            ),
            ({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, "low", 0),
            ({"messages": msgs, "enable_thinking": False}, "low", 0),
        ]

        for req_body, exp_ctk_eff, exp_budget in valid_cases:
            before_n = len(captured)
            code, resp = _http_json(api_port, "POST", "/v1/chat/completions", req_body)
            self.assertEqual(code, 200, f"Expected 200 for {req_body}, got {code}: {resp}")
            self.assertEqual(len(captured), before_n + 1)
            fwd = captured[-1]
            # Canonicalization MUST strip non-canonical budget aliases so upstream receives one unambiguous field
            self.assertNotIn("reasoning_budget", fwd, f"Alias 'reasoning_budget' leaked in {fwd}")
            self.assertNotIn("thinking_budget_tokens", fwd, f"Alias 'thinking_budget_tokens' leaked in {fwd}")
            self.assertEqual((fwd.get("chat_template_kwargs") or {}).get("reasoning_effort"), exp_ctk_eff)
            self.assertEqual(fwd.get("reasoning_budget_tokens"), exp_budget)

        # Contradictory combinations MUST be rejected with HTTP 400 and NEVER forwarded upstream
        invalid_cases: list[dict[str, Any]] = [
            {"messages": msgs, "reasoning_effort": "none", "thinking_budget_tokens": 64},
            {"messages": msgs, "reasoning_effort": "off", "reasoning_budget": 16},
            {"messages": msgs, "reasoning_budget": 32, "thinking_budget_tokens": 64},
            {"messages": msgs, "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}},
            {"messages": msgs, "enable_thinking": False, "reasoning_effort": "high"},
            {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_budget": 64},
            {"messages": msgs, "enable_thinking": True, "reasoning_effort": "none"},
        ]
        count_before_invalid = len(captured)
        for bad_body in invalid_cases:
            code, err = _http_json(api_port, "POST", "/v1/chat/completions", bad_body)
            self.assertEqual(code, 400, f"Expected HTTP 400 for contradictory {bad_body}, got {code}: {err}")
        self.assertEqual(len(captured), count_before_invalid, "Invalid payload was leaked to upstream!")


class TestFix03ShutdownRaceAndOrphanPrevention(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.model_a = self.tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.model_b = self.tmp_path / "Custom-Model-B-Q4_K.gguf"
        self.draft_ok = self.tmp_path / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.fake_exe = self.tmp_path / "fake-llama-server.exe"
        for f in (self.model_a, self.model_b, self.draft_ok, self.fake_exe):
            f.write_bytes(b"GGUF_FAKE")

        FakeEngineProc.live_count = 0
        self.spawned_procs: list[FakeEngineProc] = []
        self.startup_delay_by_model: dict[str, float] = {}
        self.fail_code_by_model: dict[str, int] = {}

        def popen_factory(cmd: list[str], **kwargs: Any) -> FakeEngineProc:
            m_path = cmd[cmd.index("-m") + 1] if "-m" in cmd else ""
            delay = self.startup_delay_by_model.get(m_path, 0.02)
            fail_code = self.fail_code_by_model.get(m_path)
            p = FakeEngineProc(cmd, startup_delay_s=delay, fail_code=fail_code)
            self.spawned_procs.append(p)
            return p

        def health_probe(port: int, timeout_s: float) -> bool:
            if not self.spawned_procs:
                return False
            return self.spawned_procs[-1].is_healthy()

        self.backend_port = _free_port()
        self.api_port = _free_port()
        self.mgr = NineCoreEngineManager(
            backend_port=self.backend_port,
            api_port=self.api_port,
            logs_dir=self.tmp_path / "logs",
            autotune_db_path=self.tmp_path / "autotune.db",
            default_model=str(self.model_a),
            default_dflash=str(self.draft_ok),
            enable_gpu_poll=False,
            unload_settle_s=0.0,
            load_timeout_s=5.0,
            default_drain_timeout_s=3.0,
            engine_exe_override=(self.fake_exe, True),
            popen_factory=popen_factory,
            health_probe=health_probe,
            autotune_cmd_builder=lambda _ctx: [sys.executable, "-c", "import time; time.sleep(10.0)"],
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.api_port), make_handler(self.mgr))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.mgr.shutdown()
        for p in self.spawned_procs:
            p.kill()
        self.tmp.cleanup()

    def test_fix03_shutdown_during_async_load_prevents_post_shutdown_engine_spawn(self) -> None:
        self.startup_delay_by_model[str(self.model_a)] = 0.55
        code, res = _http_json(
            self.api_port,
            "POST",
            "/nine/load",
            {"model": str(self.model_a), "profile": "BALANCED", "async": True},
        )
        self.assertEqual(code, 202)
        self.assertEqual(res["status"], "loading")

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(self.spawned_procs) == 0:
            time.sleep(0.02)
        self.assertEqual(len(self.spawned_procs), 1)

        # Shutdown while _spawn_and_wait_ready is polling /health
        self.mgr.shutdown()
        time.sleep(0.70)

        self.assertEqual(
            FakeEngineProc.live_count,
            0,
            "Orphaned engine process survived or respawned after shutdown() raced with load_async!",
        )
        self.assertIsNone(self.mgr.proc)
        self.assertNotEqual(self.mgr.get_status()["state"], "ready")

    def test_fix03_shutdown_during_autotune_prevents_finally_restore_respawn(self) -> None:
        code, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)

        c_at, _ = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "BALANCED"})
        self.assertEqual(c_at, 202)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self.mgr._state_lock:
                at_proc = self.mgr._autotune_proc
            if at_proc is not None and at_proc.poll() is None:
                break
            time.sleep(0.03)
        self.assertIsNotNone(at_proc)

        spawns_before_shutdown = len(self.spawned_procs)
        self.mgr.shutdown()
        time.sleep(0.35)

        self.assertIsNotNone(at_proc.poll(), "Autotune subprocess was not terminated by shutdown()!")
        self.assertEqual(
            len(self.spawned_procs),
            spawns_before_shutdown,
            "Autotune finally-block respawned llama-server AFTER shutdown()!",
        )
        self.assertEqual(FakeEngineProc.live_count, 0)
        self.assertIsNone(self.mgr.proc)
        self.assertNotEqual(self.mgr.get_status()["state"], "ready")

    def test_fix03_operations_rejected_during_and_after_shutdown_with_zero_spawns(self) -> None:
        code, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        spawns_initial = len(self.spawned_procs)

        # Hold 1 in-flight inference so a concurrent load blocks inside _wait_for_inflight_drain
        ok, _, _ = self.mgr.try_begin_inference()
        self.assertTrue(ok)

        drain_load_out: dict[str, Any] = {}

        def _draining_load() -> None:
            c, r = _http_json(
                self.api_port,
                "POST",
                "/nine/load",
                {"model": str(self.model_b), "profile": "CODING", "drain_timeout_s": 8.0},
            )
            drain_load_out["code"] = c
            drain_load_out["body"] = r

        th_load = threading.Thread(target=_draining_load, daemon=True)
        th_load.start()
        time.sleep(0.12)

        t0 = time.perf_counter()
        self.mgr.shutdown()
        th_load.join(timeout=1.5)
        wake_elapsed_s = time.perf_counter() - t0
        self.mgr.end_inference()

        self.assertFalse(th_load.is_alive(), "Draining load did not abort promptly when shutdown() ran!")
        self.assertLess(wake_elapsed_s, 1.5)
        self.assertIn(drain_load_out.get("code"), (409, 503))
        self.assertEqual(len(self.spawned_procs), spawns_initial)

        # Post-shutdown operations MUST be rejected and NEVER spawn new processes!
        ok_inf, inf_code, _ = self.mgr.try_begin_inference()
        self.assertFalse(ok_inf)
        self.assertEqual(inf_code, 503)

        c_load, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        c_unload, _ = _http_json(self.api_port, "POST", "/nine/unload", {})
        c_tune, _ = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "BALANCED"})
        c_emb, _ = _http_json(self.api_port, "POST", "/nine/embeddings", {"input": ["after shutdown"]})
        self.assertIn(c_load, (409, 503))
        self.assertIn(c_unload, (409, 503))
        self.assertIn(c_tune, (409, 503))
        self.assertEqual(c_emb, 503)
        self.assertEqual(len(self.spawned_procs), spawns_initial)
        self.assertEqual(FakeEngineProc.live_count, 0)
        self.assertIsNone(self.mgr.embed_worker._proc)

    def test_fix03_shutdown_during_failed_load_rollback_prevents_rollback_respawn(self) -> None:
        code, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)

        # Configure model_b to fail after 0.12s, and rollback to model_a to take 0.50s
        self.startup_delay_by_model[str(self.model_b)] = 0.12
        self.fail_code_by_model[str(self.model_b)] = 1
        self.startup_delay_by_model[str(self.model_a)] = 0.50

        c_async, _ = _http_json(
            self.api_port,
            "POST",
            "/nine/load",
            {"model": str(self.model_b), "profile": "CODING", "async": True},
        )
        self.assertEqual(c_async, 202)

        # Wait until model_b failed and rollback spawn of model_a (3rd spawn overall) has begun
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(self.spawned_procs) < 3:
            time.sleep(0.02)
        self.assertGreaterEqual(len(self.spawned_procs), 2)

        self.mgr.shutdown()
        time.sleep(0.65)

        self.assertEqual(FakeEngineProc.live_count, 0)
        self.assertIsNone(self.mgr.proc)
        self.assertNotEqual(self.mgr.get_status()["state"], "ready")

    def test_fix03_http_shutdown_endpoint_immediately_fences_concurrent_requests(self) -> None:
        code, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        spawns_before = len(self.spawned_procs)

        c_sd, r_sd = _http_json(self.api_port, "POST", "/nine/shutdown", {"kill_engine": True})
        self.assertEqual(c_sd, 200)
        self.assertEqual(r_sd["status"], "shutting_down")

        # Immediately (within the 0.18s flush window) attempt inference, load, autotune, and quality
        c_chat, _ = _http_json(
            self.api_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        c_load, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_b), "profile": "CODING"})
        c_tune, _ = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "BALANCED"})
        c_qual, _ = _http_json(self.api_port, "POST", "/nine/quality", {"quick": True})

        self.assertEqual(c_chat, 503)
        self.assertIn(c_load, (409, 503))
        self.assertIn(c_tune, (409, 503))
        self.assertEqual(c_qual, 503)

        time.sleep(0.35)
        self.assertEqual(len(self.spawned_procs), spawns_before)
        self.assertEqual(FakeEngineProc.live_count, 0)
        self.assertIsNone(self.mgr.proc)


if __name__ == "__main__":
    unittest.main(verbosity=2)

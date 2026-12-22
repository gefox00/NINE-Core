#!/usr/bin/env python3
"""
NINE-Core §1 (Engine Lifecycle & State Protection) & §2 (Unbuffered SSE Proxy & Metrics) Tests

All tests run in complete isolation using:
  - Ephemeral loopback ports (port=0)
  - Temporary files & temp logs/DB directories
  - Deterministic fake engine subprocesses / mock HTTP upstreams
  - Zero interference with any running NINE-Core server or GPU VRAM
"""

from __future__ import annotations

import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SERVER_DIR = SRC_DIR / "server"
for p in (str(SRC_DIR), str(SERVER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nine_server import (  # noqa: E402
    NineCoreEngineManager,
    make_handler,
)
from sse_proxy import (  # noqa: E402
    IncrementalSSEMetricsParser,
    iter_unbuffered_http_chunks,
)

FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
INTEROP_BIN = FIXTURES_DIR / "sse_interop_stream.bin"
INTEROP_EXPECTED = FIXTURES_DIR / "sse_interop_stream.expected.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(port: int, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    conn.request(method, path, body=raw, headers=headers)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", errors="replace")
    status = resp.status
    conn.close()
    return status, json.loads(data) if data.strip() else {}


def build_interop_fixture_bytes() -> tuple[bytes, dict[str, Any]]:
    """Canonical SSE byte stream shared with NINE-Agent interop verification."""
    # Deliberately mixes CRLF and LF, comments, role-only delta, multi-byte UTF-8 (JP + 4-byte emoji),
    # multi-line `data:` event, split tool_calls, malformed JSON event, timings, and [DONE].
    ev_comment = b": keepalive comment before events\r\n\r\n"
    ev_role_only = (
        b'data: {"id":"cmpl-interop","object":"chat.completion.chunk","choices":[{"index":0,'
        b'"delta":{"role":"assistant","content":""},"finish_reason":null}]}\r\n\r\n'
    )
    ev_reasoning = (
        'data: {"id":"cmpl-interop","choices":[{"index":0,'
        '"delta":{"reasoning_content":"思考中…日本語テスト"},"finish_reason":null}]}\n\n'
    ).encode("utf-8")
    # Multi-line data: event (WHATWG SSE joins consecutive data: lines with '\n')
    ev_content_multiline = (
        'event: message\r\n'
        'data: {"id":"cmpl-interop","choices":[{"index":0,\r\n'
        'data: "delta":{"content":"こんにちは🦊🚀世界"},"finish_reason":null}]}\r\n\r\n'
    ).encode("utf-8")
    ev_tool_1 = (
        'data: {"id":"cmpl-interop","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
        '"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n'
    ).encode("utf-8")
    ev_tool_2 = (
        'data: {"id":"cmpl-interop","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
        '"function":{"arguments":"\\"日本語.txt\\"}"}}]}}]}\r\n\r\n'
    ).encode("utf-8")
    ev_malformed = b"data: {malformed_json_must_not_abort_stream\n\n"
    ev_timings = (
        'data: {"id":"cmpl-interop","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],'
        '"timings":{"prompt_n":128,"predicted_n":42,"prompt_per_second":1450.5,'
        '"predicted_per_second":51.25,"draft_n":30,"draft_n_accepted":21}}\n\n'
    ).encode("utf-8")
    ev_done = b"data: [DONE]\r\n\r\n"

    raw = (
        ev_comment
        + ev_role_only
        + ev_reasoning
        + ev_content_multiline
        + ev_tool_1
        + ev_tool_2
        + ev_malformed
        + ev_timings
        + ev_done
    )
    expected = {
        "total_bytes": len(raw),
        "events_dispatched": 8,  # role_only, reasoning, content, tool1, tool2, malformed, timings, [DONE]
        "done_seen": True,
        "parse_errors": 1,
        "timings_present": True,
        "prompt_n": 128,
        "predicted_n": 42,
        "prefill_tps": 1450.5,
        "decode_tps": 51.25,
        "draft_n": 30,
        "draft_n_accepted": 21,
        "draft_acceptance_rate": 0.7,
        "expected_reasoning_text": "思考中…日本語テスト",
        "expected_content_text": "こんにちは🦊🚀世界",
        "expected_tool_name": "read_file",
        "expected_tool_arguments": '{"path":"日本語.txt"}',
    }
    return raw, expected


class FakeProc:
    """Deterministic fake engine process tracking live concurrency (ensuring no double VRAM load)."""

    live_count = 0
    max_live_count = 0
    _pid_seq = 50000
    _lock = threading.Lock()

    def __init__(self, cmd: list[str], *, startup_delay_s: float = 0.05, fail_exit_code: int | None = None) -> None:
        with FakeProc._lock:
            FakeProc._pid_seq += 1
            self.pid = FakeProc._pid_seq
            FakeProc.live_count += 1
            if FakeProc.live_count > FakeProc.max_live_count:
                FakeProc.max_live_count = FakeProc.live_count
        self.cmd = list(cmd)
        self.ready_at = time.monotonic() + startup_delay_s
        self.fail_exit_code = fail_exit_code
        self.returncode: int | None = None
        self._terminated = False
        if fail_exit_code is not None and startup_delay_s <= 0.0:
            self._finish(fail_exit_code)

    def _finish(self, code: int) -> None:
        with FakeProc._lock:
            if self.returncode is None:
                self.returncode = code
                FakeProc.live_count = max(0, FakeProc.live_count - 1)

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        if self.fail_exit_code is not None and time.monotonic() >= self.ready_at:
            self._finish(self.fail_exit_code)
            return self.returncode
        return None

    def is_healthy(self) -> bool:
        return self.poll() is None and time.monotonic() >= self.ready_at

    def terminate(self) -> None:
        self._terminated = True
        self._finish(0)

    def kill(self) -> None:
        self._terminated = True
        self._finish(-9)

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self._finish(0)
        return self.returncode


class TestLifecycleAndProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.model_default = self.tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.model_a = self.tmp_path / "Custom-Model-A-Q4_K.gguf"
        self.model_b = self.tmp_path / "Custom-Model-B-Q4_K.gguf"
        self.draft_ok = self.tmp_path / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        for f in (self.model_default, self.model_a, self.model_b, self.draft_ok):
            f.write_bytes(b"GGUF_FAKE")

        FakeProc.live_count = 0
        FakeProc.max_live_count = 0
        self.spawned_procs: list[FakeProc] = []
        self.fail_models: set[str] = set()
        self.startup_delay_by_model: dict[str, float] = {}
        self.fail_next_spawns: list[int | None] = []

        def popen_factory(cmd: list[str], **kwargs: Any) -> FakeProc:
            m_path = cmd[cmd.index("-m") + 1] if "-m" in cmd else ""
            delay = self.startup_delay_by_model.get(m_path, 0.02)
            fail_code = self.fail_next_spawns.pop(0) if self.fail_next_spawns else (1 if m_path in self.fail_models else None)
            p = FakeProc(cmd, startup_delay_s=delay, fail_exit_code=fail_code)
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
            prefer_patched=True,
            api_port=self.api_port,
            logs_dir=self.tmp_path / "logs",
            autotune_db_path=self.tmp_path / "autotune.db",
            default_model=str(self.model_default),
            default_dflash=str(self.draft_ok),
            default_mmproj=str(self.tmp_path / "missing_mmproj.gguf"),
            enable_gpu_poll=False,
            unload_settle_s=0.0,
            load_timeout_s=5.0,
            default_drain_timeout_s=2.0,
            engine_exe_override=(self.tmp_path / "fake-llama-server.exe", True),
            popen_factory=popen_factory,
            health_probe=health_probe,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.api_port), make_handler(self.mgr))
        self.server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.server_thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.mgr.shutdown()
        self.tmp.cleanup()

    def test_invalid_requests_return_4xx_with_zero_stops(self) -> None:
        # Load Model A cleanly first
        code, st = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        self.assertEqual(st["state"], "ready")
        orig_pid = st["active_config"]["pid"]
        self.assertEqual(self.mgr.stop_count, 0)

        invalid_payloads = [
            {"profile": "NON_EXISTENT_PROFILE"},
            {"profile": ""},
            {"profile": 123},
            {"ctx": "8192"},
            {"ctx": 100},
            {"use_dflash": "true"},
            {"batch": 128, "ubatch": 512},
            {"split_mode": "invalid_mode"},
            {"tensor_split": "-10,50"},
            {"kv_global": "q2_k_bogus"},
            {"model": str(self.tmp_path / "does_not_exist.gguf")},
            {"draft_model": str(self.tmp_path / "missing_draft.gguf")},
            {"mmproj": str(self.tmp_path / "missing_mmproj.gguf")},
            {"drain_timeout_s": "not_a_number"},
            {"async": "yes"},
        ]
        for payload in invalid_payloads:
            c, err = _http_json(self.api_port, "POST", "/nine/load", payload)
            self.assertIn(c, (400, 404, 422), f"Expected 4xx for {payload}, got {c}: {err}")
            self.assertEqual(self.mgr.stop_count, 0, f"Engine was stopped on invalid payload {payload}!")

        _, cur = _http_json(self.api_port, "GET", "/nine/status")
        self.assertEqual(cur["state"], "ready")
        self.assertEqual(cur["active_config"]["pid"], orig_pid)
        self.assertEqual(cur["active_config"]["model"], str(self.model_a))

    def test_profile_only_post_preserves_active_model_and_priority(self) -> None:
        # Cold start without model -> uses default_initial
        code, st0 = _http_json(self.api_port, "POST", "/nine/load", {"profile": "BALANCED"})
        self.assertEqual(code, 200)
        self.assertEqual(st0["active_config"]["model"], str(self.model_default))
        self.assertEqual(st0["active_config"]["model_source"], "default_initial")

        # Explicitly load Custom Model A
        code, st1 = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        self.assertEqual(st1["active_config"]["model"], str(self.model_a))
        self.assertEqual(st1["active_config"]["model_source"], "explicit")
        # Non-Glimmer guard disabled DFlash transparently
        self.assertFalse(st1["active_config"]["use_dflash"])
        self.assertTrue(any("dflash_model_mismatch" in a["reason"] for a in st1["active_config"]["adjustments"]))

        # Agent-style profile-only POST (omitting model) -> MUST preserve Model A!
        code, st2 = _http_json(self.api_port, "POST", "/nine/load", {"profile": "LONG_CONTEXT"})
        self.assertEqual(code, 200)
        self.assertEqual(st2["active_config"]["model"], str(self.model_a))
        self.assertEqual(st2["active_config"]["model_source"], "preserved_active")
        self.assertEqual(st2["active_config"]["profile"], "LONG_CONTEXT")
        self.assertEqual(st2["active_config"]["ctx"], 131072)

        # Explicit ctx overrides profile preset while still preserving Model A
        code, st3 = _http_json(self.api_port, "POST", "/nine/load", {"profile": "CODING", "ctx": 65536})
        self.assertEqual(code, 200)
        self.assertEqual(st3["active_config"]["model"], str(self.model_a))
        self.assertEqual(st3["active_config"]["ctx"], 65536)

    def test_identical_effective_config_is_noop_zero_stops(self) -> None:
        code, st1 = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_default), "profile": "BALANCED"})
        self.assertEqual(code, 200)
        pid1 = st1["active_config"]["pid"]
        starts_before = self.mgr.start_count
        stops_before = self.mgr.stop_count

        # Exact same effective request (sync & async) -> zero restart, zero KV invalidation
        code2, st2 = _http_json(self.api_port, "POST", "/nine/load", {"profile": "BALANCED"})
        self.assertEqual(code2, 200)
        self.assertFalse(st2["restarted"])
        self.assertFalse(st2["kv_cache_invalidated"])
        self.assertEqual(st2["active_config"]["pid"], pid1)
        self.assertEqual(self.mgr.start_count, starts_before)
        self.assertEqual(self.mgr.stop_count, stops_before)

        code3, st3 = _http_json(self.api_port, "POST", "/nine/load", {"profile": "BALANCED", "async": True})
        self.assertEqual(code3, 200)
        self.assertFalse(st3["restarted"])
        self.assertEqual(self.mgr.stop_count, stops_before)

    def test_concurrent_jobs_max_one_and_status_unblocked_during_load(self) -> None:
        self.startup_delay_by_model[str(self.model_a)] = 0.8
        code, res = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED", "async": True})
        self.assertEqual(code, 202)
        self.assertEqual(res["status"], "loading")

        # Status MUST NOT block waiting on the 0.8s load!
        t0 = time.perf_counter()
        sc, st = _http_json(self.api_port, "GET", "/nine/status")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(sc, 200)
        self.assertLess(elapsed_ms, 250.0, f"/nine/status stalled for {elapsed_ms:.1f}ms during load!")
        self.assertIsNotNone(st["active_job"])
        self.assertEqual(st["active_job"]["kind"], "load_async")

        # Concurrent load, unload, and autotune MUST all get HTTP 409!
        c1, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_b), "profile": "CODING"})
        c2, _ = _http_json(self.api_port, "POST", "/nine/unload", {})
        c3, _ = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "BALANCED"})
        self.assertEqual(c1, 409)
        self.assertEqual(c2, 409)
        self.assertEqual(c3, 409)

        # Wait until background load finishes cleanly
        for _ in range(40):
            _, st = _http_json(self.api_port, "GET", "/nine/status")
            if st["state"] == "ready" and st["active_job"] is None:
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["active_config"]["model"], str(self.model_a))

    def test_inflight_inference_drain_and_503_during_switch(self) -> None:
        code, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)

        # Simulate an active in-flight inference request
        ok, status_c, _ = self.mgr.try_begin_inference()
        self.assertTrue(ok)
        self.assertEqual(status_c, 200)

        # fail_if_busy=True immediately returns 409 without stopping Model A
        c_busy, err_busy = _http_json(
            self.api_port,
            "POST",
            "/nine/load",
            {"model": str(self.model_b), "profile": "CODING", "fail_if_busy": True},
        )
        self.assertEqual(c_busy, 409)
        self.assertEqual(err_busy["inflight_requests"], 1)
        self.assertEqual(self.mgr.stop_count, 0)

        # Start a draining load in a background thread
        switch_res: dict[str, Any] = {}

        def _do_switch() -> None:
            c, r = _http_json(
                self.api_port,
                "POST",
                "/nine/load",
                {"model": str(self.model_b), "profile": "CODING", "drain_timeout_s": 5.0},
            )
            switch_res["code"] = c
            switch_res["body"] = r

        t = threading.Thread(target=_do_switch, daemon=True)
        t.start()
        time.sleep(0.15)

        # While draining, Model A MUST NOT be stopped yet, and NEW inference MUST be rejected with 503!
        self.assertEqual(self.mgr.stop_count, 0)
        ok_new, code_new, _ = self.mgr.try_begin_inference()
        self.assertFalse(ok_new)
        self.assertEqual(code_new, 503)

        # Finish in-flight inference -> switch completes cleanly
        self.mgr.end_inference()
        t.join(timeout=5.0)
        self.assertEqual(switch_res["code"], 200)
        self.assertTrue(switch_res["body"]["restarted"])
        self.assertTrue(switch_res["body"]["kv_cache_invalidated"])
        self.assertEqual(switch_res["body"]["active_config"]["model"], str(self.model_b))

    def test_load_failure_rollback_no_double_vram_and_double_failure_guidance(self) -> None:
        code, st1 = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(code, 200)

        # Make Model B fail on startup -> must stop Model A first (max_live_count == 1) and roll back to Model A!
        self.fail_models.add(str(self.model_b))
        c_fail, body_fail = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_b), "profile": "CODING"})
        self.assertEqual(c_fail, 500)
        self.assertEqual(FakeProc.max_live_count, 1, "NEVER double-load two engines into VRAM simultaneously!")
        self.assertTrue(body_fail["rollback"]["attempted"])
        self.assertTrue(body_fail["rollback"]["succeeded"])

        _, st_after = _http_json(self.api_port, "GET", "/nine/status")
        self.assertEqual(st_after["state"], "ready")
        self.assertEqual(st_after["active_config"]["model"], str(self.model_a))
        self.assertTrue(st_after["kv_cache_invalidated"])

        # Now make BOTH the new load AND the rollback fail -> state=="error" with actionable recovery_steps
        self.fail_next_spawns = [1, 1]
        c_fail2, body_fail2 = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_default), "profile": "CODING"})
        self.assertEqual(c_fail2, 500)
        self.assertTrue(body_fail2["rollback"]["attempted"])
        self.assertFalse(body_fail2["rollback"]["succeeded"])
        self.assertTrue(len(body_fail2["rollback"]["recovery_steps"]) >= 1)
        _, st_err = _http_json(self.api_port, "GET", "/nine/status")
        self.assertEqual(st_err["state"], "error")

    def test_autotune_restores_prior_state_and_cleans_up_timeout(self) -> None:
        # Case A: Prior state = unloaded, autotune fails -> MUST stay unloaded
        self.mgr._autotune_cmd_builder = lambda info: [sys.executable, "-c", "import sys; print('fail'); sys.exit(2)"]
        c, res = _http_json(self.api_port, "POST", "/nine/autotune", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(c, 202)
        self.assertFalse(res["apply_winner"])  # default OFF
        for _ in range(40):
            _, st = _http_json(self.api_port, "GET", "/nine/status")
            if not st["autotune_running"] and st["active_job"] is None:
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "unloaded")
        self.assertEqual(self.mgr.autotune_last_result["status"], "error")
        self.assertEqual(self.mgr.autotune_last_result["restore"]["prior_state"], "unloaded")

        # Case B: Prior state = ready (Model A), autotune succeeds -> MUST restore Model A
        c, _ = _http_json(self.api_port, "POST", "/nine/load", {"model": str(self.model_a), "profile": "BALANCED"})
        self.assertEqual(c, 200)
        self.mgr._autotune_cmd_builder = lambda info: [sys.executable, "-c", "print('autotune ok')"]
        c, res = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "CODING"})
        self.assertEqual(c, 202)
        for _ in range(50):
            _, st = _http_json(self.api_port, "GET", "/nine/status")
            if not st["autotune_running"] and st["active_job"] is None:
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["active_config"]["model"], str(self.model_a))
        self.assertEqual(self.mgr.autotune_last_result["status"], "ok")
        self.assertTrue(self.mgr.autotune_last_result["restore"]["restored"])

        # Case C: Prior state = ready (Model A), autotune hangs -> timeout kills child & restores Model A
        pid_file = self.tmp_path / "hang_pid.txt"
        hang_code = f"import os, time; open(r'{pid_file}', 'w').write(str(os.getpid())); time.sleep(30)"
        self.mgr._autotune_cmd_builder = lambda info: [sys.executable, "-c", hang_code]
        c, res = _http_json(self.api_port, "POST", "/nine/autotune", {"profile": "CODING", "timeout_s": 0.4})
        self.assertEqual(c, 202)
        for _ in range(80):
            _, st = _http_json(self.api_port, "GET", "/nine/status")
            if not st["autotune_running"] and st["active_job"] is None:
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["active_config"]["model"], str(self.model_a))
        self.assertEqual(self.mgr.autotune_last_result["status"], "timeout")
        self.assertTrue(self.mgr.autotune_last_result["restore"]["restored"])
        self.assertIsNone(self.mgr._autotune_proc)


class TestUnbufferedSSEAndMetrics(unittest.TestCase):
    def test_fixture_file_matches_canonical_and_all_byte_boundaries(self) -> None:
        raw, expected = build_interop_fixture_bytes()
        # Ensure fixture on disk stays exact for NINE-Agent cross-repo interop
        FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
        INTEROP_BIN.write_bytes(raw)
        INTEROP_EXPECTED.write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 1. Every single 2-part byte boundary split + 1-byte-at-a-time split
        split_patterns: list[list[bytes]] = [[bytes([b]) for b in raw]]
        for idx in range(1, len(raw)):
            split_patterns.append([raw[:idx], raw[idx:]])
        # Also 3-byte chunks (splits every UTF-8 Japanese char & 4-byte emoji!)
        split_patterns.append([raw[i:i + 3] for i in range(0, len(raw), 3)])

        for chunks in split_patterns:
            t = [0.0]

            def fake_clock() -> float:
                t[0] += 0.001
                return t[0]

            parser = IncrementalSSEMetricsParser(t0=0.0, clock=fake_clock)
            reconstructed = bytearray()
            for ch in chunks:
                reconstructed.extend(ch)
                parser.feed(ch)
            parser.finish()

            self.assertEqual(bytes(reconstructed), raw)
            m = parser.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
            self.assertEqual(m["total_bytes_forwarded"], expected["total_bytes"])
            self.assertEqual(m["events_dispatched"], expected["events_dispatched"])
            self.assertTrue(m["done_seen"])
            self.assertEqual(m["parse_errors"], expected["parse_errors"])
            self.assertTrue(m["timings_present"])
            self.assertEqual(m["prompt_n"], expected["prompt_n"])
            self.assertEqual(m["predicted_n"], expected["predicted_n"])
            self.assertEqual(m["prefill_tps"], expected["prefill_tps"])
            self.assertEqual(m["decode_tps"], expected["decode_tps"])
            self.assertEqual(m["draft_n"], expected["draft_n"])
            self.assertEqual(m["draft_n_accepted"], expected["draft_n_accepted"])
            self.assertEqual(m["draft_acceptance_rate"], expected["draft_acceptance_rate"])
            # Milestone ordering & role-only exclusion:
            self.assertIsNotNone(m["server_first_byte_ms"])
            self.assertIsNotNone(m["server_first_sse_event_ms"])
            self.assertIsNotNone(m["server_first_reasoning_ms"])
            self.assertIsNotNone(m["server_first_content_ms"])
            self.assertIsNotNone(m["server_first_tool_delta_ms"])
            self.assertEqual(m["server_first_visible_ms"], m["server_first_reasoning_ms"])
            self.assertEqual(m["ttft_ms"], m["server_first_visible_ms"])
            self.assertLessEqual(m["server_first_byte_ms"], m["server_first_sse_event_ms"])
            self.assertLessEqual(m["server_first_sse_event_ms"], m["server_first_reasoning_ms"])
            self.assertLessEqual(m["server_first_reasoning_ms"], m["server_first_content_ms"])
            self.assertLessEqual(m["server_first_content_ms"], m["server_first_tool_delta_ms"])
            self.assertLessEqual(m["server_first_tool_delta_ms"], m["server_completed_ms"])
            if len(chunks) >= 10:
                # Strict milestone separation when events arrive in separate chunks
                # (proves role-only delta triggers server_first_sse_event_ms but NOT server_first_visible_ms!)
                self.assertLess(m["server_first_sse_event_ms"], m["server_first_reasoning_ms"])
                self.assertLess(m["server_first_reasoning_ms"], m["server_first_content_ms"])
                self.assertLess(m["server_first_content_ms"], m["server_first_tool_delta_ms"])

    def test_role_only_stream_has_none_visible_ttft_and_missing_timings_not_zero(self) -> None:
        raw = (
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        p = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.05)
        p.feed(raw)
        p.finish()
        m = p.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertIsNotNone(m["server_first_sse_event_ms"])
        self.assertIsNone(m["server_first_content_ms"])
        self.assertIsNone(m["server_first_visible_ms"])
        self.assertIsNone(m["ttft_ms"])
        self.assertFalse(m["timings_present"])
        self.assertIsNone(m["prefill_tps"])
        self.assertIsNone(m["decode_tps"])
        self.assertIsNone(m["predicted_n"])
        self.assertIsNone(m["draft_acceptance_rate"])

    def test_line_overflow_bounded_and_recovers(self) -> None:
        huge_line = b"data: " + (b"x" * 2048) + b"\n\n"
        valid_ev = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        p = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.01, max_line_bytes=1024)
        p.feed(huge_line + valid_ev)
        p.finish()
        m = p.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertEqual(m["line_overflows"], 1)
        self.assertIsNotNone(m["server_first_content_ms"])
        self.assertTrue(m["done_seen"])

    def test_sse_error_finish_reason_and_incomplete_stream_flagged(self) -> None:
        # 1. Inline SSE error (exact peg-native failure shape) with no [DONE] or finish_reason
        err_stream = (
            b'data: {"choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}\n\n'
            b'data: {"error":{"code":500,"message":"The model produced output that does not match the expected peg-native format"}}\n\n'
        )
        p1 = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.02)
        p1.feed(err_stream)
        p1.finish()
        m1 = p1.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertIn("peg-native", m1["sse_error"])
        self.assertIsNone(m1["finish_reason"])
        self.assertFalse(m1["done_seen"])
        self.assertTrue(m1["incomplete_stream"])
        self.assertFalse(m1["timings_present"])
        self.assertEqual(m1["total_bytes_forwarded"], len(err_stream))

        # 2. Abrupt EOF with neither [DONE] nor finish_reason (no error event)
        eof_stream = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        p2 = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.02)
        p2.feed(eof_stream)
        p2.finish()
        m2 = p2.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertIsNone(m2["sse_error"])
        self.assertIsNone(m2["finish_reason"])
        self.assertFalse(m2["done_seen"])
        self.assertTrue(m2["incomplete_stream"])

        # 3. Normal stop with finish_reason & [DONE] -> incomplete_stream=False
        ok_stream = (
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        p3 = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.02)
        p3.feed(ok_stream)
        p3.finish()
        m3 = p3.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertIsNone(m3["sse_error"])
        self.assertEqual(m3["finish_reason"], "stop")
        self.assertTrue(m3["done_seen"])
        self.assertFalse(m3["incomplete_stream"])

        # 4. Inline SSE error even if followed by [DONE] must still flag incomplete_stream=True
        err_done = (
            b'data: {"error":{"code":500,"message":"boom"}}\n\n'
            b"data: [DONE]\n\n"
        )
        p4 = IncrementalSSEMetricsParser(t0=0.0, clock=lambda: 0.02)
        p4.feed(err_done)
        p4.finish()
        m4 = p4.build_metrics_entry(path="/v1/chat/completions", timestamp="2026-01-01T00:00:00")
        self.assertEqual(m4["sse_error"], "boom")
        self.assertTrue(m4["done_seen"])
        self.assertTrue(m4["incomplete_stream"])

    def test_unbuffered_sse_proxy_delivers_first_event_before_second_and_handles_disconnect(self) -> None:
        """Reproduces resp.read(4096) stall AND proves NINE-Core proxy forwards event 1 immediately."""
        ev1 = b'data: {"choices":[{"delta":{"content":"first_token"}}]}\n\n'
        ev2 = (
            b'data: {"choices":[{"delta":{"content":"second_token"}}],'
            b'"timings":{"prompt_n":10,"predicted_n":2,"prompt_per_second":500.0,"predicted_per_second":50.0}}\n\n'
            b"data: [DONE]\n\n"
        )
        upstream_closed_early = threading.Event()
        interop_raw, interop_expected = build_interop_fixture_bytes()

        class MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                req_raw = self.rfile.read(cl) if cl > 0 else b"{}"
                req = json.loads(req_raw.decode("utf-8"))
                mode = req.get("mode", "delayed_chunked")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                if mode == "delayed_nonchunked":
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(ev1)
                    self.wfile.flush()
                    time.sleep(0.9)
                    self.wfile.write(ev2)
                    self.wfile.flush()
                    self.close_connection = True
                    return

                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def _send_chunk(b: bytes) -> None:
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                if mode == "delayed_chunked":
                    _send_chunk(ev1)
                    time.sleep(0.9)
                    _send_chunk(ev2)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                elif mode == "interop_split":
                    # Split into awkward 5-byte chunks cutting across multi-byte UTF-8 and JSON
                    for i in range(0, len(interop_raw), 5):
                        _send_chunk(interop_raw[i:i + 5])
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                elif mode == "infinite_until_disconnect":
                    try:
                        for i in range(200):
                            _send_chunk(f'data: {{"choices":[{{"delta":{{"content":"t{i}"}}}}]}}\n\n'.encode("utf-8"))
                            time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        upstream_closed_early.set()

        upstream_port = _free_port()
        upstream = ThreadingHTTPServer(("127.0.0.1", upstream_port), MockUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        try:
            # 1. Confirm baseline reproduction: standard HTTPResponse.read(4096) stalls >= 0.7s on delayed_chunked!
            c_raw = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=5)
            t_raw0 = time.perf_counter()
            c_raw.request("POST", "/v1/chat/completions", body=b'{"mode":"delayed_chunked"}', headers={"Content-Type": "application/json"})
            r_raw = c_raw.getresponse()
            _ = r_raw.read(4096)
            raw_read4096_s = time.perf_counter() - t_raw0
            c_raw.close()
            self.assertGreaterEqual(raw_read4096_s, 0.75, "Expected stdlib resp.read(4096) to stall accumulating across chunks")

            # 2. Spin up NINE-Core server proxying to MockUpstream
            api_port = _free_port()
            tmp = tempfile.TemporaryDirectory()
            model_f = Path(tmp.name) / "fake.gguf"
            model_f.write_bytes(b"GGUF")
            mgr = NineCoreEngineManager(
                backend_port=upstream_port,
                api_port=api_port,
                logs_dir=Path(tmp.name) / "logs",
                default_model=str(model_f),
                enable_gpu_poll=False,
                unload_settle_s=0.0,
                engine_exe_override=(Path(tmp.name) / "fake.exe", True),
                popen_factory=lambda cmd, **kw: FakeProc(cmd, startup_delay_s=0.0),
            )
            mgr.load({"model": str(model_f), "profile": "BALANCED"})
            api_srv = ThreadingHTTPServer(("127.0.0.1", api_port), make_handler(mgr))
            threading.Thread(target=api_srv.serve_forever, daemon=True).start()

            try:
                # 2a. Unbuffered chunked SSE: event 1 MUST arrive BEFORE upstream's 0.9s sleep finishes!
                for mode in ("delayed_chunked", "delayed_nonchunked"):
                    c = http.client.HTTPConnection("127.0.0.1", api_port, timeout=5)
                    t0 = time.perf_counter()
                    c.request("POST", "/v1/chat/completions", body=json.dumps({"mode": mode}).encode(), headers={"Content-Type": "application/json"})
                    r = c.getresponse()
                    self.assertEqual(r.status, 200)
                    chunks = iter_unbuffered_http_chunks(r)
                    first_chunk = next(chunks)
                    first_arrival_s = time.perf_counter() - t0
                    self.assertIn(b"first_token", first_chunk)
                    self.assertLess(first_arrival_s, 0.45, f"Proxy buffered first SSE event in {mode}: {first_arrival_s:.3f}s")
                    rest = b"".join(chunks)
                    c.close()
                    self.assertEqual(first_chunk + rest, ev1 + ev2)

                # 2b. Interop 5-byte chunked stream -> exact byte parity & metrics counted once!
                c2 = http.client.HTTPConnection("127.0.0.1", api_port, timeout=5)
                c2.request("POST", "/v1/chat/completions", body=b'{"mode":"interop_split"}', headers={"Content-Type": "application/json"})
                r2 = c2.getresponse()
                received = b"".join(iter_unbuffered_http_chunks(r2))
                c2.close()
                self.assertEqual(received, interop_raw)
                time.sleep(0.05)
                last_m = mgr.recent_requests[-1]
                self.assertEqual(last_m["events_dispatched"], interop_expected["events_dispatched"])
                self.assertEqual(last_m["predicted_n"], interop_expected["predicted_n"])
                self.assertEqual(last_m["draft_acceptance_rate"], interop_expected["draft_acceptance_rate"])
                self.assertEqual(last_m["observation_point"], "nine_server_proxy")

                # 2c. Client mid-stream disconnect -> upstream closed & inflight_requests released to 0!
                c3 = http.client.HTTPConnection("127.0.0.1", api_port, timeout=5)
                c3.request("POST", "/v1/chat/completions", body=b'{"mode":"infinite_until_disconnect"}', headers={"Content-Type": "application/json"})
                r3 = c3.getresponse()
                first_piece = next(iter_unbuffered_http_chunks(r3))
                self.assertTrue(len(first_piece) > 0)
                c3.close()  # Abrupt client disconnect!

                self.assertTrue(upstream_closed_early.wait(timeout=3.0), "Upstream was not closed after client disconnect")
                for _ in range(30):
                    if mgr._inflight_requests == 0:
                        break
                    time.sleep(0.05)
                self.assertEqual(mgr._inflight_requests, 0, "In-flight request counter leaked after client disconnect!")
                self.assertTrue(mgr.recent_requests[-1]["client_disconnected"])
            finally:
                api_srv.shutdown()
                api_srv.server_close()
                mgr.shutdown()
                tmp.cleanup()
        finally:
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

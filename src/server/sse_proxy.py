#!/usr/bin/env python3
"""
NINE-Core Unbuffered SSE Proxy & Separated Incremental Metrics Parser (src/server/sse_proxy.py)

Design guarantees:
  1. Unbuffered forwarding (`iter_unbuffered_http_chunks`):
     - Avoids Python `http.client.HTTPResponse.read(4096)` stalling to accumulate 4 KiB
       across multiple HTTP chunks before delivering the first SSE event.
     - Yields bytes immediately as soon as upstream flushes any chunk (even 1 byte).
  2. Strict separation of wire bytes and metrics parsing:
     - Downstream receives the exact upstream body bytes verbatim.
     - `IncrementalSSEMetricsParser` operates on a bounded byte buffer (`max_line_bytes`),
       decoding UTF-8 ONLY on complete lines (so multi-byte Japanese/emoji split at any
       arbitrary byte boundary are never corrupted).
     - Handles CRLF/LF, multi-line `data:` events, SSE comments (`:`), blank lines,
       multiple events per chunk, `[DONE]`, mid-stream disconnect, and missing/malformed
       `timings` without interrupting forwarding and without converting missing values to 0.
  3. Separate monotonic-clock milestones (`time.perf_counter`):
     - `server_first_byte_ms`
     - `server_first_sse_event_ms`
     - `server_first_reasoning_ms`
     - `server_first_content_ms` (non-empty only; excludes `role`-only deltas!)
     - `server_first_tool_delta_ms`
     - `server_first_visible_ms` (earliest of reasoning / non-empty content / tool_calls)
     - `server_completed_ms`
     - Explicitly tagged `observation_point = "nine_server_proxy"` to separate server
       observations from client-observed TTFT.
"""

from __future__ import annotations

import http.client
import json
import time
from typing import Any, Callable, Iterator


def iter_unbuffered_http_chunks(
    resp: http.client.HTTPResponse,
    max_chunk_bytes: int = 4096,
) -> Iterator[bytes]:
    """Yields raw response body bytes immediately without buffering across HTTP chunks.

    Python's `HTTPResponse.read(4096)` loops until 4096 bytes are accumulated or EOF,
    causing severe TTFT buffering on short SSE events. This helper reads chunked
    encoding one piece at a time using `fp.read1(...)` and uses `resp.read1(...)`
    for non-chunked streams.
    """
    if resp.chunked:
        fp = resp.fp
        if fp is None:
            return
        while True:
            size_line = fp.readline(65536)
            if not size_line:
                break
            semi = size_line.find(b";")
            if semi >= 0:
                size_line = size_line[:semi]
            size_str = size_line.strip()
            if not size_str:
                continue
            try:
                remaining = int(size_str, 16)
            except ValueError:
                break
            if remaining == 0:
                # Consume trailer headers until empty line
                while True:
                    trailer = fp.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                resp.chunk_left = 0
                resp._close_conn()
                break
            while remaining > 0:
                to_read = min(remaining, max_chunk_bytes)
                data = fp.read1(to_read) if hasattr(fp, "read1") else fp.read(to_read)
                if not data:
                    return
                remaining -= len(data)
                yield data
            # Consume chunk-terminating CRLF (or LF) without over-reading into next chunk
            fp.readline(64)
    else:
        while True:
            data = resp.read1(max_chunk_bytes) if hasattr(resp, "read1") else resp.read(max_chunk_bytes)
            if not data:
                break
            yield data


class IncrementalSSEMetricsParser:
    """Byte-boundary-safe incremental SSE parser that never mutates forwarded bytes."""

    def __init__(
        self,
        *,
        t0: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        max_line_bytes: int = 1_048_576,
    ) -> None:
        self._clock = clock
        self._t0 = clock() if t0 is None else t0
        self._max_line_bytes = max(1024, int(max_line_bytes))

        self._line_buf = bytearray()
        self._line_overflowed = False
        self._event_data_lines: list[str] = []

        self.total_bytes: int = 0
        self.events_dispatched: int = 0
        self.done_seen: bool = False
        self.finish_reason: str | None = None
        self.sse_error: str | None = None
        self.parse_errors: int = 0
        self.line_overflows: int = 0
        self.client_disconnected: bool = False
        self.upstream_error: str | None = None

        self._t_first_byte: float | None = None
        self._t_first_sse: float | None = None
        self._t_first_reasoning: float | None = None
        self._t_first_content: float | None = None
        self._t_first_tool_delta: float | None = None
        self._t_completed: float | None = None

        self.last_timings: dict[str, Any] | None = None
        self.last_usage: dict[str, Any] | None = None

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        now = self._clock()
        if self._t_first_byte is None:
            self._t_first_byte = now
        self.total_bytes += len(chunk)

        start = 0
        n = len(chunk)
        while start < n:
            nl = chunk.find(b"\n", start)
            if nl == -1:
                piece = chunk[start:]
                if not self._line_overflowed:
                    if len(self._line_buf) + len(piece) > self._max_line_bytes:
                        self._line_overflowed = True
                        self._line_buf.clear()
                        self.line_overflows += 1
                    else:
                        self._line_buf.extend(piece)
                break

            piece = chunk[start:nl]
            if self._line_overflowed:
                self._line_overflowed = False
                self._line_buf.clear()
            else:
                if len(self._line_buf) + len(piece) > self._max_line_bytes:
                    self._line_buf.clear()
                    self.line_overflows += 1
                else:
                    self._line_buf.extend(piece)
                    if self._line_buf.endswith(b"\r"):
                        del self._line_buf[-1]
                    raw_line = bytes(self._line_buf)
                    self._line_buf.clear()
                    self._process_line(raw_line, now)
            start = nl + 1

    def finish(self, *, client_disconnected: bool = False, upstream_error: str | None = None) -> None:
        now = self._clock()
        self.client_disconnected = client_disconnected
        self.upstream_error = upstream_error
        if self._line_buf and not self._line_overflowed:
            if self._line_buf.endswith(b"\r"):
                del self._line_buf[-1]
            raw_line = bytes(self._line_buf)
            self._line_buf.clear()
            self._process_line(raw_line, now)
        if self._event_data_lines:
            self._dispatch_event(now)
        if self._t_completed is None:
            self._t_completed = now

    def _process_line(self, raw_line: bytes, now: float) -> None:
        if not raw_line:
            if self._event_data_lines:
                self._dispatch_event(now)
            return
        line = raw_line.decode("utf-8", errors="replace")
        if line.startswith(":"):
            # SSE comment / keepalive
            return
        if ":" in line:
            field, rest = line.split(":", 1)
            if rest.startswith(" "):
                rest = rest[1:]
        else:
            field, rest = line, ""

        if field == "data":
            self._event_data_lines.append(rest)
        # event:, id:, retry: are valid SSE metadata fields and ignored for metrics

    def _dispatch_event(self, now: float) -> None:
        payload = "\n".join(self._event_data_lines)
        self._event_data_lines.clear()
        if not payload:
            return
        self.events_dispatched += 1
        if self._t_first_sse is None:
            self._t_first_sse = now

        stripped = payload.strip()
        if stripped == "[DONE]":
            self.done_seen = True
            return

        try:
            obj = json.loads(stripped)
        except Exception:
            self.parse_errors += 1
            return

        if not isinstance(obj, dict):
            return

        if "error" in obj and obj["error"] is not None:
            err_obj = obj["error"]
            if isinstance(err_obj, dict):
                self.sse_error = str(err_obj.get("message") or err_obj)
            else:
                self.sse_error = str(err_obj)

        # OpenAI /v1/chat/completions format
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0] if isinstance(choices[0], dict) else {}
            fin = c0.get("finish_reason")
            if isinstance(fin, str) and fin:
                self.finish_reason = fin
            delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}

            r_txt = delta.get("reasoning_content")
            if isinstance(r_txt, str) and len(r_txt) > 0:
                if self._t_first_reasoning is None:
                    self._t_first_reasoning = now

            # Strictly non-empty content (role-only deltas have no content or content=="")
            c_txt = delta.get("content")
            if isinstance(c_txt, str) and len(c_txt) > 0:
                if self._t_first_content is None:
                    self._t_first_content = now

            t_calls = delta.get("tool_calls")
            if isinstance(t_calls, list) and len(t_calls) > 0:
                if self._t_first_tool_delta is None:
                    self._t_first_tool_delta = now

            # /v1/completions text field
            txt = c0.get("text")
            if isinstance(txt, str) and len(txt) > 0:
                if self._t_first_content is None:
                    self._t_first_content = now
        else:
            # llama.cpp native /completion format
            c_txt = obj.get("content")
            if isinstance(c_txt, str) and len(c_txt) > 0:
                if self._t_first_content is None:
                    self._t_first_content = now

        tim = obj.get("timings")
        if isinstance(tim, dict) and tim:
            self.last_timings = tim

        usage = obj.get("usage")
        if isinstance(usage, dict) and usage:
            self.last_usage = usage

    def _ms(self, ts: float | None) -> float | None:
        if ts is None:
            return None
        return round(max(0.0, (ts - self._t0) * 1000.0), 2)

    def build_metrics_entry(self, *, path: str, timestamp: str) -> dict[str, Any]:
        visible_candidates = [
            t for t in (self._t_first_reasoning, self._t_first_content, self._t_first_tool_delta)
            if t is not None
        ]
        t_first_visible = min(visible_candidates) if visible_candidates else None

        tim = self.last_timings or {}
        usage = self.last_usage or {}

        def _opt_int(d: dict[str, Any], key: str) -> int | None:
            v = d.get(key)
            if v is None or isinstance(v, bool):
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        def _opt_float(d: dict[str, Any], key: str) -> float | None:
            v = d.get(key)
            if v is None or isinstance(v, bool):
                return None
            try:
                return round(float(v), 2)
            except (TypeError, ValueError):
                return None

        predicted_n = _opt_int(tim, "predicted_n")
        if predicted_n is None:
            predicted_n = _opt_int(usage, "completion_tokens")
        prompt_n = _opt_int(tim, "prompt_n")
        if prompt_n is None:
            prompt_n = _opt_int(usage, "prompt_tokens")

        prefill_tps = _opt_float(tim, "prompt_per_second")
        decode_tps = _opt_float(tim, "predicted_per_second")
        draft_n = _opt_int(tim, "draft_n")
        draft_acc = _opt_int(tim, "draft_n_accepted")
        draft_rate = (
            round(draft_acc / draft_n, 4)
            if (draft_n is not None and draft_acc is not None and draft_n > 0)
            else None
        )

        first_visible_ms = self._ms(t_first_visible)
        return {
            "ts": timestamp,
            "path": path,
            "observation_point": "nine_server_proxy",
            "stream": True,
            "client_disconnected": self.client_disconnected,
            "upstream_error": self.upstream_error,
            "sse_error": self.sse_error,
            "finish_reason": self.finish_reason,
            "incomplete_stream": (not self.done_seen and self.finish_reason is None) or (self.sse_error is not None),
            "done_seen": self.done_seen,
            "events_dispatched": self.events_dispatched,
            "parse_errors": self.parse_errors,
            "line_overflows": self.line_overflows,
            "total_bytes_forwarded": self.total_bytes,
            "timings_present": self.last_timings is not None,
            # Separate monotonic server-proxy milestones (missing stays None, NEVER 0!)
            "server_first_byte_ms": self._ms(self._t_first_byte),
            "server_first_sse_event_ms": self._ms(self._t_first_sse),
            "server_first_reasoning_ms": self._ms(self._t_first_reasoning),
            "server_first_content_ms": self._ms(self._t_first_content),
            "server_first_tool_delta_ms": self._ms(self._t_first_tool_delta),
            "server_first_visible_ms": first_visible_ms,
            "server_completed_ms": self._ms(self._t_completed),
            # Backward-compatible top-level summary fields (ttft_ms = visible TTFT, None if no visible token!)
            "ttft_ms": first_visible_ms,
            "prompt_n": prompt_n,
            "predicted_n": predicted_n,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "draft_acceptance_rate": draft_rate,
        }

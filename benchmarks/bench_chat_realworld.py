#!/usr/bin/env python3
"""
NINE-Core Real-World Chat Benchmark (benchmarks/bench_chat_realworld.py)

Measures real-world `/v1/chat/completions` performance using the model's native chat template
(NOT synthetic post-EOS raw completion), across realistic workloads:
  1. Japanese technical explanation
  2. Python algorithm implementation
  3. C++20 CUDA/Systems implementation
  4. English architectural analysis
  5. Structured JSON + reasoning

Captures exact:
  - TTFT (ms)
  - Prefill TPS
  - Effective Decode TPS
  - Total Request Latency (ms)
  - DFlash-2 Acceptance Rate & Mean Accepted Length
  - GPU Telemetry (VRAM, Power, Temp, Energy/Token)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))
from run_benchmark import (  # noqa: E402
    DEFAULT_MODEL,
    LMS_BACKEND_DIR,
    LMS_VENDOR_DIR,
    PATCHED_BIN_DIR,
    UPSTREAM_BIN_DIR,
    GpuTelemetrySampler,
    summarize_series,
    wait_server_ready,
)

REALWORLD_PROMPTS: list[tuple[str, str]] = [
    (
        "ja_tech",
        "RTX 4070 Ti SUPER (16GB, 672 GB/s) と RTX 3060 (12GB, 360 GB/s, PCIe Gen4 x4) の非対称マルチGPU構成で 30B LLM を高速推論するための設計ポイントを、メモリ帯域・PCIe転送・投機デコードの観点から日本語で簡潔に解説してください。",
    ),
    (
        "python_code",
        "Implement a clean Python LRU cache class with TTL expiration (`TTLLRUCache(capacity, ttl_seconds)`) using `collections.OrderedDict` and `time.monotonic`, including `get`, `put`, and `prune_expired` methods, plus a brief usage example.",
    ),
    (
        "cpp_cuda",
        "Write a concise C++20 thread-safe ring buffer template `template<typename T, size_t N> class SpscRingBuffer` using `std::atomic` acquire/release memory ordering, and explain why cache-line padding (`alignas(64)`) prevents false sharing.",
    ),
    (
        "en_analysis",
        "Compare Sliding Window Attention (SWA) combined with periodic Global Attention layers against standard full attention for 128K-1M token contexts in terms of KV cache memory footprint, latency, and retrieval fidelity.",
    ),
    (
        "ja_agentic_json",
        "ローカルLLM推論サーバーのボトルネック調査からCUDAカーネル最適化までの5ステップの実行計画を、各ステップに `step`, `phase`, `objective`, `metric` キーを持つ有効なJSON配列として日本語で出力してください。",
    ),
]


def run_chat_stream(base_url: str, prompt: str, max_tokens: int = 256, reasoning_effort: str = "low") -> dict[str, Any]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    timings: dict[str, Any] = {}
    chunks_seen = 0
    text_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if not body or body == "[DONE]":
                continue
            obj = json.loads(body)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok = delta.get("content") or delta.get("reasoning_content") or ""
                if tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_seen += 1
                    text_parts.append(tok)
            if obj.get("timings"):
                timings = obj["timings"]

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else total_ms

    pred_n = int(timings.get("predicted_n", chunks_seen))
    pred_ms = float(timings.get("predicted_ms", max(total_ms - ttft_ms, 1e-3)))
    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    pred_tps = float(timings.get("predicted_per_second", (pred_n / (pred_ms / 1000.0)) if pred_ms > 0 else 0.0))
    prompt_tps = float(timings.get("prompt_per_second", (prompt_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0))
    draft_n = int(timings.get("draft_n", 0))
    draft_acc = int(timings.get("draft_n_accepted", 0))
    return {
        "prompt_n": prompt_n,
        "prompt_tps": round(prompt_tps, 2),
        "predicted_n": pred_n,
        "decode_tps": round(pred_tps, 2),
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_acceptance_rate": round(draft_acc / draft_n, 4) if draft_n > 0 else None,
        "preview": "".join(text_parts)[:140],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Real-World Chat Benchmark")
    ap.add_argument("--engine", choices=["lmstudio", "upstream", "patched"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--split-mode", default="tensor", choices=["layer", "tensor", "none"])
    ap.add_argument("--tensor-split", default="65,35")
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--ctk-swa", default="")
    ap.add_argument("--ctv-swa", default="")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--draft-n-max", type=int, default=15)
    ap.add_argument("--draft-dev", default="CUDA1")
    ap.add_argument("--ngld", type=int, default=999)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--port", type=int, default=9198)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    if args.engine == "lmstudio":
        exe = LMS_BACKEND_DIR / "llama-server.exe"
        extra_paths = [LMS_BACKEND_DIR, LMS_VENDOR_DIR]
    elif args.engine == "upstream":
        exe = UPSTREAM_BIN_DIR / "llama-server.exe"
        extra_paths = [UPSTREAM_BIN_DIR]
    else:
        exe = PATCHED_BIN_DIR / "llama-server.exe"
        extra_paths = [PATCHED_BIN_DIR]

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(str(p) for p in extra_paths) + os.pathsep + env.get("PATH", "")
    env_vars: dict[str, str] = {}
    for item in args.env:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k.strip()] = v.strip()
            env_vars[k.strip()] = v.strip()

    s_args = [
        "--host", "127.0.0.1", "--port", str(args.port),
        "-m", args.model, "-ngl", "999", "-c", str(args.ctx),
        "-sm", args.split_mode, "-mg", "0", "-fa", "on",
        "-ctk", args.ctk, "-ctv", args.ctv,
        "-b", "2048", "-ub", "512", "-t", "8",
        "--parallel", "1", "--no-warmup", "--fit", "off", "--jinja",
    ]
    if args.split_mode != "none" and args.tensor_split:
        s_args += ["-ts", args.tensor_split]
    if args.ctk_swa:
        s_args += ["--cache-type-k-swa", args.ctk_swa]
    if args.ctv_swa:
        s_args += ["--cache-type-v-swa", args.ctv_swa]
    if args.draft_model:
        s_args += [
            "--model-draft", args.draft_model,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(args.draft_n_max),
            "-ngld", str(args.ngld),
        ]
        if args.draft_dev:
            s_args += ["-devd", args.draft_dev]

    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_dir / f"chat_{args.label}.log", "w", encoding="utf-8", errors="replace")
    base_url = f"http://127.0.0.1:{args.port}"
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(exe)] + s_args, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
    try:
        wait_server_ready(base_url, timeout_s=240.0, proc=proc)
        load_s = round(time.perf_counter() - t0, 2)
        print(f"[CHAT-BENCH] {args.label} ready in {load_s}s")

        # Warmup
        _ = run_chat_stream(base_url, "Hello, reply with OK.", max_tokens=16)

        sampler = GpuTelemetrySampler(0.2)
        sampler.start()
        trials = []
        for tag, prompt in REALWORLD_PROMPTS:
            r = run_chat_stream(base_url, prompt, max_tokens=args.max_tokens)
            r["task"] = tag
            trials.append(r)
            acc = f" | acc={r['draft_acceptance_rate']*100:.1f}%" if r["draft_acceptance_rate"] is not None else ""
            print(f"  [{args.label}] {tag:15s}: TG={r['decode_tps']:6.2f} tok/s | TTFT={r['ttft_ms']:6.1f} ms | n={r['predicted_n']:3d}{acc}")
        telem = sampler.stop()

        dec_stats = summarize_series([t["decode_tps"] for t in trials])
        ttft_stats = summarize_series([t["ttft_ms"] for t in trials])
        tot_stats = summarize_series([t["total_ms"] for t in trials])
        acc_vals = [t["draft_acceptance_rate"] for t in trials if t["draft_acceptance_rate"] is not None]
        avg_w = telem.get("total_avg_gpu_power_w", 0.0)
        out = {
            "label": args.label,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "engine": args.engine,
            "env_vars": env_vars,
            "server_args": s_args,
            "model_load_s": load_s,
            "decode_tps": dec_stats,
            "ttft_ms": ttft_stats,
            "total_latency_ms": tot_stats,
            "draft_acceptance_rate": summarize_series(acc_vals) if acc_vals else None,
            "energy_j_per_decode_token": round(avg_w / dec_stats["avg"], 3) if dec_stats["avg"] > 0 else 0.0,
            "telemetry": telem,
            "trials": trials,
        }
        print(f"==> [{args.label}] SUMMARY: Decode median={dec_stats['median']:.2f} avg={dec_stats['avg']:.2f} max={dec_stats['max']:.2f} tok/s | TTFT med={ttft_stats['median']:.1f} ms | Energy={out['energy_j_per_decode_token']:.2f} J/tok")
        out_path = ROOT_DIR / "benchmarks" / "results" / f"chat_{args.label}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved: {out_path}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_fh.close()
        time.sleep(1.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

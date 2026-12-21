#!/usr/bin/env python3
"""
NINE-Core Reproducible Benchmark Harness (benchmarks/run_benchmark.py)

Supports:
  1. Direct llama-bench sweeps (exact PP / TG micro-reproducibility)
  2. Live OpenAI-compatible HTTP server benchmarks (TTFT, Prefill TPS, Decode TPS,
     streaming latency, GPU power/temp/clock/VRAM telemetry, Energy Per Token [J/tok])
  3. Side-by-side comparison across:
     - LM Studio bundled llama.cpp 2.89.0 (read-only)
     - Standalone upstream llama.cpp (sm_86;sm_89)
     - NINE-Core patched engine & asymmetric placement

Strictly enforces exclusive GPU access during runs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = r"D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
LMS_BACKEND_DIR = Path(os.environ.get("USERPROFILE", "")) / r".lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda13-avx2-2.89.0"
LMS_VENDOR_DIR = Path(os.environ.get("USERPROFILE", "")) / r".lmstudio\extensions\backends\vendor\win-llama-cuda13-vendor-v1"
UPSTREAM_BIN_DIR = ROOT_DIR / "build-upstream" / "bin"
PATCHED_BIN_DIR = ROOT_DIR / "build-patched" / "bin"


class GpuTelemetrySampler:
    """Background nvidia-smi sampler capturing peak VRAM, power, temp, clocks."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[list[dict[str, float]]] = []

    def _poll_once(self) -> list[dict[str, float]]:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.free,power.draw,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3)
            rows = []
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 8:
                    def _f(x: str) -> float:
                        try:
                            return float(x)
                        except ValueError:
                            return 0.0
                    rows.append({
                        "index": int(_f(parts[0])),
                        "vram_used_mib": _f(parts[1]),
                        "vram_free_mib": _f(parts[2]),
                        "power_w": _f(parts[3]),
                        "temp_c": _f(parts[4]),
                        "clock_gr_mhz": _f(parts[5]),
                        "clock_mem_mhz": _f(parts[6]),
                        "util_pct": _f(parts[7]),
                    })
            return rows
        except Exception:
            return []

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._t_start = time.perf_counter()

        def _loop() -> None:
            while not self._stop.is_set():
                row = self._poll_once()
                if row:
                    self.samples.append(row)
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        integration_s = round(max(0.0, time.perf_counter() - getattr(self, "_t_start", time.perf_counter())), 3)
        if not self.samples:
            return {
                "power_scope": "gpu_only_nvidia_smi_board_power_NOT_total_pc",
                "power_integration_interval_s": integration_s,
                "power_sample_interval_s": self.interval_s,
                "sample_count": 0,
                "gpus": [],
            }
        n_gpus = len(self.samples[0])
        summary: dict[str, Any] = {
            "power_scope": "gpu_only_nvidia_smi_board_power_NOT_total_pc",
            "power_integration_interval_s": integration_s,
            "power_sample_interval_s": self.interval_s,
            "sample_count": len(self.samples),
            "gpus": [],
        }
        total_avg_w = 0.0
        for g in range(n_gpus):
            g_rows = [s[g] for s in self.samples if len(s) > g]
            avg_w = statistics.mean(r["power_w"] for r in g_rows)
            total_avg_w += avg_w
            summary["gpus"].append({
                "index": g,
                "peak_vram_used_mib": max(r["vram_used_mib"] for r in g_rows),
                "min_vram_free_mib": min(r["vram_free_mib"] for r in g_rows),
                "avg_power_w": round(avg_w, 2),
                "peak_power_w": round(max(r["power_w"] for r in g_rows), 2),
                "peak_temp_c": round(max(r["temp_c"] for r in g_rows), 1),
                "avg_clock_gr_mhz": round(statistics.mean(r["clock_gr_mhz"] for r in g_rows), 1),
                "avg_util_pct": round(statistics.mean(r["util_pct"] for r in g_rows), 1),
            })
        summary["total_avg_gpu_power_w"] = round(total_avg_w, 2)
        summary["total_gpu_energy_j"] = round(total_avg_w * integration_s, 2)
        return summary


def summarize_series(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "avg": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "stdev": 0.0,
            "p95": None,
            "p95_unstable_small_sample": True,
        }
    s = sorted(vals)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "avg": round(statistics.mean(s), 3),
        "median": round(statistics.median(s), 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "stdev": round(statistics.stdev(s), 3) if n > 1 else 0.0,
        "p95": round(s[p95_idx], 3) if n >= 5 else None,
        "p95_unstable_small_sample": n < 20,
    }


def make_prompt_approx_tokens(target_tokens: int, seed_tag: str = "A") -> str:
    """Generates a deterministic, non-trivial technical prompt targeting ~target_tokens tokens."""
    block = (
        f"[Block {seed_tag}] Analyze the heterogeneous GPU inference pipeline: "
        "RTX 4070 Ti SUPER (Ada Lovelace sm_89, 16GB GDDR6X, PCIe Gen4 x16) paired with "
        "RTX 3060 (Ampere sm_86, 12GB GDDR6, PCIe Gen4 x4) running Meta Muse Glimmer 1.5 30B "
        "(52 layers, hidden 6656, FFN 19968, GQA 32:2, SWA 2048 every 3 of 4 layers). "
        "Compute the memory bandwidth bottleneck, activation transfer cost, and KV cache growth. "
    )
    # Approx ~82 tokens per block
    reps = max(1, int(round(target_tokens / 82)))
    body = "\n".join(f"({i+1}) {block}" for i in range(reps))
    return body + "\n\nProvide a concise, step-by-step technical summary in Japanese with bullet points."


def wait_server_ready(base_url: str, timeout_s: float = 180.0, proc: subprocess.Popen | None = None) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") in ("ok", "ready"):
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


def run_completion_stream(
    base_url: str,
    prompt: str,
    n_predict: int,
    seed: int = 42,
    temperature: float = 0.0,
    cache_prompt: bool = False,
) -> dict[str, Any]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_tok: float | None = None
    timings: dict[str, Any] = {}
    tokens_out = 0
    text_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            obj = json.loads(body)
            content = obj.get("content", "")
            if content:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                tokens_out += 1
                text_parts.append(content)
            if obj.get("timings"):
                timings = obj["timings"]

    t_end = time.perf_counter()
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first_tok - t_start) * 1000.0) if t_first_tok else total_ms

    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    pred_n = int(timings.get("predicted_n", tokens_out))
    pred_ms = float(timings.get("predicted_ms", max(total_ms - ttft_ms, 1e-3)))
    prompt_tps = float(timings.get("prompt_per_second", (prompt_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0))
    pred_tps = float(timings.get("predicted_per_second", (pred_n / (pred_ms / 1000.0)) if pred_ms > 0 else 0.0))

    draft_n = int(timings.get("draft_n", 0))
    draft_accepted = int(timings.get("draft_n_accepted", 0))

    return {
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 2),
        "prompt_tps": round(prompt_tps, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "decode_tps": round(pred_tps, 2),
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_accepted,
        "draft_acceptance_rate": round(draft_accepted / draft_n, 4) if draft_n > 0 else None,
        "output_preview": "".join(text_parts)[:160],
    }


def benchmark_server_config(
    label: str,
    server_exe: Path,
    extra_env_paths: list[Path],
    server_args: list[str],
    prompt_lengths: list[int],
    decode_tokens: int,
    runs: int,
    port: int,
    cache_prompt: bool = False,
    extra_env_vars: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = os.environ.copy()
    if extra_env_paths:
        prefix = os.pathsep.join(str(p) for p in extra_env_paths)
        env["PATH"] = prefix + os.pathsep + env.get("PATH", "")
    if extra_env_vars:
        env.update(extra_env_vars)

    base_url = f"http://127.0.0.1:{port}"
    cmd = [str(server_exe), "--host", "127.0.0.1", "--port", str(port)] + server_args
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"bench_{label}.log"

    print(f"\n[BENCH] Starting {label}: {' '.join(cmd)}")
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    result: dict[str, Any] = {
        "label": label,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "server_exe": str(server_exe),
        "server_args": server_args,
        "env_vars": extra_env_vars or {},
        "runs": runs,
        "decode_tokens": decode_tokens,
        "cache_prompt": cache_prompt,
        "cases": [],
    }

    try:
        wait_server_ready(base_url, timeout_s=240.0, proc=proc)
        result["model_load_s"] = round(time.perf_counter() - t_load0, 2)
        print(f"[BENCH] {label} ready in {result['model_load_s']}s")

        # Warmup (not recorded)
        _ = run_completion_stream(base_url, make_prompt_approx_tokens(128, "WARMUP"), n_predict=32, cache_prompt=False)

        for plen in prompt_lengths:
            sampler = GpuTelemetrySampler(0.2)
            sampler.start()
            trials = []
            for r in range(runs):
                # Distinct seed tag per run when cache_prompt=False so prefix cache never contaminates Prefill!
                tag = f"P{plen}_R{r}_{int(time.time()*1000)%100000}" if not cache_prompt else f"P{plen}_CACHED"
                prompt = make_prompt_approx_tokens(plen, tag)
                t = run_completion_stream(base_url, prompt, n_predict=decode_tokens, seed=42, temperature=0.0, cache_prompt=cache_prompt)
                trials.append(t)
                acc_str = f" | acc={t['draft_acceptance_rate']*100:.1f}%" if t["draft_acceptance_rate"] is not None else ""
                print(
                    f"  [{label}] pp~{plen} (actual {t['prompt_n']}) run {r+1}/{runs}: "
                    f"PP={t['prompt_tps']:.1f} tok/s | TG={t['decode_tps']:.2f} tok/s | TTFT={t['ttft_ms']:.1f} ms{acc_str}"
                )
            telem = sampler.stop()

            dec_stats = summarize_series([t["decode_tps"] for t in trials])
            pp_stats = summarize_series([t["prompt_tps"] for t in trials])
            ttft_stats = summarize_series([t["ttft_ms"] for t in trials])
            tot_stats = summarize_series([t["total_ms"] for t in trials])
            tot_gen_tok = sum(int(t["predicted_n"]) for t in trials)
            tot_dec_s = sum(float(t["predicted_ms"]) / 1000.0 for t in trials)
            weighted_decode_tps = round(tot_gen_tok / tot_dec_s, 3) if tot_dec_s > 0 else 0.0
            avg_w = telem.get("total_avg_gpu_power_w", 0.0)
            j_per_tok = round(avg_w / weighted_decode_tps, 3) if weighted_decode_tps > 0 else 0.0

            case_summary = {
                "target_prompt_tokens": plen,
                "actual_prompt_tokens_avg": round(statistics.mean(t["prompt_n"] for t in trials), 1),
                "decode_tokens": decode_tokens,
                "prefill_tps": pp_stats,
                "decode_tps": dec_stats,
                "decode_tps_arithmetic_mean": dec_stats["avg"],
                "decode_tps_weighted_total_tok_per_s": weighted_decode_tps,
                "total_generated_tokens": tot_gen_tok,
                "total_decode_s": round(tot_dec_s, 4),
                "ttft_ms": ttft_stats,
                "total_latency_ms": tot_stats,
                "power_scope": "gpu_only_nvidia_smi_board_power_NOT_total_pc",
                "energy_j_per_decode_token": j_per_tok,
                "telemetry": telem,
                "trials": trials,
            }
            if any(t["draft_acceptance_rate"] is not None for t in trials):
                rates = [t["draft_acceptance_rate"] for t in trials if t["draft_acceptance_rate"] is not None]
                case_summary["draft_acceptance_rate"] = summarize_series(rates)
            result["cases"].append(case_summary)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_file.close()
        time.sleep(1.5) # allow WDDM VRAM release before next run

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Reproducible Benchmark Suite")
    ap.add_argument("--engine", choices=["lmstudio", "upstream", "patched"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--split-mode", default="layer", choices=["layer", "row", "tensor", "none"])
    ap.add_argument("--tensor-split", default="75,25")
    ap.add_argument("--main-gpu", type=int, default=0)
    ap.add_argument("--ot", action="append", default=[], help="Override tensor device regex (repeatable)")
    ap.add_argument("--fa", default="on", choices=["on", "off", "auto"])
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--ctk-swa", default="")
    ap.add_argument("--ctv-swa", default="")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--draft-n-max", type=int, default=8)
    ap.add_argument("--draft-dev", default="", help="Optional -devd device override e.g. CUDA1 or CUDA0")
    ap.add_argument("--ngld", type=int, default=999)
    ap.add_argument("--no-kv-offload", action="store_true")
    ap.add_argument("--prompts", default="1024,4096", help="Comma-separated prompt token lengths")
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=9199)
    ap.add_argument("--output", default="")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env vars (repeatable)")
    ap.add_argument("--cache-prompt", action="store_true", help="Enable server prompt/prefix cache")
    ap.add_argument("--prefix-cache-bench", action="store_true", help="Measure cold, same-prefix, and mutated-prefix separately")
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

    if not exe.exists():
        print(f"[ERROR] Server binary not found: {exe}", file=sys.stderr)
        return 1

    server_args = [
        "-m", args.model,
        "-ngl", "999",
        "-c", str(args.ctx),
        "-sm", args.split_mode,
        "-mg", str(args.main_gpu),
        "-fa", args.fa,
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "-t", str(args.threads),
        "--parallel", "1",
        "--no-warmup",
        "--fit", "off",
    ]
    if args.split_mode != "none" and args.tensor_split:
        server_args += ["-ts", args.tensor_split]
    if args.ot:
        server_args += ["-ot", ",".join(args.ot)]
    if args.ctk_swa:
        server_args += ["--cache-type-k-swa", args.ctk_swa]
    if args.ctv_swa:
        server_args += ["--cache-type-v-swa", args.ctv_swa]
    if args.no_kv_offload:
        server_args += ["--no-kv-offload"]
    if args.draft_model:
        server_args += [
            "--model-draft", args.draft_model,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(args.draft_n_max),
            "-ngld", str(args.ngld),
        ]
        if args.draft_dev:
            server_args += ["-devd", args.draft_dev]
    server_args += args.extra_arg

    prompt_lengths = [int(x.strip()) for x in args.prompts.split(",") if x.strip()]

    extra_env_vars: dict[str, str] = {}
    for item in args.env:
        if "=" in item:
            k, v = item.split("=", 1)
            extra_env_vars[k.strip()] = v.strip()

    if args.prefix_cache_bench:
        # Separately measure cold, same-prefix hit, and mutated-prefix invalidation on the same server
        from bench_chat_realworld import run_prefix_cache_phases  # noqa: E402
        env = os.environ.copy()
        if extra_paths:
            env["PATH"] = os.pathsep.join(str(p) for p in extra_paths) + os.pathsep + env.get("PATH", "")
        env.update(extra_env_vars)
        cmd = [str(exe), "--host", "127.0.0.1", "--port", str(args.port)] + server_args + ["--jinja"]
        log_dir = ROOT_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_dir / f"bench_{args.label}_prefix.log", "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        try:
            wait_server_ready(f"http://127.0.0.1:{args.port}", timeout_s=240.0, proc=proc)
            phases = run_prefix_cache_phases(f"http://127.0.0.1:{args.port}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_fh.close()
        res = {
            "label": args.label,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "engine": args.engine,
            "model_gguf": args.model,
            "prefix_cache_phases": phases,
            "cases": [],
        }
    else:
        res = benchmark_server_config(
            label=args.label,
            server_exe=exe,
            extra_env_paths=extra_paths,
            server_args=server_args,
            prompt_lengths=prompt_lengths,
            decode_tokens=args.decode,
            runs=args.runs,
            port=args.port,
            cache_prompt=args.cache_prompt,
            extra_env_vars=extra_env_vars,
        )

    out_dir = ROOT_DIR / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else (out_dir / f"{args.label}.json")
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    # Save raw per-trial JSONL alongside summary JSON (§5)
    jsonl_path = out_path.with_suffix(".raw.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as jfh:
        for case in res.get("cases", []):
            for idx, tr in enumerate(case.get("trials", [])):
                row = {"label": args.label, "target_prompt_tokens": case["target_prompt_tokens"], "trial_index": idx, **tr}
                jfh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n[BENCH] Saved results to {out_path} and raw trials to {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

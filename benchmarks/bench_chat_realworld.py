#!/usr/bin/env python3
"""
NINE-Core Real-World Chat & Task Benchmark (benchmarks/bench_chat_realworld.py)

Upgraded for §5 methodological rigor:
  - Workloads: Japanese technical explanation, Python implementation, C++20/CUDA,
    OpenSCAD parametric modification, and Multi-turn Mock-Tool Calling!
  - Evaluates task validity on EVERY trial (reusing `benchmarks/verify_quality.py`
    validators); fast-but-invalid outputs are counted in `failure_rate`, and primary
    metrics include `success_rate`, `failure_rate`, and `time_to_valid_outcome_ms`!
  - Warmup followed by `--runs 5` (default 5) with alternating task order per round.
  - Strictly separates:
      * `per_task_stats[task]` (repeated-trial distribution per single task)
      * `cross_task_summary` (aggregate across distinct tasks — never conflated!)
  - Reports BOTH arithmetic mean of per-trial tok/s AND weighted aggregate
    `total_generated_tokens / total_decode_s`!
  - Explicitly labels `power_scope: "gpu_only_nvidia_smi_board_power_NOT_total_pc"`,
    `comparison_type` (`end_to_end_vs_lmstudio` vs `single_factor_ablation`),
    `prefix_cache_phases` (`cold`, `same_prefix`, `mutated_prefix`), and writes
    raw per-trial JSONL (`<output>.raw.jsonl`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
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
from verify_quality import (  # noqa: E402
    run_agentic_mock_tool_workflow,
    validate_cpp20_code,
    validate_openscad_code,
    validate_python_code,
)

REALWORLD_WORKLOADS: list[dict[str, Any]] = [
    {
        "task": "ja_tech",
        "kind": "chat",
        "prompt": (
            "RTX 4070 Ti SUPER (16GB, 672 GB/s) と RTX 3060 (12GB, 360 GB/s, PCIe Gen4 x4) の非対称マルチGPU構成で "
            "30B LLM を高速推論するための設計ポイントを、メモリ帯域・PCIe転送・投機デコードの観点から日本語で簡潔に解説してください。"
        ),
    },
    {
        "task": "python_code",
        "kind": "chat",
        "prompt": (
            "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number "
            "(fib(0)=0, fib(1)=1, fib(10)=55) using an iterative loop. Code only, no prose."
        ),
    },
    {
        "task": "cpp20_code",
        "kind": "chat",
        "prompt": (
            "Write ONLY a concise C++20 function `float dot_product(std::span<const float> a, std::span<const float> b)` "
            "computing the inner product over `std::min(a.size(), b.size())`. Code only."
        ),
    },
    {
        "task": "openscad_edit",
        "kind": "chat",
        "prompt": (
            "Modify the following OpenSCAD plate so it has `width=40`, `depth=20`, `thickness=4`, "
            "and a centered M3 through-hole (`hole_d=3.4`) cutting cleanly through the full thickness. Code only.\n"
            "```openscad\nwidth=30; depth=15; thickness=3;\ncube([width, depth, thickness], center=true);\n```"
        ),
    },
    {
        "task": "multiturn_tool_calling",
        "kind": "agentic_mock_tool",
        "prompt": "",
    },
]


def evaluate_task_output(
    task: str,
    text: str,
    *,
    reasoning_only: bool = False,
) -> tuple[bool, dict[str, Any]]:
    stripped = text.strip()
    if reasoning_only or not stripped:
        reason = "reasoning_only_empty_content" if reasoning_only else "empty_content"
        return False, {"passed": False, "reasoning_only": bool(reasoning_only), "failure_reason": reason}
    if task == "ja_tech":
        has_ja = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", stripped))
        ok = has_ja and len(stripped) >= 40
        return ok, {"tier": "smoke", "passed": ok, "reasoning_only": False, "has_ja": has_ja, "chars": len(stripped)}
    if task == "python_code":
        r = validate_python_code(stripped)
        ok = bool(r["functional_passed"])
        return ok, {"tier": "functional", "passed": ok, "reasoning_only": False, **r}
    if task == "cpp20_code":
        r = validate_cpp20_code(stripped)
        ok = bool(r["functional_passed"])
        return ok, {"tier": "functional", "passed": ok, "reasoning_only": False, **r}
    if task == "openscad_edit":
        r = validate_openscad_code(stripped)
        ok = bool(r["functional_passed"])
        return ok, {"tier": "functional", "passed": ok, "reasoning_only": False, **r}
    return bool(stripped), {"tier": "smoke", "passed": bool(stripped), "reasoning_only": False}


def aggregate_realworld_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes separated per-task distributions, cross-task summary, weighted tok/s, and failure rate."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        by_task.setdefault(str(t["task"]), []).append(t)

    per_task_stats: dict[str, Any] = {}
    for task, rows in by_task.items():
        valid_rows = [r for r in rows if r.get("valid_outcome")]
        tot_tok = sum(int(r.get("predicted_n") or 0) for r in rows)
        tot_dec_s = sum(float(r.get("predicted_ms") or 0.0) / 1000.0 for r in rows)
        weighted_tps = round(tot_tok / tot_dec_s, 3) if tot_dec_s > 0 else 0.0
        dec_vals = [float(r["decode_tps"]) for r in rows if r.get("decode_tps") is not None]
        ttft_vals = [float(r["ttft_ms"]) for r in rows if r.get("ttft_ms") is not None]
        valid_lat_vals = [float(r["total_ms"]) for r in valid_rows if r.get("total_ms") is not None]
        per_task_stats[task] = {
            "trials": len(rows),
            "success_count": len(valid_rows),
            "success_rate": round(len(valid_rows) / len(rows), 4) if rows else 0.0,
            "failure_rate": round(1.0 - (len(valid_rows) / len(rows)), 4) if rows else 1.0,
            "decode_tps_distribution": summarize_series(dec_vals),
            "decode_tps_arithmetic_mean": summarize_series(dec_vals)["avg"],
            "decode_tps_weighted_total_tok_per_s": weighted_tps,
            "ttft_ms_distribution": summarize_series(ttft_vals),
            "time_to_valid_outcome_ms": summarize_series(valid_lat_vals),
        }

    all_valid = [r for r in trials if r.get("valid_outcome")]
    tot_tok_all = sum(int(r.get("predicted_n") or 0) for r in trials)
    tot_dec_s_all = sum(float(r.get("predicted_ms") or 0.0) / 1000.0 for r in trials)
    dec_all = [float(r["decode_tps"]) for r in trials if r.get("decode_tps") is not None]
    ttft_all = [float(r["ttft_ms"]) for r in trials if r.get("ttft_ms") is not None]
    valid_ms_all = [float(r["total_ms"]) for r in all_valid if r.get("total_ms") is not None]
    acc_all = [float(r["draft_acceptance_rate"]) for r in trials if r.get("draft_acceptance_rate") is not None]

    cross_task_summary = {
        "note": "Cross-task aggregate over heterogeneous workloads; inspect per_task_stats for repeated-trial stability.",
        "total_trials": len(trials),
        "distinct_tasks": len(by_task),
        "overall_success_rate": round(len(all_valid) / len(trials), 4) if trials else 0.0,
        "overall_failure_rate": round(1.0 - (len(all_valid) / len(trials)), 4) if trials else 1.0,
        "decode_tps_arithmetic_mean": summarize_series(dec_all)["avg"],
        "decode_tps_weighted_total_tok_per_s": round(tot_tok_all / tot_dec_s_all, 3) if tot_dec_s_all > 0 else 0.0,
        "total_generated_tokens": tot_tok_all,
        "total_decode_s": round(tot_dec_s_all, 4),
        "decode_tps": summarize_series(dec_all),
        "ttft_ms": summarize_series(ttft_all),
        "time_to_valid_outcome_ms": summarize_series(valid_ms_all),
        "draft_acceptance_rate": summarize_series(acc_all) if acc_all else None,
    }
    return {
        "per_task_stats": per_task_stats,
        "cross_task_summary": cross_task_summary,
    }


def run_chat_stream(
    base_url: str,
    prompt: str,
    max_tokens: int = 256,
    reasoning_effort: str = "low",
    cache_prompt: bool = False,
    reasoning_budget: int | None = None,
) -> dict[str, Any]:
    eff_low = reasoning_effort.strip().lower()
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "reasoning_effort": eff_low,
    }
    if reasoning_budget is not None:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first_visible: float | None = None
    timings: dict[str, Any] = {}
    chunks_seen = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None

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
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = str(fr)
                delta = choices[0].get("delta") or {}
                c_tok = delta.get("content") or ""
                r_tok = delta.get("reasoning_content") or ""
                if c_tok or r_tok:
                    if t_first_visible is None:
                        t_first_visible = time.perf_counter()
                    chunks_seen += 1
                    if c_tok:
                        content_parts.append(c_tok)
                    if r_tok:
                        reasoning_parts.append(r_tok)
            if obj.get("timings"):
                timings = obj["timings"]

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((t_first_visible - t0) * 1000.0) if t_first_visible else total_ms

    pred_n = int(timings.get("predicted_n", chunks_seen))
    pred_ms = float(timings.get("predicted_ms", max(total_ms - ttft_ms, 1e-3)))
    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    pred_tps = float(timings.get("predicted_per_second", (pred_n / (pred_ms / 1000.0)) if pred_ms > 0 else 0.0))
    prompt_tps = float(timings.get("prompt_per_second", (prompt_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0))
    draft_n = int(timings.get("draft_n", 0))
    draft_acc = int(timings.get("draft_n_accepted", 0))
    # FIX-02: Never fall back to internal reasoning_parts when assistant content is empty!
    content_text = "".join(content_parts).strip()
    reasoning_text = "".join(reasoning_parts).strip()
    reasoning_only = bool(not content_text and reasoning_text)
    full_text = content_text
    return {
        "observation_point": "client_stream",
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 2),
        "prompt_tps": round(prompt_tps, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "decode_tps": round(pred_tps, 2),
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_acceptance_rate": round(draft_acc / draft_n, 4) if draft_n > 0 else None,
        "finish_reason": finish_reason,
        "reasoning_only": reasoning_only,
        "reasoning_chars": len(reasoning_text),
        "full_text": full_text,
        "preview": full_text[:160],
    }


def run_prefix_cache_phases(base_url: str, max_tokens: int = 64) -> dict[str, Any]:
    """Separately measures Cold, Same-Prefix Hit, and Mutated-Prefix Invalidation."""
    shared_prefix = (
        "SYSTEM SPEC ARCHIVE: Asymmetric Dual-GPU LLM Engine (RTX 4070 Ti SUPER 16GB sm_89 + "
        "RTX 3060 12GB sm_86 PCIe Gen4 x4, Core Ultra 9 285K). "
    ) * 140
    p_cold = shared_prefix + "\nQuestion A: List the two GPU models in one short sentence."
    p_same = shared_prefix + "\nQuestion B: What PCIe link width does RTX 3060 use?"
    p_mutated = "MUTATED_HEADER_INVALIDATING_PREFIX\n" + shared_prefix + "\nQuestion C: Summarize in one sentence."

    cold = run_chat_stream(base_url, p_cold, max_tokens=max_tokens, cache_prompt=True)
    same = run_chat_stream(base_url, p_same, max_tokens=max_tokens, cache_prompt=True)
    mutated = run_chat_stream(base_url, p_mutated, max_tokens=max_tokens, cache_prompt=True)
    for d in (cold, same, mutated):
        d.pop("full_text", None)
    return {
        "cold_first_run": cold,
        "same_prefix_hit": same,
        "mutated_prefix_invalidation": mutated,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Real-World Chat & Task Benchmark (§5)")
    ap.add_argument("--engine", choices=["lmstudio", "upstream", "patched"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--comparison-type", choices=["end_to_end_vs_lmstudio", "single_factor_ablation"], default="single_factor_ablation")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--split-mode", default="tensor", choices=["layer", "tensor", "none"])
    ap.add_argument("--tensor-split", default="65,35")
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--ctk-swa", default="")
    ap.add_argument("--ctv-swa", default="")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--draft-n-max", type=int, default=8)
    ap.add_argument("--draft-dev", default="CUDA1")
    ap.add_argument("--ngld", type=int, default=999)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=5, help="Repeated alternating rounds after warmup (default 5)")
    ap.add_argument("--port", type=int, default=9198)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--include-prefix-cache", action="store_true")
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

        # Warmup (unrecorded)
        _ = run_chat_stream(base_url, "Hello, reply with OK.", max_tokens=16)

        sampler = GpuTelemetrySampler(0.2)
        sampler.start()
        trials: list[dict[str, Any]] = []

        for rnd in range(args.runs):
            # Alternate task execution order across rounds to cancel thermal/cache drift
            order = list(REALWORLD_WORKLOADS) if (rnd % 2 == 0) else list(reversed(REALWORLD_WORKLOADS))
            for item in order:
                tag = item["task"]
                if item["kind"] == "agentic_mock_tool":
                    t_mt0 = time.perf_counter()
                    mt_timings: list[dict[str, Any]] = []

                    def _mt_chat(msgs: list[dict[str, Any]], tdefs: list[dict[str, Any]]) -> dict[str, Any]:
                        payload = {
                            "messages": msgs,
                            "tools": tdefs,
                            "tool_choice": "auto",
                            "temperature": 0.0,
                            "top_k": 1,
                            "seed": 42,
                            "max_tokens": args.max_tokens,
                            "cache_prompt": False,
                            "chat_template_kwargs": {"reasoning_effort": "low"},
                        }
                        req = urllib.request.Request(
                            f"{base_url}/v1/chat/completions",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=240) as resp:
                            res_j = json.loads(resp.read().decode("utf-8"))
                            if isinstance(res_j.get("timings"), dict):
                                mt_timings.append(res_j["timings"])
                            return res_j

                    mt_res = run_agentic_mock_tool_workflow(_mt_chat)
                    tot_ms = round((time.perf_counter() - t_mt0) * 1000.0, 2)
                    pred_n = sum(int(t.get("predicted_n") or 0) for t in mt_timings)
                    pred_ms = sum(float(t.get("predicted_ms") or 0.0) for t in mt_timings)
                    prompt_n = sum(int(t.get("prompt_n") or 0) for t in mt_timings)
                    dec_tps = round(pred_n / (pred_ms / 1000.0), 2) if pred_ms > 0 else 0.0
                    row = {
                        "round": rnd,
                        "task": tag,
                        "prompt_n": prompt_n,
                        "predicted_n": pred_n,
                        "predicted_ms": round(pred_ms, 2),
                        "decode_tps": dec_tps,
                        "ttft_ms": None,
                        "total_ms": tot_ms,
                        "draft_acceptance_rate": None,
                        "valid_outcome": bool(mt_res["passed"]),
                        "validation": mt_res,
                        "preview": mt_res.get("final_preview", ""),
                    }
                else:
                    r = run_chat_stream(base_url, item["prompt"], max_tokens=args.max_tokens, cache_prompt=False)
                    ok_val, val_meta = evaluate_task_output(
                        tag,
                        r.pop("full_text", ""),
                        reasoning_only=bool(r.get("reasoning_only")),
                    )
                    row = {
                        "round": rnd,
                        "task": tag,
                        **r,
                        "valid_outcome": ok_val,
                        "validation": val_meta,
                    }
                trials.append(row)
                print(
                    f"  [{args.label}] r{rnd+1}/{args.runs} {tag:22s}: TG={row['decode_tps']:6.2f} tok/s | "
                    f"tot={row['total_ms']:7.1f} ms | valid={row['valid_outcome']}"
                )

        telem = sampler.stop()
        prefix_phases = run_prefix_cache_phases(base_url) if args.include_prefix_cache else None
        agg = aggregate_realworld_trials(trials)
        cs = agg["cross_task_summary"]
        avg_w = telem.get("total_avg_gpu_power_w", 0.0)
        weighted_tps = cs["decode_tps_weighted_total_tok_per_s"]

        out = {
            "label": args.label,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "comparison_type": args.comparison_type,
            "engine": args.engine,
            "model_gguf": args.model,
            "chat_template": "jinja_native_reasoning_low",
            "sampling": {"temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": args.max_tokens},
            "cache_prompt_mode": "off_for_main_tasks",
            "runs_per_task": args.runs,
            "alternating_order": True,
            "env_vars": env_vars,
            "server_args": s_args,
            "model_load_s": load_s,
            "power_scope": "gpu_only_nvidia_smi_board_power_NOT_total_pc",
            "energy_j_per_decode_token": round(avg_w / weighted_tps, 3) if weighted_tps > 0 else 0.0,
            "per_task_stats": agg["per_task_stats"],
            "cross_task_summary": cs,
            # Backward-compatible top-level summary fields for GUI
            "decode_tps": cs["decode_tps"],
            "ttft_ms": cs["ttft_ms"],
            "total_latency_ms": cs["time_to_valid_outcome_ms"],
            "draft_acceptance_rate": cs["draft_acceptance_rate"],
            "prefix_cache_phases": prefix_phases,
            "telemetry": telem,
            "trials": trials,
        }
        out_path = ROOT_DIR / "benchmarks" / "results" / f"chat_{args.label}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        jsonl_path = out_path.with_suffix(".raw.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as jfh:
            for tr in trials:
                jfh.write(json.dumps({"label": args.label, **tr}, ensure_ascii=False) + "\n")
        print(
            f"==> [{args.label}] SUMMARY: weighted={weighted_tps:.2f} tok/s (arith_mean={cs['decode_tps_arithmetic_mean']:.2f}) | "
            f"success_rate={cs['overall_success_rate']*100:.1f}% | GPU-only Energy={out['energy_j_per_decode_token']:.2f} J/tok"
        )
        print(f"Saved: {out_path} & {jsonl_path}")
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

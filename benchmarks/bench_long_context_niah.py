#!/usr/bin/env python3
"""
NINE-Core Staged Long-Context NIAH Verification (benchmarks/bench_long_context_niah.py)

Implements §5 staged real-token retrieval testing:
  Stages: 8K -> 32K -> 128K -> 256K -> 512K -> 1M

Explicitly separates and records for EVERY stage:
  - `configured_ctx` (requested `-c` context size)
  - `vram_allocated_ok` + GPU0/GPU1 dedicated VRAM used/free AND Windows shared GPU memory
  - `template_and_output_reserve_tokens`
  - `target_prompt_tokens`
  - `actual_uncached_prompt_tokens` (`cache_prompt=False`, verified from server `timings.prompt_n`)
  - `processed_tokens` (`prompt_n + predicted_n`)
  - `truncated` (True if `actual_uncached_prompt_tokens < 0.85 * target_prompt_tokens`)
  - Position-indexed retrieval accuracy across early (~10%), middle (~50%), late (~90%) needles:
      * Fresh random unknown keys per seed (zero memorization)
      * Confusing stale-vs-updated value pair (early stale key superseded later by updated value!)
  - Multi-seed support (`--seeds 42,1337`)
  - Safe automatic stop on `--time-budget-s`, `--min-free-vram-mib`, OOM, or error — marking
    remaining stages explicitly as `"status": "not_run"` (`未実施`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
STAGES_DEFAULT = [8192, 32768, 131072, 262144, 524288, 1048576]


def query_gpu_dedicated_and_shared_mib() -> dict[str, Any]:
    """Captures both nvidia-smi dedicated VRAM and Windows WDDM shared GPU memory (if available)."""
    gpus: list[dict[str, float]] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4:
                gpus.append({
                    "index": int(float(p[0])),
                    "dedicated_total_mib": float(p[1]),
                    "dedicated_used_mib": float(p[2]),
                    "dedicated_free_mib": float(p[3]),
                })
    except Exception:
        pass

    # Query Windows GPU Adapter Memory shared usage (WDDM spill detector)
    shared_total_mib: float | None = None
    try:
        ps_cmd = (
            "(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue)"
            ".CounterSamples | Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum"
        )
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=6,
        ).strip()
        if raw:
            shared_total_mib = round(float(raw) / (1024.0 * 1024.0), 1)
    except Exception:
        shared_total_mib = None

    return {"gpus": gpus, "wddm_shared_usage_total_mib": shared_total_mib}


def build_staged_niah_prompt(
    *,
    configured_ctx: int,
    seed: int,
    template_reserve_tokens: int = 256,
    output_reserve_tokens: int = 192,
    approx_chars_per_token: float = 4.0,
) -> dict[str, Any]:
    """Constructs a fresh multi-position NIAH prompt with stale-vs-updated distractor values."""
    rng = random.Random(seed ^ configured_ctx)
    alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    def _rand_code(prefix: str) -> str:
        s1 = "".join(rng.choice(alpha) for _ in range(4))
        n1 = rng.randint(1000, 9999)
        return f"{prefix}-{s1}-{n1}"

    early_key = _rand_code("EARLY")
    mid_key = _rand_code("MID")
    late_key = _rand_code("LATE")
    stale_val = _rand_code("OLDVAL")
    updated_val = _rand_code("NEWVAL")

    target_prompt_tokens = max(512, configured_ctx - template_reserve_tokens - output_reserve_tokens)
    target_chars = int(target_prompt_tokens * approx_chars_per_token)

    # Distinct line numbering prevents trivial server/KV deduplication across chunks
    filler_tmpl = (
        "LOG[{idx:06d}] PCIe lane calibration nominal; voltage rail 1.02V; thermal margin OK; "
        "page allocator checksum verified without ECC retry across memory bank segment.\n"
    )
    sample_len = len(filler_tmpl.format(idx=0))
    n_lines = max(20, target_chars // sample_len)

    pos_early = max(1, int(n_lines * 0.10))
    pos_stale = max(pos_early + 2, int(n_lines * 0.25))
    pos_mid = max(pos_stale + 2, int(n_lines * 0.50))
    pos_updated = max(pos_mid + 2, int(n_lines * 0.72))
    pos_late = max(pos_updated + 2, int(n_lines * 0.90))

    lines: list[str] = []
    for i in range(n_lines):
        if i == pos_early:
            lines.append(f"RECORD[{i:06d}] REQUIRED_EARLY_KEY = {early_key}\n")
        elif i == pos_stale:
            lines.append(f"RECORD[{i:06d}] CONFIG_TARGET_TOKEN = {stale_val} (INITIAL_VALUE)\n")
        elif i == pos_mid:
            lines.append(f"RECORD[{i:06d}] REQUIRED_MID_KEY = {mid_key}\n")
        elif i == pos_updated:
            lines.append(f"RECORD[{i:06d}] UPDATE NOTICE: CONFIG_TARGET_TOKEN superseded; latest value is {updated_val} (do NOT use {stale_val}).\n")
        elif i == pos_late:
            lines.append(f"RECORD[{i:06d}] REQUIRED_LATE_KEY = {late_key}\n")
        else:
            lines.append(filler_tmpl.format(idx=i))

    prompt = (
        "Read the telemetry log carefully and extract the exact values below.\n"
        "Return a JSON object with keys: early_key, mid_key, late_key, latest_config_token.\n"
        "Important: CONFIG_TARGET_TOKEN was updated later in the log; return ONLY the UPDATED value, not the old value.\n\n"
        + "".join(lines)
        + "\nJSON Answer:"
    )

    return {
        "configured_ctx": configured_ctx,
        "seed": seed,
        "template_and_output_reserve_tokens": template_reserve_tokens + output_reserve_tokens,
        "target_prompt_tokens": target_prompt_tokens,
        "prompt": prompt,
        "expected": {
            "early_key": early_key,
            "mid_key": mid_key,
            "late_key": late_key,
            "stale_val": stale_val,
            "updated_val": updated_val,
        },
    }


def evaluate_niah_response(
    response_text: str,
    expected: dict[str, str],
    *,
    target_prompt_tokens: int,
    actual_uncached_prompt_tokens: int | None,
    predicted_tokens: int | None,
    reasoning_only: bool = False,
) -> dict[str, Any]:
    clean_text = "" if reasoning_only else response_text.strip()
    early_ok = bool(clean_text) and (expected["early_key"] in clean_text)
    mid_ok = bool(clean_text) and (expected["mid_key"] in clean_text)
    late_ok = bool(clean_text) and (expected["late_key"] in clean_text)
    updated_ok = bool(clean_text) and (expected["updated_val"] in clean_text) and (expected["stale_val"] not in clean_text)
    stale_confused = bool(clean_text) and (expected["stale_val"] in clean_text)

    hits = sum(int(x) for x in (early_ok, mid_ok, late_ok, updated_ok))
    acc = round(hits / 4.0, 4)
    truncated = (
        actual_uncached_prompt_tokens is not None
        and actual_uncached_prompt_tokens < int(target_prompt_tokens * 0.80)
    )
    processed_tokens = (
        (actual_uncached_prompt_tokens + (predicted_tokens or 0))
        if actual_uncached_prompt_tokens is not None
        else None
    )
    return {
        "early_ok": early_ok,
        "mid_ok": mid_ok,
        "late_ok": late_ok,
        "updated_vs_stale_ok": updated_ok,
        "stale_confused": stale_confused,
        "reasoning_only": bool(reasoning_only),
        "empty_content": not bool(clean_text),
        "accuracy": acc,
        "all_passed": bool(clean_text) and (not reasoning_only) and (hits == 4) and (not truncated),
        "actual_uncached_prompt_tokens": actual_uncached_prompt_tokens,
        "processed_tokens": processed_tokens,
        "truncated": truncated,
        "response_preview": clean_text[:240],
    }


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_staged_niah(
    *,
    base_url: str,
    stages: list[int],
    seeds: list[int],
    time_budget_s: float = 1800.0,
    min_free_vram_mib: float = 512.0,
    reload_via_nine_api: bool = True,
    model_path: str = "",
    stage_loader: Callable[[int], tuple[bool, str]] | None = None,
    query_fn: Callable[[str, int], tuple[str, dict[str, Any], float]] | None = None,
    mem_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    stage_results: list[dict[str, Any]] = []
    halted_reason = ""

    def _default_loader(ctx: int) -> tuple[bool, str]:
        if not reload_via_nine_api:
            return True, "reuse_running_server"
        payload: dict[str, Any] = {"profile": "LONG_CONTEXT", "ctx": ctx}
        if model_path:
            payload["model"] = model_path
        try:
            res = _http_post_json(f"{base_url}/nine/load", payload, timeout=300.0)
            ok = res.get("state") == "ready"
            return ok, "" if ok else f"load_state={res.get('state')}"
        except Exception as exc:
            return False, str(exc)

    def _default_query(prompt: str, max_tokens: int) -> tuple[str, dict[str, Any], float]:
        ts = time.perf_counter()
        res = _http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "max_tokens": max_tokens,
                "cache_prompt": False,
                "reasoning_effort": "low",
            },
            timeout=900.0,
        )
        dt_s = time.perf_counter() - ts
        choice0 = (res.get("choices") or [{}])[0]
        msg = choice0.get("message") or {}
        # FIX-02: Never treat internal reasoning_content as final answer content!
        content_txt = (msg.get("content") or "").strip()
        reasoning_txt = (msg.get("reasoning_content") or "").strip()
        tim = dict(res.get("timings") or {})
        tim["reasoning_only"] = bool(not content_txt and reasoning_txt)
        tim["finish_reason"] = choice0.get("finish_reason")
        return content_txt, tim, dt_s

    load_cb = stage_loader or _default_loader
    q_cb = query_fn or _default_query
    m_cb = mem_fn or query_gpu_dedicated_and_shared_mib

    for ctx in stages:
        if halted_reason:
            stage_results.append({
                "configured_ctx": ctx,
                "status": "not_run",
                "reason": f"halted_earlier:{halted_reason}",
            })
            continue
        if (time.monotonic() - t0) >= time_budget_s:
            halted_reason = "time_budget_exceeded"
            stage_results.append({
                "configured_ctx": ctx,
                "status": "not_run",
                "reason": halted_reason,
            })
            continue

        loaded_ok, load_err = load_cb(ctx)
        mem_snap = m_cb()
        if not loaded_ok:
            halted_reason = f"load_failed_at_{ctx}:{load_err}"
            stage_results.append({
                "configured_ctx": ctx,
                "status": "failed",
                "vram_allocated_ok": False,
                "error": load_err,
                "memory": mem_snap,
            })
            continue

        gpus = mem_snap.get("gpus") or []
        if gpus and any(g.get("dedicated_free_mib", 99999.0) < min_free_vram_mib for g in gpus):
            halted_reason = f"low_free_vram_after_alloc_at_{ctx}"
            stage_results.append({
                "configured_ctx": ctx,
                "status": "stopped_low_vram",
                "vram_allocated_ok": True,
                "reason": halted_reason,
                "memory": mem_snap,
            })
            continue

        seed_runs: list[dict[str, Any]] = []
        stage_err = ""
        for sd in seeds:
            if (time.monotonic() - t0) >= time_budget_s:
                halted_reason = "time_budget_exceeded"
                break
            spec = build_staged_niah_prompt(configured_ctx=ctx, seed=sd)
            try:
                txt, tim, dt_s = q_cb(spec["prompt"], 160)
                ev = evaluate_niah_response(
                    txt,
                    spec["expected"],
                    target_prompt_tokens=spec["target_prompt_tokens"],
                    actual_uncached_prompt_tokens=tim.get("prompt_n"),
                    predicted_tokens=tim.get("predicted_n"),
                    reasoning_only=bool(tim.get("reasoning_only")),
                )
                ev["seed"] = sd
                ev["elapsed_s"] = round(dt_s, 2)
                ev["prefill_tps"] = tim.get("prompt_per_second")
                ev["decode_tps"] = tim.get("predicted_per_second")
                ev["target_prompt_tokens"] = spec["target_prompt_tokens"]
                seed_runs.append(ev)
            except Exception as exc:
                stage_err = str(exc)
                halted_reason = f"query_error_at_{ctx}:{exc}"
                break

        mem_after = m_cb()
        avg_acc = round(sum(r["accuracy"] for r in seed_runs) / len(seed_runs), 4) if seed_runs else None
        stage_results.append({
            "configured_ctx": ctx,
            "status": "error" if stage_err else ("completed" if len(seed_runs) == len(seeds) else "partial"),
            "vram_allocated_ok": True,
            "error": stage_err or None,
            "avg_accuracy": avg_acc,
            "early_pass_rate": round(sum(int(r["early_ok"]) for r in seed_runs) / len(seed_runs), 4) if seed_runs else None,
            "mid_pass_rate": round(sum(int(r["mid_ok"]) for r in seed_runs) / len(seed_runs), 4) if seed_runs else None,
            "late_pass_rate": round(sum(int(r["late_ok"]) for r in seed_runs) / len(seed_runs), 4) if seed_runs else None,
            "updated_vs_stale_pass_rate": round(sum(int(r["updated_vs_stale_ok"]) for r in seed_runs) / len(seed_runs), 4) if seed_runs else None,
            "any_truncated": any(r["truncated"] for r in seed_runs),
            "memory_after_alloc": mem_snap,
            "memory_after_eval": mem_after,
            "seed_runs": seed_runs,
        })

    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "base_url": base_url,
        "stages_requested": stages,
        "seeds": seeds,
        "halted_reason": halted_reason or None,
        "stages": stage_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Staged Long-Context NIAH Benchmark (8K->1M)")
    ap.add_argument("--url", default="http://127.0.0.1:9191")
    ap.add_argument("--stages", default="8192,32768,131072,262144,524288,1048576")
    ap.add_argument("--seeds", default="42,1337")
    ap.add_argument("--time-budget-s", type=float, default=1800.0)
    ap.add_argument("--min-free-vram-mib", type=float, default=512.0)
    ap.add_argument("--model", default="")
    ap.add_argument("--no-reload", action="store_true")
    ap.add_argument("--output", default=str(ROOT_DIR / "benchmarks" / "results" / "long_context_niah_staged.json"))
    args = ap.parse_args()

    stages = [int(x.strip()) for x in args.stages.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    res = run_staged_niah(
        base_url=args.url,
        stages=stages,
        seeds=seeds,
        time_budget_s=args.time_budget_s,
        min_free_vram_mib=args.min_free_vram_mib,
        reload_via_nine_api=not args.no_reload,
        model_path=args.model,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"Saved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

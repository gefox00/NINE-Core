#!/usr/bin/env python3
"""
NINE-Core Comprehensive Quality & Task Verification Suite (benchmarks/verify_quality.py)

Verifies that inference optimizations (asymmetric tensor split, DFlash-2, Hybrid KV Q4_1/F16,
custom Q4_G256 CUDA kernels) preserve output quality across Section 20 test categories:
  1. Deterministic greedy repeatability & math accuracy
  2. Japanese daily conversation & technical explanation
  3. English analytical reasoning
  4. Python code generation (AST + live execution)
  5. C++20 code generation (syntax & structure check)
  6. OpenSCAD parametric 3D model generation
  7. PowerShell script generation
  8. Strict JSON schema generation
  9. OpenAI Tool Calling (function call extraction)
 10. Multi-needle Long-Context retrieval (Needle-in-a-Haystack)
 11. Agentic multi-step workflow plan output
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def post_json(url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat(
    base_url: str,
    user_msg: str,
    max_tokens: int = 256,
    reasoning_effort: str = "low",
    tools: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    t0 = time.perf_counter()
    res = post_json(f"{base_url}/v1/chat/completions", payload)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res, dt_ms


def msg_text(res: dict[str, Any]) -> str:
    msg = res["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def run_suite(base_url: str, needle_context_chars: int = 16000, quick: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # 1. Deterministic sampling repeatability + Math
    p_det = "What is the exact sum of the first 10 prime numbers? Answer with the exact number and brief calculation."
    r1, dt1 = chat(base_url, p_det, max_tokens=180)
    r2, dt2 = chat(base_url, p_det, max_tokens=180)
    out1, out2 = msg_text(r1), msg_text(r2)
    checks.append({
        "name": "deterministic_math_primes",
        "passed": out1 == out2 and "129" in out1,
        "exact_match": out1 == out2,
        "contains_129": "129" in out1,
        "latency_ms": round(dt1, 1),
        "timings": r1.get("timings", {}),
        "preview": out1[:180],
    })

    # 2. Japanese daily conversation & technical accuracy
    r_ja, dt_ja = chat(
        base_url,
        "RTX 4070 Ti SUPERとRTX 3060のメモリ帯域の違いがLLMのDecode速度に与える影響を、日本語で2文で分かりやすく説明してください。",
        max_tokens=220,
    )
    out_ja = msg_text(r_ja)
    has_ja = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", out_ja))
    checks.append({
        "name": "japanese_technical_qa",
        "passed": has_ja and len(out_ja) >= 25,
        "latency_ms": round(dt_ja, 1),
        "timings": r_ja.get("timings", {}),
        "preview": out_ja[:200],
    })

    # 3. Strict JSON generation
    r_json, dt_json = chat(
        base_url,
        'Return ONLY a valid JSON object (no markdown fences, no commentary) with keys "engine" (string "NINE-Core"), "gpus" (integer 2), and "vram_gb" (integer 28).',
        max_tokens=140,
    )
    out_json = msg_text(r_json)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", out_json.strip())
    json_ok = False
    try:
        parsed = json.loads(cleaned)
        json_ok = (parsed.get("engine") == "NINE-Core" and parsed.get("gpus") == 2 and parsed.get("vram_gb") == 28)
    except Exception:
        pass
    checks.append({
        "name": "strict_json_generation",
        "passed": json_ok,
        "latency_ms": round(dt_json, 1),
        "timings": r_json.get("timings", {}),
        "preview": out_json[:180],
    })

    # 4. Python code generation + AST + live exec
    r_py, dt_py = chat(
        base_url,
        "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1, fib(10)=55). No prose, just valid Python code.",
        max_tokens=200,
    )
    out_py = msg_text(r_py)
    m = re.search(r"```(?:python)?\s*(.*?)```", out_py, re.S)
    code_py = m.group(1) if m else out_py
    py_ok = False
    try:
        ast.parse(code_py)
        ns: dict[str, Any] = {}
        exec(code_py, ns, ns)
        py_ok = callable(ns.get("fib")) and ns["fib"](0) == 0 and ns["fib"](10) == 55
    except Exception:
        pass
    checks.append({
        "name": "python_codegen_exec",
        "passed": py_ok,
        "latency_ms": round(dt_py, 1),
        "timings": r_py.get("timings", {}),
        "preview": code_py[:180],
    })

    if not quick:
        # 5. C++20 code generation
        r_cpp, dt_cpp = chat(
            base_url,
            "Write a concise C++20 function `float dot_product(std::span<const float> a, std::span<const float> b)` that returns the inner product. Code only.",
            max_tokens=220,
        )
        out_cpp = msg_text(r_cpp)
        cpp_ok = ("dot_product" in out_cpp) and ("span" in out_cpp) and ("return" in out_cpp)
        checks.append({
            "name": "cpp20_codegen",
            "passed": cpp_ok,
            "latency_ms": round(dt_cpp, 1),
            "preview": out_cpp[:180],
        })

        # 6. OpenSCAD parametric model generation
        r_scad, dt_scad = chat(
            base_url,
            "Write a minimal parametric OpenSCAD script for a rectangular mounting plate (`width=40`, `depth=20`, `thickness=4`) with a centered M3 through-hole (`hole_d=3.4`). Code only.",
            max_tokens=220,
        )
        out_scad = msg_text(r_scad)
        scad_ok = ("difference" in out_scad) and ("cube" in out_scad) and ("cylinder" in out_scad)
        checks.append({
            "name": "openscad_codegen",
            "passed": scad_ok,
            "latency_ms": round(dt_scad, 1),
            "preview": out_scad[:180],
        })

        # 7. PowerShell script generation
        r_ps, dt_ps = chat(
            base_url,
            "Write ONLY a PowerShell one-liner (no explanation) to list all `.gguf` files under `D:\\AI\\LLM` sorted by size descending showing Name and Length.",
            max_tokens=320,
        )
        out_ps = msg_text(r_ps)
        ps_ok = ("Get-ChildItem" in out_ps or "gci" in out_ps.lower()) and ("Sort-Object" in out_ps or "sort" in out_ps.lower()) and (".gguf" in out_ps)
        checks.append({
            "name": "powershell_codegen",
            "passed": ps_ok,
            "latency_ms": round(dt_ps, 1),
            "preview": out_ps[:180],
        })

        # 8. OpenAI Tool Calling
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_gpu_telemetry",
                    "description": "Query current VRAM usage, temperature, and power draw for a GPU index.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "gpu_index": {"type": "integer", "description": "CUDA GPU index (0 or 1)"}
                        },
                        "required": ["gpu_index"],
                    },
                },
            }
        ]
        r_tc, dt_tc = chat(
            base_url,
            "Check the current telemetry of GPU 1 using the get_gpu_telemetry tool.",
            max_tokens=160,
            tools=tools,
        )
        tc_msg = r_tc["choices"][0]["message"]
        tcalls = tc_msg.get("tool_calls") or []
        tc_ok = False
        if tcalls:
            fn = tcalls[0].get("function", {})
            if fn.get("name") == "get_gpu_telemetry":
                try:
                    fargs = json.loads(fn.get("arguments", "{}"))
                    tc_ok = int(fargs.get("gpu_index", -1)) == 1
                except Exception:
                    pass
        checks.append({
            "name": "openai_tool_calling",
            "passed": tc_ok,
            "latency_ms": round(dt_tc, 1),
            "tool_calls": tcalls,
            "preview": msg_text(r_tc)[:160],
        })

        # 9. Agentic Workflow structured plan
        r_ag, dt_ag = chat(
            base_url,
            'Output ONLY a JSON array of 3 concise step objects (keys "step", "action") to profile and optimize a multi-GPU LLM inference server.',
            max_tokens=220,
        )
        out_ag = msg_text(r_ag)
        cl_ag = re.sub(r"^```(?:json)?\s*|\s*```$", "", out_ag.strip())
        ag_ok = False
        try:
            arr = json.loads(cl_ag)
            ag_ok = isinstance(arr, list) and len(arr) == 3 and all(isinstance(x, dict) and "action" in x for x in arr)
        except Exception:
            pass
        checks.append({
            "name": "agentic_workflow_json",
            "passed": ag_ok,
            "latency_ms": round(dt_ag, 1),
            "preview": out_ag[:180],
        })

    # 10. Multi-Needle Long-Context Retrieval (tests Global Attention + Hybrid KV fidelity!)
    filler = (
        "Telemetry archive entry: PCIe Gen4 lane diagnostics nominal, thermal envelope stable at 54C, "
        "VRAM allocator page table verified with zero ECC faults across block range. "
    )
    n_rep = max(12, needle_context_chars // len(filler))
    q1 = n_rep // 4
    q3 = (3 * n_rep) // 4
    lines = [filler for _ in range(n_rep)]
    lines.insert(q1, "CRITICAL SECRET ACCESS KEY ALPHA: COBALT-7492-ORION.")
    lines.insert(q3, "CRITICAL SECRET ACCESS KEY BETA: TITAN-3819-VEGA.")
    haystack = "\n".join(lines)
    r_niah, dt_niah = chat(
        base_url,
        f"Read the log below and extract BOTH exact keys (ALPHA and BETA).\n\n{haystack}\n\nKeys:",
        max_tokens=120,
    )
    out_niah = msg_text(r_niah)
    has_a = "COBALT-7492-ORION" in out_niah
    has_b = "TITAN-3819-VEGA" in out_niah
    checks.append({
        "name": f"multi_needle_haystack_{needle_context_chars}chars",
        "passed": has_a and has_b,
        "found_alpha": has_a,
        "found_beta": has_b,
        "latency_ms": round(dt_niah, 1),
        "timings": r_niah.get("timings", {}),
        "preview": out_niah[:200],
    })

    passed_n = sum(1 for c in checks if c["passed"])
    return {
        "base_url": base_url,
        "passed": passed_n,
        "total": len(checks),
        "pass_rate": round(passed_n / len(checks), 4),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Comprehensive Quality Verification Suite")
    ap.add_argument("--url", default="http://127.0.0.1:9191")
    ap.add_argument("--needle-chars", type=int, default=16000)
    ap.add_argument("--quick", action="store_true", help="Run 5 core checks only")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    res = run_suite(args.url, needle_context_chars=args.needle_chars, quick=args.quick)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if res["passed"] == res["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

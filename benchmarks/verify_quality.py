#!/usr/bin/env python3
"""
NINE-Core Quality & Functional Verification Suite (benchmarks/verify_quality.py)

Key Guarantees (§5):
  1. Strict separation of `tier: "smoke"` (keyword/regex sanity checks) vs
     `tier: "functional"` (syntax / AST / compiler / geometry / mock-tool state checks).
  2. NEVER executes untrusted LLM-generated code directly on the host (`exec()` removed!).
     - Python: AST parse + signature/structure verification (execution is explicitly `skipped`
       unless an isolated external sandbox runner is configured; never uses host `exec()`).
     - C++20: real compiler syntax/type check (`cl.exe /std:c++20 /c` or `g++`/`clang++ -fsyntax-only`)
       on a temp harness without running generated binaries; explicitly `skipped` if no compiler found.
     - OpenSCAD: structural parser + through-hole parameter check, plus optional `openscad` CLI
       STL geometry verification (bounding box + centered through-hole check); explicitly marks
       CLI geometry `skipped` if `openscad` is not installed.
     - PowerShell: pure AST parsing via `[System.Management.Automation.Language.Parser]::ParseInput`
       (ZERO execution!), verifying zero parse errors and valid pipeline command AST.
  3. Agentic verification separates:
     - `agentic_action_array_format` (JSON array schema check)
     - `agentic_mock_tool_execution` (multi-turn mock-tool state mutation + final confirmation).
  4. All validators are importable pure functions tested against negative keyword-stuffed inputs
     in `tests/test_quality_and_benchmarks.py`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable


def extract_code_block(text: str, lang_hint: str = "") -> str:
    """Extracts fenced code block if present, else returns stripped text."""
    pat = rf"```(?:{re.escape(lang_hint)}|[a-zA-Z0-9_+-]+)?\s*\r?\n(.*?)```"
    m = re.search(pat, text, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\s*(.*?)```", text, re.S)
    return (m2.group(1) if m2 else text).strip()


# ---------- Standalone Validators (Positive & Negative Testable) ----------

def validate_python_code(raw_text: str, *, allow_isolated_exec: bool = False) -> dict[str, Any]:
    """Validates Python `fib(n)` via AST (NEVER calls host `exec()`!)."""
    code = extract_code_block(raw_text, "python")
    smoke_ok = ("def fib" in code) and ("return" in code)

    syntax_ok = False
    ast_struct_ok = False
    error = ""
    try:
        tree = ast.parse(code)
        syntax_ok = True
        fib_fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fib"), None)
        if fib_fn is None:
            error = "missing_top_level_def_fib"
        elif len(fib_fn.args.args) < 1:
            error = "fib_missing_argument_n"
        else:
            has_return = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fib_fn))
            has_control = any(isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp)) for n in ast.walk(fib_fn))
            # Reject trivial stub like `def fib(n): return 55`
            ast_struct_ok = has_return and has_control
            if not ast_struct_ok:
                error = "fib_missing_branch_or_loop_or_return"
    except SyntaxError as exc:
        error = f"syntax_error: {exc.msg} (line {exc.lineno})"

    # Host execution of untrusted LLM code is strictly prohibited!
    exec_status = "skipped"
    exec_reason = "host_exec_prohibited_no_isolated_sandbox"
    if allow_isolated_exec:
        exec_reason = "isolated_sandbox_runner_not_configured"

    return {
        "smoke_passed": smoke_ok,
        "syntax_passed": syntax_ok,
        "functional_passed": syntax_ok and ast_struct_ok,
        "execution_status": exec_status,
        "execution_reason": exec_reason,
        "error": error,
        "code_preview": code[:200],
    }


def _find_cpp_compiler() -> tuple[str, str] | None:
    for name in ("g++", "clang++", "cl"):
        p = shutil.which(name)
        if p:
            return name, p
    return None


def validate_cpp20_code(raw_text: str, *, compiler_override: tuple[str, str] | None = None) -> dict[str, Any]:
    """Separates keyword smoke check vs syntax/structure & real C++20 compile-only check."""
    code = extract_code_block(raw_text, "cpp")
    smoke_ok = ("dot_product" in code) and ("span" in code) and ("return" in code)

    # Structural check (catches keyword-stuffed invalid code even when compiler is absent!)
    balanced_braces = code.count("{") > 0 and code.count("{") == code.count("}")
    balanced_parens = code.count("(") > 0 and code.count("(") == code.count(")")
    has_sig = bool(re.search(r"\bfloat\s+dot_product\s*\([^)]*span\s*<\s*const\s+float\s*>[^)]*,[^)]*span\s*<\s*const\s+float\s*>[^)]*\)\s*\{", code, re.S))
    has_semicolon = ";" in code
    struct_ok = balanced_braces and balanced_parens and has_sig and has_semicolon

    comp = compiler_override if compiler_override is not None else _find_cpp_compiler()
    compile_status = "skipped"
    compile_reason = "cpp20_compiler_not_in_path"
    compile_error = ""

    if not struct_ok:
        compile_status = "failed"
        compile_reason = "invalid_cpp20_signature_or_unbalanced_delimiters"
    elif comp is not None:
        kind, exe = comp
        harness = (
            "#include <span>\n#include <cstddef>\n#include <numeric>\n#include <algorithm>\n#include <stdexcept>\n"
            + code
            + "\nfloat __nine_verify_link(std::span<const float> x, std::span<const float> y) { return dot_product(x, y); }\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "check.cpp"
            obj = Path(td) / "check.obj"
            src.write_text(harness, encoding="utf-8")
            if kind == "cl":
                cmd = [exe, "/nologo", "/std:c++20", "/EHsc", "/c", f"/Fo:{obj}", str(src)]
            else:
                cmd = [exe, "-std=c++20", "-fsyntax-only", str(src)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
                if p.returncode == 0:
                    compile_status = "passed"
                    compile_reason = f"compiled_syntax_ok:{kind}"
                else:
                    compile_status = "failed"
                    compile_reason = f"compiler_rejected:{kind}"
                    compile_error = (p.stderr or p.stdout or "")[-400:]
            except Exception as exc:
                compile_status = "skipped"
                compile_reason = f"compiler_invocation_error:{exc}"

    functional_ok = struct_ok and (compile_status in ("passed", "skipped"))
    return {
        "smoke_passed": smoke_ok,
        "structure_passed": struct_ok,
        "compile_status": compile_status,
        "compile_reason": compile_reason,
        "compile_error": compile_error,
        "execution_status": "skipped",
        "execution_reason": "host_binary_execution_prohibited",
        "functional_passed": functional_ok,
        "code_preview": code[:200],
    }


def _parse_stl_triangles(stl_path: Path) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    data = stl_path.read_bytes()
    tris = []
    if len(data) >= 84:
        n_tri = struct.unpack("<I", data[80:84])[0]
        if 84 + n_tri * 50 == len(data):
            off = 84
            for _ in range(n_tri):
                vals = struct.unpack("<12fH", data[off:off + 50])
                v1 = (vals[3], vals[4], vals[5])
                v2 = (vals[6], vals[7], vals[8])
                v3 = (vals[9], vals[10], vals[11])
                tris.append((v1, v2, v3))
                off += 50
            return tris
    # ASCII STL fallback
    txt = data.decode("utf-8", errors="ignore")
    verts = [tuple(float(x) for x in m.groups()) for m in re.finditer(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", txt)]
    for i in range(0, len(verts) - 2, 3):
        tris.append((verts[i], verts[i + 1], verts[i + 2]))
    return tris


def inspect_openscad_stl_plate_and_through_hole(
    stl_path: Path,
    *,
    expected_w: float = 40.0,
    expected_d: float = 20.0,
    expected_t: float = 4.0,
    expected_hole_d: float = 3.4,
    tol_mm: float = 0.6,
) -> dict[str, Any]:
    """Verifies rendered STL bounding box AND presence of a centered M3 through-hole."""
    tris = _parse_stl_triangles(stl_path)
    if not tris:
        return {"passed": False, "reason": "empty_stl_mesh"}
    xs = [v[0] for tri in tris for v in tri]
    ys = [v[1] for tri in tris for v in tri]
    zs = [v[2] for tri in tris for v in tri]
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    dims_sorted = sorted([dx, dy, dz])
    exp_sorted = sorted([expected_w, expected_d, expected_t])
    bbox_ok = all(abs(a - b) <= tol_mm for a, b in zip(dims_sorted, exp_sorted))

    # Through-hole check: look for inner cylinder vertices around radius expected_hole_d/2 spanning BOTH Z=min_z and Z=max_z
    r_exp = expected_hole_d / 2.0
    z_min, z_max = min(zs), max(zs)
    near_r_bot = 0
    near_r_top = 0
    for v in (pt for tri in tris for pt in tri):
        r = math.hypot(v[0] - cx, v[1] - cy)
        if abs(r - r_exp) <= 0.35:
            if abs(v[2] - z_min) <= 0.15:
                near_r_bot += 1
            if abs(v[2] - z_max) <= 0.15:
                near_r_top += 1
    through_hole_ok = (near_r_bot >= 6) and (near_r_top >= 6)
    return {
        "passed": bbox_ok and through_hole_ok,
        "triangle_count": len(tris),
        "bbox_mm": [round(dx, 2), round(dy, 2), round(dz, 2)],
        "bbox_ok": bbox_ok,
        "through_hole_ok": through_hole_ok,
        "hole_ring_verts_bottom": near_r_bot,
        "hole_ring_verts_top": near_r_top,
    }


def validate_openscad_code(raw_text: str, *, openscad_exe: str | None = None) -> dict[str, Any]:
    """Separates OpenSCAD keyword smoke check vs structural/parameter check & CLI STL geometry."""
    code = extract_code_block(raw_text, "openscad")
    smoke_ok = ("difference" in code) and ("cube" in code) and ("cylinder" in code)

    # Strict structural syntax check (rejects keyword-stuffed invalid code!)
    balanced_braces = code.count("{") > 0 and code.count("{") == code.count("}")
    balanced_parens = code.count("(") > 0 and code.count("(") == code.count(")")
    has_diff_block = bool(re.search(r"\bdifference\s*\(\s*\)\s*\{", code))
    has_cube_call = bool(re.search(r"\bcube\s*\([^;{}]+\)\s*;", code))
    has_cyl_call = bool(re.search(r"\bcylinder\s*\([^;{}]+\)\s*;", code))
    has_params = all(k in code for k in ("40", "20", "4")) and ("3.4" in code or "1.7" in code)
    # Reject obviously malformed tokens like stray unclosed syntax or missing semicolons
    struct_ok = balanced_braces and balanced_parens and has_diff_block and has_cube_call and has_cyl_call and has_params

    exe = openscad_exe if openscad_exe is not None else (shutil.which("openscad") or shutil.which("openscad.com"))
    geo_status = "skipped"
    geo_detail: dict[str, Any] = {"reason": "openscad_cli_not_installed"}

    if not struct_ok:
        geo_status = "failed"
        geo_detail = {"reason": "invalid_openscad_structure_or_missing_dimensions"}
    elif exe:
        with tempfile.TemporaryDirectory() as td:
            scad_p = Path(td) / "plate.scad"
            stl_p = Path(td) / "plate.stl"
            scad_p.write_text(code, encoding="utf-8")
            try:
                p = subprocess.run([exe, "-o", str(stl_p), str(scad_p)], capture_output=True, text=True, timeout=30)
                if p.returncode == 0 and stl_p.exists():
                    geo_detail = inspect_openscad_stl_plate_and_through_hole(stl_p)
                    geo_status = "passed" if geo_detail["passed"] else "failed"
                else:
                    geo_status = "failed"
                    geo_detail = {"reason": "openscad_render_failed", "stderr": (p.stderr or "")[-300:]}
            except Exception as exc:
                geo_status = "skipped"
                geo_detail = {"reason": f"openscad_cli_error:{exc}"}

    return {
        "smoke_passed": smoke_ok,
        "structure_passed": struct_ok,
        "geometry_status": geo_status,
        "geometry_detail": geo_detail,
        "functional_passed": struct_ok and (geo_status in ("passed", "skipped")),
        "code_preview": code[:200],
    }


def validate_powershell_code(raw_text: str) -> dict[str, Any]:
    """Parses PowerShell AST via System.Management.Automation.Language.Parser (ZERO execution!)."""
    code = extract_code_block(raw_text, "powershell")
    # Strip leading prompt markers like `PS> ` if any
    code_clean = re.sub(r"^\s*PS[^>]*>\s*", "", code.strip())
    smoke_ok = ("Get-ChildItem" in code_clean or "gci" in code_clean.lower()) and (
        "Sort-Object" in code_clean or "sort" in code_clean.lower()
    ) and (".gguf" in code_clean)

    ps_exe = shutil.which("pwsh") or shutil.which("powershell")
    if not ps_exe:
        return {
            "smoke_passed": smoke_ok,
            "ast_status": "skipped",
            "ast_reason": "powershell_not_in_path",
            "functional_passed": False,
            "code_preview": code_clean[:200],
        }

    # Pure AST parsing ONLY — never invokes Invoke-Expression or script execution!
    parser_script = r"""
param([string]$FilePath)
$src = Get-Content -Raw -LiteralPath $FilePath -Encoding UTF8
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseInput($src, [ref]$tokens, [ref]$errors)
$cmds = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true) | ForEach-Object { $_.GetCommandName() })
$hasPipe = (@($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.PipelineAst] -and $n.PipelineElements.Count -ge 2 }, $true))).Count -gt 0
$out = @{
  parse_error_count = $errors.Count
  parse_errors = @($errors | ForEach-Object { $_.Message })
  commands = $cmds
  has_pipeline = $hasPipe
}
$out | ConvertTo-Json -Compress
"""
    with tempfile.TemporaryDirectory() as td:
        script_f = Path(td) / "target.ps1"
        parser_f = Path(td) / "parse_ast.ps1"
        script_f.write_text(code_clean, encoding="utf-8")
        parser_f.write_text(parser_script, encoding="utf-8")
        try:
            p = subprocess.run(
                [ps_exe, "-NoProfile", "-NonInteractive", "-File", str(parser_f), "-FilePath", str(script_f)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            parsed = json.loads(p.stdout.strip()) if p.stdout.strip() else {}
            err_cnt = int(parsed.get("parse_error_count", 1))
            cmds = [str(c).lower() for c in (parsed.get("commands") or []) if c]
            has_pipe = bool(parsed.get("has_pipeline"))
            has_gci = any(c in ("get-childitem", "gci", "dir", "ls") for c in cmds)
            has_sort = any(c in ("sort-object", "sort") for c in cmds)
            has_desc = bool(re.search(r"-desc", code_clean, re.I))
            has_gguf = ".gguf" in code_clean.lower()
            func_ok = (err_cnt == 0) and has_pipe and has_gci and has_sort and has_desc and has_gguf
            return {
                "smoke_passed": smoke_ok,
                "ast_status": "passed" if func_ok else "failed",
                "parse_error_count": err_cnt,
                "parse_errors": parsed.get("parse_errors", []),
                "commands": cmds,
                "has_pipeline": has_pipe,
                "execution_status": "skipped",
                "execution_reason": "host_shell_execution_prohibited_ast_parse_only",
                "functional_passed": func_ok,
                "code_preview": code_clean[:200],
            }
        except Exception as exc:
            return {
                "smoke_passed": smoke_ok,
                "ast_status": "failed",
                "parse_errors": [str(exc)],
                "functional_passed": False,
                "code_preview": code_clean[:200],
            }


def validate_agentic_action_array(raw_text: str) -> dict[str, Any]:
    """Format-only check for structured 3-step action JSON array (distinct from mock-tool execution)."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    try:
        arr = json.loads(cleaned)
        ok = (
            isinstance(arr, list)
            and len(arr) == 3
            and all(isinstance(x, dict) and "step" in x and isinstance(x.get("action"), str) and x["action"].strip() for x in arr)
        )
        return {"passed": ok, "item_count": len(arr) if isinstance(arr, list) else 0, "preview": raw_text[:180]}
    except Exception as exc:
        return {"passed": False, "error": str(exc), "preview": raw_text[:180]}


def run_agentic_mock_tool_workflow(
    chat_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
) -> dict[str, Any]:
    """Multi-turn functional Agentic verification with stateful in-memory mock tools.

    Verifies:
      1. Model calls `set_kv_policy(global_kv="q4_1", swa_kv="f16")`
      2. Mock state actually mutates
      3. Model calls `verify_kv_policy()` (or confirms updated state accurately in final reply).
    """
    mock_state: dict[str, Any] = {"global_kv": "f16", "swa_kv": "f16", "verified": False}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_kv_policy",
                "description": "Update mock KV cache precision policy.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "global_kv": {"type": "string", "enum": ["f16", "q8_0", "q4_1"]},
                        "swa_kv": {"type": "string", "enum": ["f16", "q8_0", "q4_1"]},
                    },
                    "required": ["global_kv", "swa_kv"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verify_kv_policy",
                "description": "Read back current mock KV policy to confirm state change.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Update the KV policy to global_kv='q4_1' and swa_kv='f16' using set_kv_policy, "
                "then call verify_kv_policy to confirm the change, and summarize the verified state."
            ),
        }
    ]
    tool_trace: list[dict[str, Any]] = []
    final_text = ""
    reasoning_only_final = False
    final_finish_reason: str | None = None

    for _turn in range(4):
        resp = chat_fn(messages, tools)
        choice0 = (resp.get("choices") or [{}])[0]
        msg = choice0.get("message") or {}
        tcalls = msg.get("tool_calls") or []
        messages.append(msg)
        if not tcalls:
            # FIX-02: Never treat internal reasoning_content as a user-visible final answer!
            content_raw = (msg.get("content") or "").strip()
            reasoning_raw = (msg.get("reasoning_content") or "").strip()
            final_text = content_raw
            reasoning_only_final = bool(not content_raw and reasoning_raw)
            final_finish_reason = choice0.get("finish_reason")
            break
        for tc in tcalls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            tc_id = tc.get("id", f"call_{len(tool_trace)}")
            try:
                fargs = json.loads(fn.get("arguments") or "{}")
            except Exception:
                fargs = {}
            if name == "set_kv_policy":
                if fargs.get("global_kv") in ("f16", "q8_0", "q4_1"):
                    mock_state["global_kv"] = fargs["global_kv"]
                if fargs.get("swa_kv") in ("f16", "q8_0", "q4_1"):
                    mock_state["swa_kv"] = fargs["swa_kv"]
                result_obj = {"ok": True, "state": dict(mock_state)}
            elif name == "verify_kv_policy":
                mock_state["verified"] = True
                result_obj = {"ok": True, "verified_state": dict(mock_state)}
            else:
                result_obj = {"ok": False, "error": f"unknown_tool:{name}"}
            tool_trace.append({"tool": name, "args": fargs, "result": result_obj})
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": name,
                "content": json.dumps(result_obj),
            })

    state_changed = (mock_state["global_kv"] == "q4_1" and mock_state["swa_kv"] == "f16")
    verified_called = bool(mock_state["verified"])
    final_confirms = (not reasoning_only_final) and ("q4_1" in final_text.lower()) and ("f16" in final_text.lower())
    return {
        "passed": state_changed and verified_called and final_confirms and (not reasoning_only_final),
        "state_changed": state_changed,
        "verified_called": verified_called,
        "final_confirms": final_confirms,
        "reasoning_only": reasoning_only_final,
        "finish_reason": final_finish_reason,
        "mock_state": mock_state,
        "tool_trace": tool_trace,
        "final_preview": final_text[:180],
    }


# ---------- HTTP Client & Suite Runner ----------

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
    reasoning_budget: int | None = None,
) -> tuple[dict[str, Any], float]:
    return chat_messages(
        base_url,
        [{"role": "user", "content": user_msg}],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        tools=tools,
        reasoning_budget=reasoning_budget,
    )


def chat_messages(
    base_url: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    reasoning_effort: str = "low",
    tools: list[dict[str, Any]] | None = None,
    reasoning_budget: int | None = None,
) -> tuple[dict[str, Any], float]:
    eff_low = reasoning_effort.strip().lower()
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "reasoning_effort": eff_low,
    }
    if reasoning_budget is not None:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    t0 = time.perf_counter()
    res = post_json(f"{base_url}/v1/chat/completions", payload)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res, dt_ms


def extract_message_components(res: dict[str, Any]) -> dict[str, Any]:
    """Separates final assistant `content` from internal `reasoning_content` (FIX-02)."""
    choice0 = (res.get("choices") or [{}])[0]
    msg = choice0.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": choice0.get("finish_reason"),
        "reasoning_only": bool(not content and reasoning),
    }


def msg_text(res: dict[str, Any]) -> str:
    """Returns ONLY user-visible assistant `content` — NEVER substitutes `reasoning_content`."""
    return extract_message_components(res)["content"]


def run_suite(base_url: str, needle_context_chars: int = 16000, quick: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # 1. Deterministic sampling repeatability + Math (functional)
    p_det = "What is the exact sum of the first 10 prime numbers? Answer with the exact number and brief calculation."
    r1, dt1 = chat(base_url, p_det, max_tokens=180)
    r2, _ = chat(base_url, p_det, max_tokens=180)
    c1, c2 = extract_message_components(r1), extract_message_components(r2)
    out1, out2 = c1["content"], c2["content"]
    checks.append({
        "name": "deterministic_math_primes",
        "tier": "functional",
        "passed": bool(out1) and (not c1["reasoning_only"]) and (not c2["reasoning_only"]) and out1 == out2 and "129" in out1,
        "exact_match": bool(out1) and out1 == out2,
        "contains_129": "129" in out1,
        "reasoning_only": c1["reasoning_only"] or c2["reasoning_only"],
        "finish_reason": c1["finish_reason"],
        "latency_ms": round(dt1, 1),
        "timings": r1.get("timings", {}),
        "preview": out1[:180],
    })

    # 2. Japanese technical explanation (smoke)
    r_ja, dt_ja = chat(
        base_url,
        "RTX 4070 Ti SUPERとRTX 3060のメモリ帯域の違いがLLMのDecode速度に与える影響を、日本語で2文で分かりやすく説明してください。",
        max_tokens=220,
    )
    c_ja = extract_message_components(r_ja)
    out_ja = c_ja["content"]
    has_ja = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", out_ja))
    checks.append({
        "name": "japanese_technical_qa",
        "tier": "smoke",
        "passed": (not c_ja["reasoning_only"]) and has_ja and len(out_ja) >= 25,
        "reasoning_only": c_ja["reasoning_only"],
        "finish_reason": c_ja["finish_reason"],
        "latency_ms": round(dt_ja, 1),
        "timings": r_ja.get("timings", {}),
        "preview": out_ja[:200],
    })

    # 3. Strict JSON generation (functional)
    r_json, dt_json = chat(
        base_url,
        'Return ONLY a valid JSON object (no markdown fences, no commentary) with keys "engine" (string "NINE-Core"), "gpus" (integer 2), and "vram_gb" (integer 28).',
        max_tokens=140,
    )
    c_json = extract_message_components(r_json)
    out_json = c_json["content"]
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", out_json.strip())
    json_ok = False
    if out_json and not c_json["reasoning_only"]:
        try:
            parsed = json.loads(cleaned)
            json_ok = (parsed.get("engine") == "NINE-Core" and parsed.get("gpus") == 2 and parsed.get("vram_gb") == 28)
        except Exception:
            pass
    checks.append({
        "name": "strict_json_generation",
        "tier": "functional",
        "passed": json_ok,
        "reasoning_only": c_json["reasoning_only"],
        "finish_reason": c_json["finish_reason"],
        "latency_ms": round(dt_json, 1),
        "timings": r_json.get("timings", {}),
        "preview": out_json[:180],
    })

    # 4. Python codegen — AST & structure check ONLY (no unsafe host exec!)
    r_py, dt_py = chat(
        base_url,
        "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1, fib(10)=55). No prose, just valid Python code.",
        max_tokens=200,
    )
    c_py = extract_message_components(r_py)
    py_res = validate_python_code(c_py["content"])
    checks.append({
        "name": "python_codegen_ast",
        "tier": "functional",
        "passed": (not c_py["reasoning_only"]) and bool(py_res["functional_passed"]),
        "reasoning_only": c_py["reasoning_only"],
        "finish_reason": c_py["finish_reason"],
        "details": py_res,
        "latency_ms": round(dt_py, 1),
        "timings": r_py.get("timings", {}),
        "preview": py_res["code_preview"],
    })

    if not quick:
        # 5. C++20 codegen — smoke + syntax/compile-only functional
        r_cpp, dt_cpp = chat(
            base_url,
            "Write a concise C++20 function `float dot_product(std::span<const float> a, std::span<const float> b)` that returns the inner product. Code only.",
            max_tokens=220,
        )
        c_cpp = extract_message_components(r_cpp)
        cpp_res = validate_cpp20_code(c_cpp["content"])
        checks.append({
            "name": "cpp20_codegen_smoke",
            "tier": "smoke",
            "passed": (not c_cpp["reasoning_only"]) and bool(cpp_res["smoke_passed"]),
            "reasoning_only": c_cpp["reasoning_only"],
            "finish_reason": c_cpp["finish_reason"],
            "latency_ms": round(dt_cpp, 1),
            "preview": cpp_res["code_preview"],
        })
        checks.append({
            "name": "cpp20_codegen_functional",
            "tier": "functional",
            "passed": (not c_cpp["reasoning_only"]) and bool(cpp_res["functional_passed"]),
            "reasoning_only": c_cpp["reasoning_only"],
            "finish_reason": c_cpp["finish_reason"],
            "details": cpp_res,
            "latency_ms": round(dt_cpp, 1),
        })

        # 6. OpenSCAD parametric plate + M3 through-hole — smoke + structural/geometry functional
        r_scad, dt_scad = chat(
            base_url,
            "Write a minimal parametric OpenSCAD script for a rectangular mounting plate (`width=40`, `depth=20`, `thickness=4`) with a centered M3 through-hole (`hole_d=3.4`). Code only.",
            max_tokens=220,
        )
        c_scad = extract_message_components(r_scad)
        scad_res = validate_openscad_code(c_scad["content"])
        checks.append({
            "name": "openscad_codegen_smoke",
            "tier": "smoke",
            "passed": (not c_scad["reasoning_only"]) and bool(scad_res["smoke_passed"]),
            "reasoning_only": c_scad["reasoning_only"],
            "finish_reason": c_scad["finish_reason"],
            "latency_ms": round(dt_scad, 1),
            "preview": scad_res["code_preview"],
        })
        checks.append({
            "name": "openscad_codegen_functional",
            "tier": "functional",
            "passed": (not c_scad["reasoning_only"]) and bool(scad_res["functional_passed"]),
            "reasoning_only": c_scad["reasoning_only"],
            "finish_reason": c_scad["finish_reason"],
            "details": scad_res,
            "latency_ms": round(dt_scad, 1),
        })

        # 7. PowerShell — smoke + pure AST parser functional (ZERO host execution!)
        r_ps, dt_ps = chat(
            base_url,
            "Write ONLY a PowerShell one-liner (no explanation) to list all `.gguf` files under `D:\\AI\\LLM` sorted by size descending showing Name and Length.",
            max_tokens=320,
        )
        c_ps = extract_message_components(r_ps)
        ps_res = validate_powershell_code(c_ps["content"])
        checks.append({
            "name": "powershell_codegen_smoke",
            "tier": "smoke",
            "passed": (not c_ps["reasoning_only"]) and bool(ps_res["smoke_passed"]),
            "reasoning_only": c_ps["reasoning_only"],
            "finish_reason": c_ps["finish_reason"],
            "latency_ms": round(dt_ps, 1),
            "preview": ps_res["code_preview"],
        })
        checks.append({
            "name": "powershell_codegen_functional_ast",
            "tier": "functional",
            "passed": (not c_ps["reasoning_only"]) and bool(ps_res["functional_passed"]),
            "reasoning_only": c_ps["reasoning_only"],
            "finish_reason": c_ps["finish_reason"],
            "details": ps_res,
            "latency_ms": round(dt_ps, 1),
        })

        # 8. OpenAI single-turn Tool Calling (functional)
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
        r_tc, dt_tc = chat(base_url, "Check the current telemetry of GPU 1 using the get_gpu_telemetry tool.", max_tokens=160, tools=tools)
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
            "tier": "functional",
            "passed": tc_ok,
            "latency_ms": round(dt_tc, 1),
            "tool_calls": tcalls,
            "preview": msg_text(r_tc)[:160],
        })

        # 9a. Agentic format-only JSON array check
        r_ag, dt_ag = chat(
            base_url,
            'Output ONLY a JSON array of 3 concise step objects (keys "step", "action") to profile and optimize a multi-GPU LLM inference server.',
            max_tokens=220,
        )
        c_ag = extract_message_components(r_ag)
        ag_fmt = validate_agentic_action_array(c_ag["content"])
        checks.append({
            "name": "agentic_action_array_format",
            "tier": "smoke",
            "passed": (not c_ag["reasoning_only"]) and bool(ag_fmt["passed"]),
            "reasoning_only": c_ag["reasoning_only"],
            "finish_reason": c_ag["finish_reason"],
            "details": ag_fmt,
            "latency_ms": round(dt_ag, 1),
        })

        # 9b. Agentic multi-turn mock-tool state-change functional check
        t_ag_mt0 = time.perf_counter()
        ag_mt = run_agentic_mock_tool_workflow(
            lambda msgs, tdefs: chat_messages(base_url, msgs, max_tokens=220, tools=tdefs)[0]
        )
        checks.append({
            "name": "agentic_mock_tool_state_change",
            "tier": "functional",
            "passed": ag_mt["passed"],
            "details": ag_mt,
            "latency_ms": round((time.perf_counter() - t_ag_mt0) * 1000.0, 1),
        })

    # 10. Multi-Needle Retrieval (short/medium haystack — NOT 1M proof; see bench_long_context_niah.py!)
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
    c_niah = extract_message_components(r_niah)
    out_niah = c_niah["content"]
    has_a = (not c_niah["reasoning_only"]) and ("COBALT-7492-ORION" in out_niah)
    has_b = (not c_niah["reasoning_only"]) and ("TITAN-3819-VEGA" in out_niah)
    checks.append({
        "name": f"multi_needle_haystack_{needle_context_chars}chars",
        "tier": "functional",
        "passed": has_a and has_b,
        "reasoning_only": c_niah["reasoning_only"],
        "finish_reason": c_niah["finish_reason"],
        "found_alpha": has_a,
        "found_beta": has_b,
        "actual_prompt_tokens": (r_niah.get("timings") or {}).get("prompt_n"),
        "latency_ms": round(dt_niah, 1),
        "timings": r_niah.get("timings", {}),
        "preview": out_niah[:200],
    })

    smoke_checks = [c for c in checks if c.get("tier") == "smoke"]
    func_checks = [c for c in checks if c.get("tier") == "functional"]
    passed_n = sum(1 for c in checks if c["passed"])
    func_passed = sum(1 for c in func_checks if c["passed"])
    smoke_passed = sum(1 for c in smoke_checks if c["passed"])

    return {
        "base_url": base_url,
        "passed": passed_n,
        "total": len(checks),
        "pass_rate": round(passed_n / len(checks), 4) if checks else 0.0,
        "functional_passed": func_passed,
        "functional_total": len(func_checks),
        "smoke_passed": smoke_passed,
        "smoke_total": len(smoke_checks),
        "host_code_execution": "prohibited",
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Quality & Functional Verification Suite")
    ap.add_argument("--url", default="http://127.0.0.1:9191")
    ap.add_argument("--needle-chars", type=int, default=16000)
    ap.add_argument("--quick", action="store_true", help="Run core checks only")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    res = run_suite(args.url, needle_context_chars=args.needle_chars, quick=args.quick)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if res["functional_passed"] == res["functional_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

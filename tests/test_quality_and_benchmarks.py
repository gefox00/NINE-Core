#!/usr/bin/env python3
"""
NINE-Core §5 Quality Validator, Negative Failure, Staged NIAH & Benchmark Stats Tests

Proves that:
  1. Keyword-stuffed INVALID code FAILS functional checks for Python, C++20, OpenSCAD, PowerShell
     (while smoke checks are transparently labeled separate from functional checks).
  2. Valid code PASSES functional checks (and host execution is NEVER invoked — explicitly `skipped`).
  3. OpenSCAD STL geometry inspector passes a plate WITH a centered M3 through-hole and FAILS
     a solid plate WITHOUT a through-hole or with wrong dimensions!
  4. Agentic format check vs stateful multi-turn mock-tool execution are separately scored.
  5. Staged Long-Context NIAH catches stale-vs-updated confusion, truncation, and safely halts
     on low VRAM / budget marking remaining stages `not_run`.
  6. Real-world benchmark aggregation separates per-task vs cross-task stats, computes weighted
     `total_tok / total_s` alongside arithmetic mean, counts fast-but-invalid outputs in
     `failure_rate`, flags small-sample p95 instability, and labels GPU-only power scope.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bench_chat_realworld import aggregate_realworld_trials  # noqa: E402
from bench_long_context_niah import (  # noqa: E402
    build_staged_niah_prompt,
    evaluate_niah_response,
    run_staged_niah,
)
from run_benchmark import summarize_series  # noqa: E402
from verify_quality import (  # noqa: E402
    inspect_openscad_stl_plate_and_through_hole,
    run_agentic_mock_tool_workflow,
    validate_agentic_action_array,
    validate_cpp20_code,
    validate_openscad_code,
    validate_powershell_code,
    validate_python_code,
)


def _write_ascii_stl_plate(path: Path, w: float, d: float, t: float, *, include_through_hole_r: float | None) -> None:
    """Writes a minimal valid ASCII STL bounding box + optional inner through-hole cylinder rings."""
    hx, hy = w / 2.0, d / 2.0
    lines = ["solid plate"]

    def _tri(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> None:
        lines.append("facet normal 0 0 1")
        lines.append("  outer loop")
        for pt in (a, b, c):
            lines.append(f"    vertex {pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}")
        lines.append("  endloop")
        lines.append("endfacet")

    # Outer bounding corners (bottom & top)
    _tri((-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0))
    _tri((-hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0))
    _tri((-hx, -hy, t), (hx, -hy, t), (hx, hy, t))
    _tri((-hx, -hy, t), (hx, hy, t), (-hx, hy, t))

    if include_through_hole_r is not None:
        n_seg = 12
        for i in range(n_seg):
            a0 = 2.0 * math.pi * i / n_seg
            a1 = 2.0 * math.pi * ((i + 1) % n_seg) / n_seg
            p00 = (include_through_hole_r * math.cos(a0), include_through_hole_r * math.sin(a0), 0.0)
            p10 = (include_through_hole_r * math.cos(a1), include_through_hole_r * math.sin(a1), 0.0)
            p01 = (include_through_hole_r * math.cos(a0), include_through_hole_r * math.sin(a0), t)
            p11 = (include_through_hole_r * math.cos(a1), include_through_hole_r * math.sin(a1), t)
            _tri(p00, p10, p11)
            _tri(p00, p11, p01)

    lines.append("endsolid plate")
    path.write_text("\n".join(lines), encoding="utf-8")


class TestQualityValidatorsPositiveAndNegative(unittest.TestCase):
    def test_python_valid_vs_keyword_stuffed_invalid_and_no_host_exec(self) -> None:
        valid = "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
        r_ok = validate_python_code(valid)
        self.assertTrue(r_ok["smoke_passed"])
        self.assertTrue(r_ok["functional_passed"])
        self.assertEqual(r_ok["execution_status"], "skipped")  # NEVER runs host exec()!

        # Negative 1: keyword-stuffed syntax error
        bad_syntax = "def fib(n): return (((( invalid syntax"
        r_bad1 = validate_python_code(bad_syntax)
        self.assertTrue(r_bad1["smoke_passed"])       # smoke passes
        self.assertFalse(r_bad1["functional_passed"]) # functional MUST FAIL!

        # Negative 2: trivial stub with no control flow
        bad_stub = "def fib(n: int) -> int:\n    return 55\n"
        r_bad2 = validate_python_code(bad_stub)
        self.assertFalse(r_bad2["functional_passed"])

    def test_cpp20_valid_vs_keyword_stuffed_invalid(self) -> None:
        valid = (
            "```cpp\n"
            "float dot_product(std::span<const float> a, std::span<const float> b) {\n"
            "    float sum = 0.0f;\n"
            "    const std::size_t n = std::min(a.size(), b.size());\n"
            "    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];\n"
            "    return sum;\n"
            "}\n```"
        )
        r_ok = validate_cpp20_code(valid)
        self.assertTrue(r_ok["smoke_passed"])
        self.assertTrue(r_ok["functional_passed"])
        self.assertEqual(r_ok["execution_status"], "skipped")

        # Negative: keyword-stuffed broken garbage (old naive test passed this!)
        bad_garbage = "dot_product std::span return {{{ broken not valid cpp"
        r_bad = validate_cpp20_code(bad_garbage)
        self.assertTrue(r_bad["smoke_passed"])        # smoke only checks keywords
        self.assertFalse(r_bad["functional_passed"])  # functional MUST FAIL!

    def test_openscad_valid_vs_keyword_stuffed_and_stl_through_hole_inspection(self) -> None:
        valid = (
            "```openscad\n"
            "width = 40; depth = 20; thickness = 4; hole_d = 3.4;\n"
            "difference() {\n"
            "    cube([width, depth, thickness], center=true);\n"
            "    cylinder(h=thickness + 2, d=hole_d, center=true, $fn=48);\n"
            "}\n```"
        )
        r_ok = validate_openscad_code(valid, openscad_exe="")
        self.assertTrue(r_ok["smoke_passed"])
        self.assertTrue(r_ok["functional_passed"])
        self.assertEqual(r_ok["geometry_status"], "skipped")

        # Negative: keyword-stuffed garbage without valid OpenSCAD syntax/dimensions
        bad_garbage = "difference cube cylinder broken syntax without dimensions"
        r_bad = validate_openscad_code(bad_garbage, openscad_exe="")
        self.assertTrue(r_bad["smoke_passed"])
        self.assertFalse(r_bad["functional_passed"])

        # STL Geometry Inspector: solid plate (no through-hole) MUST FAIL; plate with M3 through-hole MUST PASS!
        with tempfile.TemporaryDirectory() as td:
            p_good = Path(td) / "good_hole.stl"
            p_nohole = Path(td) / "solid_nohole.stl"
            p_wrongdim = Path(td) / "wrong_dim.stl"
            _write_ascii_stl_plate(p_good, 40.0, 20.0, 4.0, include_through_hole_r=1.7)
            _write_ascii_stl_plate(p_nohole, 40.0, 20.0, 4.0, include_through_hole_r=None)
            _write_ascii_stl_plate(p_wrongdim, 15.0, 10.0, 4.0, include_through_hole_r=1.7)

            g_ok = inspect_openscad_stl_plate_and_through_hole(p_good)
            g_nohole = inspect_openscad_stl_plate_and_through_hole(p_nohole)
            g_wrong = inspect_openscad_stl_plate_and_through_hole(p_wrongdim)
            self.assertTrue(g_ok["passed"])
            self.assertTrue(g_ok["through_hole_ok"])
            self.assertFalse(g_nohole["passed"])
            self.assertFalse(g_nohole["through_hole_ok"])
            self.assertFalse(g_wrong["passed"])
            self.assertFalse(g_wrong["bbox_ok"])

    def test_powershell_ast_valid_vs_keyword_stuffed_invalid_zero_exec(self) -> None:
        valid = "Get-ChildItem -Path 'D:\\AI\\LLM' -Recurse -Filter '*.gguf' | Sort-Object Length -Descending | Select-Object Name, Length"
        r_ok = validate_powershell_code(valid)
        self.assertTrue(r_ok["smoke_passed"])
        self.assertTrue(r_ok["functional_passed"], f"Valid PS failed AST check: {r_ok}")
        self.assertEqual(r_ok["execution_status"], "skipped")

        # Negative: keyword-stuffed syntactically invalid PowerShell
        bad_ps = "Get-ChildItem Sort-Object .gguf | | {{{ unclosed"
        r_bad = validate_powershell_code(bad_ps)
        self.assertTrue(r_bad["smoke_passed"])
        self.assertFalse(r_bad["functional_passed"])
        self.assertGreater(r_bad.get("parse_error_count", 0), 0)

    def test_agentic_format_vs_stateful_mock_tool_workflow(self) -> None:
        # Format-only check
        self.assertTrue(validate_agentic_action_array('[{"step":1,"action":"a"},{"step":2,"action":"b"},{"step":3,"action":"c"}]')["passed"])
        self.assertFalse(validate_agentic_action_array('[{"step":1}]')["passed"])

        # Stateful mock-tool success sequence
        turns_ok = [
            {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "set_kv_policy", "arguments": '{"global_kv":"q4_1","swa_kv":"f16"}'}}]}}]},
            {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "verify_kv_policy", "arguments": "{}"}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Verified: global_kv is q4_1 and swa_kv is f16."}}]},
        ]
        idx_ok = [0]

        def _mock_ok_chat(msgs: list[dict[str, Any]], t: list[dict[str, Any]]) -> dict[str, Any]:
            cur = idx_ok[0]
            idx_ok[0] += 1
            return turns_ok[min(cur, len(turns_ok) - 1)]

        res_ok = run_agentic_mock_tool_workflow(_mock_ok_chat)
        self.assertTrue(res_ok["passed"])
        self.assertTrue(res_ok["state_changed"])
        self.assertTrue(res_ok["verified_called"])

        # Negative: model skips calling tools and hallucinates confirmation -> MUST FAIL!
        res_fail = run_agentic_mock_tool_workflow(
            lambda msgs, t: {"choices": [{"message": {"role": "assistant", "content": "Done! global_kv is q4_1 and swa_kv is f16."}}]}
        )
        self.assertFalse(res_fail["passed"])
        self.assertFalse(res_fail["state_changed"])


class TestStagedNIAHAndBenchmarkStats(unittest.TestCase):
    def test_staged_niah_updated_vs_stale_and_low_vram_safe_halt(self) -> None:
        spec = build_staged_niah_prompt(configured_ctx=8192, seed=42)
        exp = spec["expected"]
        self.assertIn(exp["early_key"], spec["prompt"])
        self.assertIn(exp["mid_key"], spec["prompt"])
        self.assertIn(exp["late_key"], spec["prompt"])
        self.assertIn(exp["stale_val"], spec["prompt"])
        self.assertIn(exp["updated_val"], spec["prompt"])

        # Returning updated value -> 100% pass
        good_resp = f'{{"early_key":"{exp["early_key"]}","mid_key":"{exp["mid_key"]}","late_key":"{exp["late_key"]}","latest_config_token":"{exp["updated_val"]}"}}'
        ev_good = evaluate_niah_response(good_resp, exp, target_prompt_tokens=spec["target_prompt_tokens"], actual_uncached_prompt_tokens=spec["target_prompt_tokens"], predicted_tokens=40)
        self.assertTrue(ev_good["all_passed"])
        self.assertEqual(ev_good["accuracy"], 1.0)
        self.assertFalse(ev_good["truncated"])

        # Returning STALE value instead of UPDATED value -> MUST FAIL updated_vs_stale_ok!
        stale_resp = f'{{"early_key":"{exp["early_key"]}","mid_key":"{exp["mid_key"]}","late_key":"{exp["late_key"]}","latest_config_token":"{exp["stale_val"]}"}}'
        ev_stale = evaluate_niah_response(stale_resp, exp, target_prompt_tokens=spec["target_prompt_tokens"], actual_uncached_prompt_tokens=spec["target_prompt_tokens"], predicted_tokens=40)
        self.assertFalse(ev_stale["all_passed"])
        self.assertFalse(ev_stale["updated_vs_stale_ok"])
        self.assertTrue(ev_stale["stale_confused"])

        # Truncated prompt (server only ingested 2000 of 7744 target tokens!) -> truncated=True & all_passed=False
        ev_trunc = evaluate_niah_response(good_resp, exp, target_prompt_tokens=spec["target_prompt_tokens"], actual_uncached_prompt_tokens=2000, predicted_tokens=40)
        self.assertTrue(ev_trunc["truncated"])
        self.assertFalse(ev_trunc["all_passed"])

        # Safe halt when 128K exhausts VRAM -> 256K..1M explicitly recorded as "not_run"!
        def mock_mem() -> dict[str, Any]:
            # First call (8K) plenty free, second call (32K) low free -> halts cleanly!
            mock_mem.calls += 1
            free_v = 3000.0 if mock_mem.calls <= 2 else 120.0
            return {"gpus": [{"index": 0, "dedicated_free_mib": free_v}], "wddm_shared_usage_total_mib": 100.0}
        mock_mem.calls = 0

        res = run_staged_niah(
            base_url="http://127.0.0.1:9999",
            stages=[8192, 32768, 131072, 1048576],
            seeds=[42],
            min_free_vram_mib=512.0,
            stage_loader=lambda ctx: (True, "ok"),
            query_fn=lambda p, mt: (p, {"prompt_n": 7744, "predicted_n": 30}, 0.2),
            mem_fn=mock_mem,
        )
        statuses = {s["configured_ctx"]: s["status"] for s in res["stages"]}
        self.assertEqual(statuses[8192], "completed")
        self.assertEqual(statuses[32768], "stopped_low_vram")
        self.assertEqual(statuses[131072], "not_run")
        self.assertEqual(statuses[1048576], "not_run")

    def test_realworld_aggregation_weighted_tps_failure_rate_and_small_sample_p95(self) -> None:
        # 2 tasks x 2 trials each; one fast-but-INVALID output MUST count in failure_rate!
        trials = [
            {"task": "python_code", "predicted_n": 100, "predicted_ms": 1000.0, "decode_tps": 100.0, "ttft_ms": 200.0, "total_ms": 1200.0, "valid_outcome": True},
            {"task": "python_code", "predicted_n": 20, "predicted_ms": 100.0, "decode_tps": 200.0, "ttft_ms": 150.0, "total_ms": 250.0, "valid_outcome": False},
            {"task": "ja_tech", "predicted_n": 200, "predicted_ms": 4000.0, "decode_tps": 50.0, "ttft_ms": 300.0, "total_ms": 4300.0, "valid_outcome": True},
            {"task": "ja_tech", "predicted_n": 200, "predicted_ms": 4000.0, "decode_tps": 50.0, "ttft_ms": 320.0, "total_ms": 4320.0, "valid_outcome": True},
        ]
        agg = aggregate_realworld_trials(trials)
        cs = agg["cross_task_summary"]
        # Arithmetic mean = (100+200+50+50)/4 = 100.0, whereas weighted total_tok/total_s = 520 / 9.1 = 57.143!
        self.assertAlmostEqual(cs["decode_tps_arithmetic_mean"], 100.0, places=2)
        self.assertAlmostEqual(cs["decode_tps_weighted_total_tok_per_s"], 57.143, places=2)
        self.assertAlmostEqual(cs["overall_success_rate"], 0.75, places=4)
        self.assertAlmostEqual(cs["overall_failure_rate"], 0.25, places=4)
        # Small sample (<20) MUST flag p95 unstable (and <5 sets p95=None!)
        s3 = summarize_series([10.0, 20.0, 30.0])
        self.assertTrue(s3["p95_unstable_small_sample"])
        self.assertIsNone(s3["p95"])
        s5 = summarize_series([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertTrue(s5["p95_unstable_small_sample"])
        self.assertIsNotNone(s5["p95"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""
NINE-Core §3 Production-Aligned Auto-Tuner Tests (tests/test_autotuner.py)

Isolated deterministic fixture tests covering:
  - 100% launch-arg & env-var parity between nine_server.py and autotuner.py
  - Full candidate coverage (layer 75/25, tensor 65/35, G256 ON/OFF, DFlash n=8/15, MIRROR ON/OFF)
  - Explicit guard exclusions (MoE, unpatched, VRAM budget, G256+DFlash conflict) & legacy-split mode
  - Local refinement preserving ALL parent settings
  - Workload-aligned profile objectives, failure/mismatch rejection, dual-GPU LOW_VRAM check
  - 3-stage pipeline (coarse -> refine -> heldout) with cancel & resume
  - Non-destructive SQLite v1 -> v2 schema migration preserving historical rows
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SERVER_DIR = SRC_DIR / "server"
AUTOTUNE_DIR = SRC_DIR / "autotune"
for p in (str(SRC_DIR), str(SERVER_DIR), str(AUTOTUNE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from autotuner import (  # noqa: E402
    SCHEMA_VERSION,
    generate_candidates,
    generate_local_refinements,
    init_db,
    run_autotune_pipeline,
    score_candidate_metrics,
)
from nine_server import NineCoreEngineManager  # noqa: E402


class TestAutotunerProductionAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.glimmer_model = self.tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.moe_model = self.tmp_path / "Qwen3-30B-A3B-MoE-Q4_K_M.gguf"
        self.draft_file = self.tmp_path / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.fake_exe = self.tmp_path / "llama-server.exe"
        for f in (self.glimmer_model, self.moe_model, self.draft_file, self.fake_exe):
            f.write_bytes(b"FAKE")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_server_and_autotuner_launch_spec_parity(self) -> None:
        cands, _ = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="FAST_DECODE",
            mode="full",
            draft_model=str(self.draft_file),
            is_patched=True,
            engine_exe=self.fake_exe,
            backend_port=9197,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        target = next(c for c in cands if c["name"] == "tensor_65_35_dflash8_cuda1_mirror1")

        mgr = NineCoreEngineManager(
            backend_port=9197,
            prefer_patched=True,
            default_model=str(self.glimmer_model),
            default_dflash=str(self.draft_file),
            enable_gpu_poll=False,
            engine_exe_override=(self.fake_exe, True),
        )
        server_plan = mgr.prepare_load_plan({
            "model": str(self.glimmer_model),
            "profile": "FAST_DECODE",
            "draft_model": str(self.draft_file),
            "threads": 8,
        })
        mgr.shutdown()

        # Exact command & env parity (excluding autotuner's --no-warmup flag)
        tuner_cmd_norm = [a for a in target["actual_cmd"] if a != "--no-warmup"]
        self.assertEqual(tuner_cmd_norm, server_plan["cmd"])
        self.assertEqual(target["actual_env"], server_plan["env_flags"])
        self.assertEqual(target["actual_env"]["NINE_CORE_G256"], "0")
        self.assertEqual(target["actual_env"]["NINE_CORE_MIRROR_LM_HEAD"], "1")
        self.assertEqual(target["fingerprint"], server_plan["fingerprint"])

    def test_candidate_matrix_coverage_and_explicit_guard_exclusions(self) -> None:
        # 1. Full mode on Glimmer patched
        cands, excl = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="BALANCED",
            mode="full",
            draft_model=str(self.draft_file),
            is_patched=True,
            engine_exe=self.fake_exe,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        names = {c["name"] for c in cands}
        expected_present = {
            "layer_75_25_nodraft_g256off",
            "layer_75_25_nodraft_g256on",
            "tensor_65_35_nodraft_g256off",
            "tensor_65_35_nodraft_g256on",
            "tensor_65_35_dflash8_cuda1_mirror1",
            "tensor_65_35_dflash8_cuda1_mirror0",
            "tensor_65_35_dflash15_cuda1_mirror1",
            "tensor_65_35_dflash15_cuda1_mirror0",
            "layer_75_25_dflash8_cuda1",
            "layer_75_25_dflash15_cuda1",
        }
        self.assertTrue(expected_present.issubset(names), f"Missing candidates: {expected_present - names}")
        # Guarded G256+DFlash pair MUST be recorded in excluded with empirical guard reason
        self.assertTrue(any("dflash_g256_conflict_guard" in e["exclusion_reason"] for e in excl))

        # 2. MoE model -> tensor candidates excluded with moe_wddm_guard
        moe_cands, moe_excl = generate_candidates(
            model_path=str(self.moe_model),
            profile="BALANCED",
            mode="full",
            is_patched=True,
            engine_exe=self.fake_exe,
            validate_paths=True,
            model_size_mib=16000.0,
        )
        self.assertTrue(all(c["resolved_config"]["split_mode"] == "layer" for c in moe_cands))
        self.assertTrue(any("moe_wddm_guard" in e["exclusion_reason"] for e in moe_excl))

        # 3. Unpatched engine -> G256 & MIRROR excluded with unpatched_engine
        up_cands, up_excl = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="BALANCED",
            mode="full",
            draft_model=str(self.draft_file),
            is_patched=False,
            engine_exe=self.fake_exe,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        self.assertTrue(all(not c["resolved_config"]["use_g256"] and not c["resolved_config"]["mirror_lm_head"] for c in up_cands))
        self.assertTrue(any("unpatched_engine" in e["exclusion_reason"] for e in up_excl))

        # 4. Tight VRAM budget -> OOM candidates excluded
        _, vram_excl = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="BALANCED",
            mode="full",
            draft_model=str(self.draft_file),
            is_patched=True,
            engine_exe=self.fake_exe,
            validate_paths=True,
            vram_budget_mib=(9000.0, 6000.0),
            model_size_mib=16800.0,
        )
        self.assertTrue(any("vram_budget_exceeded" in e["exclusion_reason"] for e in vram_excl))

        # 5. Legacy split mode preserved explicitly
        leg_cands, _ = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="FAST_DECODE",
            mode="legacy-split",
            is_patched=True,
            engine_exe=self.fake_exe,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        self.assertEqual(len(leg_cands), 5)
        self.assertTrue(all(c["resolved_config"]["draft_n_max"] == 0 for c in leg_cands))

    def test_local_refinement_preserves_all_parent_settings(self) -> None:
        cands, _ = generate_candidates(
            model_path=str(self.glimmer_model),
            profile="CODING",
            mode="full",
            draft_model=str(self.draft_file),
            is_patched=True,
            engine_exe=self.fake_exe,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        parent = next(c for c in cands if c["name"] == "tensor_65_35_dflash15_cuda1_mirror1")
        seen = {c["fingerprint"] for c in cands}
        neighbors = generate_local_refinements(
            parent,
            seen_fingerprints=seen,
            is_patched=True,
            engine_exe=self.fake_exe,
            backend_port=9197,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        self.assertEqual(len(neighbors), 2)
        splits = {n["resolved_config"]["tensor_split"] for n in neighbors}
        self.assertEqual(splits, {"63,37", "67,33"})
        for n in neighbors:
            rc = n["resolved_config"]
            self.assertTrue(rc["use_dflash"])
            self.assertEqual(rc["draft_n_max"], 15)
            self.assertEqual(rc["draft_dev"], "CUDA1")
            self.assertTrue(rc["mirror_lm_head"])
            self.assertFalse(rc["use_g256"])
            self.assertEqual(rc["kv_global"], "q4_1")
            self.assertEqual(rc["kv_swa"], "f16")
            self.assertIn("--spec-draft-n-max", n["actual_cmd"])
            self.assertEqual(n["actual_env"]["NINE_CORE_MIRROR_LM_HEAD"], "1")

    def test_workload_scoring_rejects_failures_missing_and_gpu1_vram_squeeze(self) -> None:
        # 1. Failed or missing-metric candidates MUST get -inf
        s_err, m_err = score_candidate_metrics("FAST_DECODE", {"status": "error", "error": "OOM", "decode_tps": 99.0, "prefill_tps": 1000.0, "ttft_ms": 100.0})
        self.assertEqual(s_err, -math.inf)
        self.assertTrue(m_err["rejected"])

        s_miss, _ = score_candidate_metrics("FAST_DECODE", {"status": "ok", "decode_tps": None, "prefill_tps": 1000.0, "ttft_ms": 100.0})
        self.assertEqual(s_miss, -math.inf)

        # 2. LOW_VRAM rejects candidate that squeezes GPU1 below 512 MiB headroom even with higher decode_tps!
        s_squeeze, m_sq = score_candidate_metrics("LOW_VRAM", {
            "status": "ok", "prefill_tps": 1500.0, "decode_tps": 60.0, "ttft_ms": 400.0,
            "gpu0_free_mib": 4000.0, "gpu1_free_mib": 200.0,
        })
        self.assertEqual(s_squeeze, -math.inf)
        self.assertIn("dual_gpu_headroom", m_sq["reason"])

        s_safe, m_safe = score_candidate_metrics("LOW_VRAM", {
            "status": "ok", "prefill_tps": 1400.0, "decode_tps": 35.0, "ttft_ms": 500.0,
            "gpu0_free_mib": 3200.0, "gpu1_free_mib": 3000.0,
        })
        self.assertGreater(s_safe, 0.0)
        self.assertFalse(m_safe["rejected"])

        # 3. CODING / AGENTIC / LONG_CONTEXT flag insufficient workload coverage when synthetic-only
        _, m_code_syn = score_candidate_metrics("CODING", {"status": "ok", "prefill_tps": 1500.0, "decode_tps": 50.0, "ttft_ms": 500.0})
        self.assertFalse(m_code_syn["workload_coverage_sufficient"])

        s_ag_good, m_ag_good = score_candidate_metrics("AGENTIC", {
            "status": "ok", "prefill_tps": 1500.0, "decode_tps": 48.0, "ttft_ms": 400.0,
            "tool_success_rate": 0.95, "agentic_completion_ms": 2000.0,
        })
        s_ag_broken, _ = score_candidate_metrics("AGENTIC", {
            "status": "ok", "prefill_tps": 2000.0, "decode_tps": 80.0, "ttft_ms": 200.0,
            "tool_success_rate": 0.25, "agentic_completion_ms": 1000.0,
        })
        self.assertTrue(m_ag_good["workload_coverage_sufficient"])
        self.assertGreater(s_ag_good, 0.0)
        self.assertEqual(s_ag_broken, -math.inf)

    def test_three_stage_pipeline_cancel_resume_and_mismatch_rejection(self) -> None:
        db_path = self.tmp_path / "tune.db"
        resume_path = self.tmp_path / "resume_state.json"
        call_log: list[tuple[str, str]] = []

        def fake_eval(cand: dict[str, Any], stage: str, runs: int) -> dict[str, Any]:
            call_log.append((stage, cand["name"]))
            rc = cand["resolved_config"]
            # Simulate failure on one candidate and DFlash mismatch on another
            if cand["name"] == "layer_75_25_nodraft_g256on":
                return {"status": "error", "error": "simulated_oom"}
            if cand["name"] == "tensor_65_35_dflash8_cuda1_mirror0":
                # Requested DFlash, but engine returned draft_n=0 -> MUST be rejected as mismatch!
                return {"status": "ok", "prefill_tps": 1800.0, "decode_tps": 99.0, "ttft_ms": 300.0, "draft_n": 0, "gpu0_free_mib": 3000.0, "gpu1_free_mib": 3000.0}
            base_tg = 54.0 if (rc["split_mode"] == "tensor" and rc["draft_n_max"] == 8 and rc["mirror_lm_head"]) else (
                46.0 if rc["use_dflash"] else (36.0 if rc["use_g256"] else 30.0)
            )
            if rc["tensor_split"] == "67,33":
                base_tg += 1.5
            return {
                "status": "ok",
                "prefill_tps": 1650.0,
                "decode_tps": base_tg,
                "ttft_ms": 480.0,
                "energy_j_per_tok": 6.2,
                "gpu0_peak_vram_mib": 11500.0,
                "gpu1_peak_vram_mib": 8800.0,
                "gpu0_free_mib": 4800.0,
                "gpu1_free_mib": 3400.0,
                "draft_n": 100 if rc["use_dflash"] else None,
            }

        # Run 1: cancel after 3 candidates
        r1 = run_autotune_pipeline(
            model_path=str(self.glimmer_model),
            profile="FAST_DECODE",
            mode="full",
            draft_model=str(self.draft_file),
            engine_exe=self.fake_exe,
            is_patched=True,
            db_path=db_path,
            coarse_runs=1,
            refine_runs=2,
            top_k=2,
            resume_file=resume_path,
            cancel_check=lambda: len(call_log) >= 3,
            evaluator=fake_eval,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        self.assertEqual(r1["stop_reason"], "cancelled")
        self.assertEqual(len(call_log), 3)
        self.assertTrue(resume_path.exists())
        # Verify strict RFC 8259 JSON (no NaN/Infinity tokens)
        json.loads(resume_path.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

        # Run 2: resume without cancel -> skips the first 3 coarse candidates and completes all 3 stages!
        calls_before_resume = len(call_log)
        r2 = run_autotune_pipeline(
            model_path=str(self.glimmer_model),
            profile="FAST_DECODE",
            mode="full",
            draft_model=str(self.draft_file),
            engine_exe=self.fake_exe,
            is_patched=True,
            db_path=db_path,
            coarse_runs=1,
            refine_runs=2,
            top_k=2,
            resume_file=resume_path,
            cancel_check=None,
            evaluator=fake_eval,
            validate_paths=True,
            model_size_mib=16800.0,
        )
        self.assertEqual(r2["stop_reason"], "completed")
        self.assertFalse(r2["defaults_modified"])
        # No duplicate coarse evaluation for the 3 cached candidates
        coarse_calls = [name for (st, name) in call_log if st == "coarse"]
        self.assertEqual(len(coarse_calls), len(set(coarse_calls)))
        self.assertGreater(len(call_log), calls_before_resume)
        # All 3 stages ran
        stages_seen = {t["stage"] for t in r2["all_trials"]}
        self.assertEqual(stages_seen, {"coarse", "refine", "heldout"})
        # Winner must be the refined 67,33 neighbor with DFlash n=8 + MIRROR=1 (NOT the mismatched 99 tok/s fake!)
        self.assertIsNotNone(r2["winner"])
        self.assertEqual(r2["winner"]["tensor_split"], "67,33")
        self.assertEqual(r2["winner"]["draft_n_max"], 8)
        self.assertTrue(r2["winner"]["mirror_lm_head"])
        # Mismatched candidate was explicitly rejected
        mm = next(t for t in r2["all_trials"] if t["name"] == "tensor_65_35_dflash8_cuda1_mirror0")
        self.assertEqual(mm["status"], "mismatch")
        self.assertIsNone(mm["score"])

    def test_sqlite_v1_to_v2_nondestructive_migration(self) -> None:
        db_path = self.tmp_path / "legacy_v1.db"
        # Create authentic v1 schema + 2 historical rows
        c1 = sqlite3.connect(str(db_path))
        c1.execute(
            """
            CREATE TABLE autotune_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_name TEXT NOT NULL,
                profile TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                split_mode TEXT NOT NULL,
                tensor_split TEXT NOT NULL,
                tensor_overrides TEXT NOT NULL,
                kv_global TEXT NOT NULL,
                kv_swa TEXT NOT NULL,
                draft_n_max INTEGER NOT NULL,
                prefill_tps REAL NOT NULL,
                decode_tps REAL NOT NULL,
                ttft_ms REAL NOT NULL,
                energy_j_per_tok REAL NOT NULL,
                gpu0_peak_vram_mib REAL NOT NULL,
                gpu1_peak_vram_mib REAL NOT NULL,
                score REAL NOT NULL,
                raw_json TEXT NOT NULL
            )
            """
        )
        c1.execute(
            """
            INSERT INTO autotune_runs (
                timestamp, model_name, profile, candidate_name, split_mode, tensor_split,
                tensor_overrides, kv_global, kv_swa, draft_n_max, prefill_tps, decode_tps,
                ttft_ms, energy_j_per_tok, gpu0_peak_vram_mib, gpu1_peak_vram_mib, score, raw_json
            ) VALUES ('2026-04-01T10:00:00','Muse-Glimmer-1.5','FAST_DECODE','tensor_65_35','tensor','65,35','[]','f16','f16',0,1500.0,33.5,800.0,8.5,11200.0,8200.0,33.5,'{}')
            """
        )
        c1.commit()
        c1.close()

        # Migrate to v2
        c2 = init_db(db_path)
        ver = c2.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
        self.assertEqual(int(ver), SCHEMA_VERSION)
        cols = {r[1] for r in c2.execute("PRAGMA table_info(autotune_runs)").fetchall()}
        self.assertIn("actual_cmd_json", cols)
        self.assertIn("exclusion_reason", cols)
        self.assertIn("workload_sufficient", cols)
        # Backup file created & legacy row preserved untouched
        self.assertTrue(db_path.with_name(f"{db_path.name}.bak-v1").exists())
        rows = c2.execute("SELECT candidate_name, decode_tps FROM autotune_runs").fetchall()
        self.assertEqual(rows, [("tensor_65_35", 33.5)])
        c2.close()

        # NineCoreEngineManager history query remains 100% compatible
        mgr = NineCoreEngineManager(autotune_db_path=db_path, enable_gpu_poll=False)
        hist = mgr.get_autotune_history()
        mgr.shutdown()
        self.assertEqual(len(hist["runs"]), 1)
        self.assertEqual(hist["runs"][0]["candidate_name"], "tensor_65_35")


if __name__ == "__main__":
    unittest.main(verbosity=2)

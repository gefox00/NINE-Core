"""Automated verification test suite for Project NINE-Core (tests/test_nine_core.py).

Compatible with both `python -m unittest` (zero-dependency) and `pytest`.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "server"))


class TestNineCore(unittest.TestCase):
    def test_required_binaries_built(self) -> None:
        native_bins = [
            ROOT / "build" / "bin" / "nine-probe.exe",
            ROOT / "build" / "bin" / "nine-analyze.exe",
            ROOT / "build" / "bin" / "nine-plan.exe",
            ROOT / "build" / "bin" / "nine-kernel-bench.exe",
        ]
        engine_bins = [
            ROOT / "build-patched" / "bin" / "llama-server.exe",
            ROOT / "build-patched" / "bin" / "llama-bench.exe",
            ROOT / "build-patched" / "bin" / "llama-cli.exe",
            ROOT / "build-patched" / "bin" / "llama-perplexity.exe",
            ROOT / "build-patched" / "bin" / "ggml-cuda.dll",
        ]
        for b in native_bins + engine_bins:
            self.assertTrue(b.exists(), f"Missing built binary: {b}")

    def test_hardware_profile_valid(self) -> None:
        hp_path = ROOT / "profiles" / "hardware_profile.json"
        self.assertTrue(hp_path.exists())
        hp = json.loads(hp_path.read_text(encoding="utf-8"))
        self.assertEqual(hp["cpu"]["p_core_count"], 8)
        self.assertEqual(hp["cpu"]["p_core_mask_hex"].lower(), "0xc03c03")
        self.assertEqual(len(hp["gpus"]), 2)
        self.assertIn("4070 Ti SUPER", hp["gpus"][0]["name"])
        self.assertIn("3060", hp["gpus"][1]["name"])
        self.assertGreater(hp["gpus"][0]["bandwidth"]["stream_kernel_gbps"], 500.0)
        self.assertGreater(hp["gpus"][1]["bandwidth"]["stream_kernel_gbps"], 300.0)

    def test_model_analyses_and_g256_audit(self) -> None:
        glimmer = json.loads((ROOT / "profiles" / "muse-glimmer-1.5-30b.model.json").read_text(encoding="utf-8"))
        self.assertEqual(glimmer["architecture"], "muse-glimmer")
        self.assertEqual(glimmer["hparams"]["n_layers"], 52)
        self.assertEqual(glimmer["hparams"]["n_swa_layers"], 39)
        self.assertEqual(glimmer["hparams"]["n_global_layers"], 13)
        self.assertTrue(glimmer["q4k_uniform_g256_audit"]["is_lossless_g256_eligible"])
        self.assertEqual(
            glimmer["q4k_uniform_g256_audit"]["blocks_uniform"],
            glimmer["q4k_uniform_g256_audit"]["blocks_checked"],
        )

        dflash = json.loads((ROOT / "profiles" / "dflash2-glimmer-1.5.model.json").read_text(encoding="utf-8"))
        self.assertEqual(dflash["architecture"], "dflash")
        self.assertTrue(dflash["q4k_uniform_g256_audit"]["is_lossless_g256_eligible"])

        qwen_moe = json.loads((ROOT / "profiles" / "qwen3.5-35b-a3b.model.json").read_text(encoding="utf-8"))
        self.assertEqual(qwen_moe["model_class"], "MoE")
        self.assertFalse(qwen_moe["q4k_uniform_g256_audit"]["is_lossless_g256_eligible"])

    def test_asymmetric_planner_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_fd = Path(td) / "plan_fd.json"
            out_fp = Path(td) / "plan_fp.json"
            exe = ROOT / "build" / "bin" / "nine-plan.exe"
            hw = ROOT / "profiles" / "hardware_profile.json"
            mod = ROOT / "profiles" / "muse-glimmer-1.5-30b.model.json"

            subprocess.run(
                [str(exe), "--hw", str(hw), "--model", str(mod), "--profile", "FAST_DECODE", "--ctx", "16384", "--draft-mib", "1850", "--output", str(out_fd)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [str(exe), "--hw", str(hw), "--model", str(mod), "--profile", "FAST_PREFILL", "--ctx", "32768", "--draft-mib", "1850", "--output", str(out_fp)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            p_fd = json.loads(out_fd.read_text(encoding="utf-8"))
            p_fp = json.loads(out_fp.read_text(encoding="utf-8"))
            self.assertEqual(p_fd["candidates"][0]["split_mode"], "tensor")
            self.assertTrue(p_fd["candidates"][0]["wddm_safe"])
            self.assertEqual(p_fp["candidates"][0]["split_mode"], "layer")
            self.assertTrue(p_fp["candidates"][0]["wddm_safe"])

    def test_patches_and_notices_present(self) -> None:
        patches = [
            ROOT / "patches" / "pr35154-hybrid-swa-kv.patch",
            ROOT / "patches" / "0002-nine-core-mirror-lm-head-dflash-tensor.patch",
            ROOT / "patches" / "0003-nine-core-q4g256-cuda-hooks.patch",
        ]
        for p in patches:
            self.assertTrue(p.exists() and p.stat().st_size > 100, f"Invalid patch file: {p}")
        self.assertTrue((ROOT / "THIRD_PARTY_NOTICES.md").exists())
        self.assertTrue((ROOT / "src" / "server" / "ui" / "index.html").exists())

    def test_autotune_sqlite_history_recorded(self) -> None:
        db_path = ROOT / "profiles" / "autotune_history.db"
        if not db_path.exists():
            self.skipTest("autotune_history.db is generated locally on first autotune run")
        conn = sqlite3.connect(str(db_path))
        cur = conn.execute("SELECT COUNT(*), MAX(decode_tps) FROM autotune_runs")
        cnt, max_tps = cur.fetchone()
        conn.close()
        self.assertGreaterEqual(cnt, 5)
        self.assertGreater(max_tps, 32.0)

    def test_server_module_imports_and_profiles(self) -> None:
        import nine_server  # type: ignore

        expected_profiles = {
            "FAST_DECODE", "FAST_PREFILL", "BALANCED", "LONG_CONTEXT",
            "LOW_POWER", "LOW_VRAM", "AGENTIC", "CODING", "VISION",
        }
        self.assertTrue(expected_profiles.issubset(set(nine_server.OPERATING_PROFILES.keys())))
        mgr = nine_server.NineCoreEngineManager()
        exe, is_patched = mgr.resolve_engine_exe()
        self.assertTrue(is_patched)
        self.assertEqual(exe.name, "llama-server.exe")

    def test_benchmark_targets_achieved(self) -> None:
        champ = json.loads((ROOT / "benchmarks" / "results" / "chat_nine_tensor65_35_dflash_gpu1_n8_g256off.json").read_text(encoding="utf-8"))
        lms = json.loads((ROOT / "benchmarks" / "results" / "chat_lms_layer75_25_off.json").read_text(encoding="utf-8"))
        self.assertGreater(champ["decode_tps"]["median"], 60.0)
        self.assertGreater(champ["decode_tps"]["avg"], 65.0)
        self.assertGreater(champ["decode_tps"]["avg"], lms["decode_tps"]["avg"] * 2.4)
        self.assertLess(champ["energy_j_per_decode_token"], lms["energy_j_per_decode_token"] * 0.5)

    def test_operations_gui_assets_and_backend_helpers(self) -> None:
        import nine_server  # type: ignore

        ui_dir = ROOT / "src" / "server" / "ui"
        for fname in ("index.html", "styles.css", "app.js"):
            p = ui_dir / fname
            self.assertTrue(p.exists() and p.stat().st_size > 1000, f"Missing UI asset: {p}")
        self.assertTrue((ROOT / "scripts" / "launch_gui.ps1").exists())
        self.assertTrue((ROOT / "NINE-Core-GUI.bat").exists())

        html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("NINE-Core 運用コンソール", html)
        self.assertIn("/ui/app.js", html)
        self.assertIn("/ui/styles.css", html)

        # Verify read-only local model discovery & SQLite autotune history helper
        mgr = nine_server.NineCoreEngineManager()
        models = mgr.get_local_models(force=True)
        self.assertGreaterEqual(len(models), 1)
        self.assertTrue(any("Muse-Glimmer-1.5-30B-INT4-Q4_K" in m["name"] for m in models))
        hist = mgr.get_autotune_history(limit=10)
        self.assertGreaterEqual(len(hist["runs"]), 5)
        pcie = nine_server.query_pcie_throughput()
        self.assertIsInstance(pcie, dict)


if __name__ == "__main__":
    unittest.main(verbosity=2)

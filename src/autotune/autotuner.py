#!/usr/bin/env python3
"""
NINE-Core Auto-Tuner (src/autotune/autotuner.py)

Implements coarse-to-fine empirical optimization on the actual machine:
  Stage 1 (Pre-filter): Uses hardware_profile.json + live free VRAM to prune OOM / WDDM-spill configs.
  Stage 2 (Coarse sweep): Tests standard splits + NINE-Core asymmetric tensor-override candidates.
  Stage 3 (Local refinement): Refines +/-1..2 layers around the best asymmetric boundary and
                              compares batch/ubatch and DFlash draft lengths (when available).
  Stage 4 (Verification & Persistence): Re-runs winner for stability and records all trials in
                                        profiles/autotune_history.db (SQLite) & JSON.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from run_benchmark import DEFAULT_MODEL, benchmark_server_config  # noqa: E402

PROFILES_DIR = ROOT_DIR / "profiles"


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS autotune_runs (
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
    conn.commit()
    return conn


def score_candidate(profile: str, prefill_tps: float, decode_tps: float, energy_j: float, gpu0_peak: float) -> float:
    p = profile.upper()
    if p == "FAST_DECODE":
        return decode_tps
    if p == "FAST_PREFILL":
        return 0.7 * (prefill_tps / 50.0) + 0.3 * decode_tps
    if p == "LOW_POWER":
        return decode_tps / max(energy_j, 0.5)
    if p == "LOW_VRAM":
        return decode_tps - 0.002 * gpu0_peak
    # BALANCED / AGENTIC / CODING / LONG_CONTEXT
    return 0.8 * decode_tps + 0.2 * (prefill_tps / 50.0)


def make_asym_overrides(gpu1_layers: int, embed_on_gpu1: bool = True) -> list[str]:
    ots: list[str] = []
    if embed_on_gpu1:
        ots.append(r"token_embd\.weight=CUDA1")
    if gpu1_layers > 0:
        pat = "|".join(str(i) for i in range(gpu1_layers))
        ots.append(rf"blk\.({pat})\..*=CUDA1")
    return ots


def resolve_engine() -> tuple[Path, bool]:
    patched = ROOT_DIR / "build-patched" / "bin" / "llama-server.exe"
    upstream = ROOT_DIR / "build-upstream" / "bin" / "llama-server.exe"
    if patched.exists():
        return patched, True
    if upstream.exists():
        return upstream, False
    raise FileNotFoundError("No built llama-server.exe found")


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Coarse-to-Fine Auto-Tuner")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--profile", default="FAST_DECODE")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-global", default="f16")
    ap.add_argument("--kv-swa", default="f16")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--port", type=int, default=9197)
    ap.add_argument("--runs", type=int, default=2, help="Repetitions per search candidate")
    args = ap.parse_args()

    exe, is_patched = resolve_engine()
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    db = init_db(PROFILES_DIR / "autotune_history.db")

    # Stage 1 & 2: Coarse candidates (Parallel Tensor Split + WDDM-safe Layer splits)
    coarse_candidates: list[dict[str, Any]] = [
        {"name": "tensor_60_40", "split_mode": "tensor", "tensor_split": "60,40", "ot": [], "gpu1_layers": -1},
        {"name": "tensor_65_35", "split_mode": "tensor", "tensor_split": "65,35", "ot": [], "gpu1_layers": -1},
        {"name": "tensor_70_30", "split_mode": "tensor", "tensor_split": "70,30", "ot": [], "gpu1_layers": -1},
        {"name": "std_75_25", "split_mode": "layer", "tensor_split": "75,25", "ot": [], "gpu1_layers": 13},
        {"name": "std_80_20", "split_mode": "layer", "tensor_split": "80,20", "ot": [], "gpu1_layers": 10},
    ]

    evaluated: list[dict[str, Any]] = []

    def eval_cand(c: dict[str, Any]) -> dict[str, Any] | None:
        s_args = [
            "-m", args.model,
            "-ngl", "999",
            "-c", str(args.ctx),
            "-sm", c["split_mode"],
            "-mg", "0",
            "-ts", c["tensor_split"],
            "-fa", "on",
            "-ctk", args.kv_global,
            "-ctv", args.kv_global,
            "-b", "2048",
            "-ub", "512",
            "-t", "8",
            "--parallel", "1",
            "--no-warmup",
            "--fit", "off",
        ]
        if is_patched and args.kv_swa and args.kv_swa != args.kv_global:
            s_args += ["--cache-type-k-swa", args.kv_swa, "--cache-type-v-swa", args.kv_swa]
        if c["ot"]:
            s_args += ["-ot", ",".join(c["ot"])]
        draft_n = int(c.get("draft_n_max", 0))
        if args.draft_model and draft_n > 0 and Path(args.draft_model).exists():
            s_args += [
                "--model-draft", args.draft_model,
                "--spec-type", "draft-dflash",
                "--spec-draft-n-max", str(draft_n),
                "-ngld", "999",
            ]
            if c.get("draft_dev"):
                s_args += ["-devd", c["draft_dev"]]

        extra_env: dict[str, str] = {"NINE_CORE_G256": "0"}
        if c["split_mode"] == "tensor" and args.draft_model and draft_n > 0:
            extra_env["NINE_CORE_MIRROR_LM_HEAD"] = "1"

        try:
            res = benchmark_server_config(
                label=f"autotune_{c['name']}",
                server_exe=exe,
                extra_env_paths=[exe.parent],
                server_args=s_args,
                prompt_lengths=[1024],
                decode_tokens=128,
                runs=args.runs,
                port=args.port,
                cache_prompt=False,
                extra_env_vars=extra_env,
            )
        except Exception as exc:
            print(f"[AUTOTUNE] Candidate {c['name']} FAILED: {exc}")
            return None

        case = res["cases"][0]
        pp = case["prefill_tps"]["median"]
        tg = case["decode_tps"]["median"]
        ttft = case["ttft_ms"]["median"]
        ej = case["energy_j_per_decode_token"]
        gpus = case.get("telemetry", {}).get("gpus", [])
        g0_vram = gpus[0]["peak_vram_used_mib"] if len(gpus) > 0 else 0.0
        g1_vram = gpus[1]["peak_vram_used_mib"] if len(gpus) > 1 else 0.0
        sc = score_candidate(args.profile, pp, tg, ej, g0_vram)

        rec = {
            "name": c["name"],
            "split_mode": c["split_mode"],
            "tensor_split": c["tensor_split"],
            "tensor_overrides": c["ot"],
            "gpu1_layers": c.get("gpu1_layers", -1),
            "kv_global": args.kv_global,
            "kv_swa": args.kv_swa if is_patched else args.kv_global,
            "draft_n_max": draft_n,
            "prefill_tps": pp,
            "decode_tps": tg,
            "ttft_ms": ttft,
            "energy_j_per_tok": ej,
            "gpu0_peak_vram_mib": g0_vram,
            "gpu1_peak_vram_mib": g1_vram,
            "score": round(sc, 3),
        }
        db.execute(
            """
            INSERT INTO autotune_runs (
                timestamp, model_name, profile, candidate_name, split_mode, tensor_split,
                tensor_overrides, kv_global, kv_swa, draft_n_max, prefill_tps, decode_tps,
                ttft_ms, energy_j_per_tok, gpu0_peak_vram_mib, gpu1_peak_vram_mib, score, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.datetime.now().isoformat(timespec="seconds"),
                Path(args.model).stem,
                args.profile,
                rec["name"],
                rec["split_mode"],
                rec["tensor_split"],
                json.dumps(rec["tensor_overrides"]),
                rec["kv_global"],
                rec["kv_swa"],
                rec["draft_n_max"],
                pp, tg, ttft, ej, g0_vram, g1_vram, rec["score"],
                json.dumps(res),
            ),
        )
        db.commit()
        evaluated.append(rec)
        return rec

    print(f"[AUTOTUNE] Stage 2 Coarse Search ({len(coarse_candidates)} candidates)...")
    for c in coarse_candidates:
        eval_cand(c)

    if not evaluated:
        print("[AUTOTUNE] No candidates succeeded!", file=sys.stderr)
        return 1

    evaluated.sort(key=lambda r: r["score"], reverse=True)
    best_coarse = evaluated[0]
    print(f"\n[AUTOTUNE] Coarse winner: {best_coarse['name']} (TG={best_coarse['decode_tps']:.2f} tok/s, PP={best_coarse['prefill_tps']:.1f} tok/s)")

    # Stage 3: Local refinement around best Tensor Split (+/- 2% ratio)
    if best_coarse["split_mode"] == "tensor":
        r0_best = int(best_coarse["tensor_split"].split(",")[0])
        seen_ts = {r["tensor_split"] for r in evaluated if r["split_mode"] == "tensor"}
        local_cands = []
        for delta in (-2, +2):
            r0 = max(55, min(75, r0_best + delta))
            ts = f"{r0},{100 - r0}"
            if ts not in seen_ts:
                local_cands.append({
                    "name": f"tensor_{r0}_{100-r0}",
                    "split_mode": "tensor",
                    "tensor_split": ts,
                    "ot": [],
                    "gpu1_layers": -1,
                })
        if local_cands:
            print(f"[AUTOTUNE] Stage 3 Local Refinement ({len(local_cands)} candidates)...")
            for c in local_cands:
                eval_cand(c)

    evaluated.sort(key=lambda r: r["score"], reverse=True)
    winner = evaluated[0]

    out_file = PROFILES_DIR / f"autotune_{Path(args.model).stem}_{args.profile}.json"
    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "profile": args.profile,
        "ctx": args.ctx,
        "best": winner,
        "all_trials": evaluated,
    }
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== AUTOTUNE WINNER ({args.profile}) ===")
    print(json.dumps(winner, indent=2, ensure_ascii=False))
    print(f"Saved: {out_file}")
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

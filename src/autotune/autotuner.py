#!/usr/bin/env python3
"""
NINE-Core Production-Aligned Auto-Tuner (src/autotune/autotuner.py)

Key Guarantees (§3):
  1. Single source of truth: uses `src/core/engine_config.py` (`resolve_engine_config`,
     `build_engine_launch_spec`, `effective_config_fingerprint`) so candidate CLI args,
     env vars (`NINE_CORE_G256`, `NINE_CORE_MIRROR_LM_HEAD`), and guards match
     `src/server/nine_server.py` 100% — never leaking inherited environment variables.
  2. Full production candidate coverage (`--mode full`) plus explicit legacy mode
     (`--mode legacy-split`):
       - Baseline `layer 75,25` & `tensor 65,35` with Draft OFF and `G256` OFF/ON
       - DFlash-2 (`n=8`, `n=15`, `CUDA1`) with `MIRROR_LM_HEAD` ON/OFF when compatible
       - Respects empirical `dflash_g256_conflict_guard`, MoE WDDM guard, unpatched guard,
         and GPU0/GPU1 VRAM headroom budgets — recording every `exclusion_reason`.
  3. Local refinement preserves ALL parent settings (`use_dflash`, `draft_n_max`,
     `draft_dev`, `use_g256`, `mirror_lm_head`, `kv_global`, `kv_swa`, `batch`, `ubatch`).
  4. 3-Stage search pipeline with `--max-candidates`, `--time-budget-s`, `--cancel-file`,
     and `--resume <state_json>`:
       - Stage 1 (Coarse): fast single/low-repeat screening across candidate space
       - Stage 2 (Top-K Refine + Local): re-measure top-K & local split neighbors
       - Stage 3 (Held-out Verification): verify top finalists on unseen held-out prompts
  5. Workload-aligned profile objective functions (`CODING`, `AGENTIC`, `LONG_CONTEXT`,
     `LOW_POWER`, `LOW_VRAM`, `FAST_DECODE`, `FAST_PREFILL`, `BALANCED`):
       - Failed or missing-metric candidates are strictly rejected (`-inf`), never winning.
       - Explicitly reports `workload_coverage_sufficient` and refuses to claim optimality
         when profile-specific workload metrics were not actually measured.
  6. Non-destructive SQLite v1 -> v2 schema migration preserving existing `autotune_runs`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = ROOT_DIR / "src"
BENCH_DIR = ROOT_DIR / "benchmarks"
for p in (str(SRC_DIR), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.engine_config import (  # noqa: E402
    DEFAULT_DFLASH,
    DEFAULT_MODEL,
    OPERATING_PROFILES,
    PROFILES_DIR,
    ConfigValidationError,
    build_engine_launch_spec,
    effective_config_fingerprint,
    is_glimmer_model_name,
    is_moe_model_name,
    resolve_engine_config,
)

SCHEMA_VERSION = 2

# Additive columns introduced in v2 (all backward-compatible with v1 SELECT queries!)
V2_EXTRA_COLUMNS: list[tuple[str, str]] = [
    ("mode", "TEXT NOT NULL DEFAULT 'full'"),
    ("stage", "TEXT NOT NULL DEFAULT 'coarse'"),
    ("use_g256", "INTEGER NOT NULL DEFAULT 0"),
    ("mirror_lm_head", "INTEGER NOT NULL DEFAULT 0"),
    ("draft_dev", "TEXT NOT NULL DEFAULT ''"),
    ("fingerprint", "TEXT NOT NULL DEFAULT ''"),
    ("status", "TEXT NOT NULL DEFAULT 'ok'"),
    ("exclusion_reason", "TEXT NOT NULL DEFAULT ''"),
    ("workload_sufficient", "INTEGER NOT NULL DEFAULT 0"),
    ("gpu0_free_mib", "REAL NOT NULL DEFAULT 0.0"),
    ("gpu1_free_mib", "REAL NOT NULL DEFAULT 0.0"),
    ("requested_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("resolved_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("actual_cmd_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("actual_env_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("observed_effective_json", "TEXT NOT NULL DEFAULT '{}'"),
]


def init_db(db_path: Path) -> sqlite3.Connection:
    """Initializes or non-destructively migrates `autotune_history.db` from v1 to v2."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    existed = db_path.exists()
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
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )

    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(autotune_runs)").fetchall()}
    missing_cols = [(col, col_def) for col, col_def in V2_EXTRA_COLUMNS if col not in existing_cols]

    if missing_cols:
        # Take a non-destructive backup before migrating an existing populated v1 database
        if existed:
            row_count = int(conn.execute("SELECT COUNT(*) FROM autotune_runs").fetchone()[0])
            if row_count > 0:
                bak_path = db_path.with_name(f"{db_path.name}.bak-v1")
                if not bak_path.exists():
                    conn.commit()
                    shutil.copy2(db_path, bak_path)
        for col, col_def in missing_cols:
            conn.execute(f"ALTER TABLE autotune_runs ADD COLUMN {col} {col_def}")

    conn.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()
    return conn


def resolve_engine(prefer_patched: bool = True) -> tuple[Path, bool]:
    patched = ROOT_DIR / "build-patched" / "bin" / "llama-server.exe"
    upstream = ROOT_DIR / "build-upstream" / "bin" / "llama-server.exe"
    if prefer_patched and patched.exists():
        return patched, True
    if upstream.exists():
        return upstream, False
    raise FileNotFoundError("No built llama-server.exe found in build-patched/bin or build-upstream/bin")


def estimate_candidate_vram_mib(
    *,
    model_size_mib: float,
    split_mode: str,
    tensor_split: str,
    ctx: int,
    kv_global: str,
    kv_swa: str,
    use_dflash: bool,
    draft_dev: str,
    draft_size_mib: float = 1850.0,
) -> tuple[float, float]:
    """Conservative VRAM estimator per GPU (MiB) for pre-filtering OOM candidates."""
    r0, r1 = 0.65, 0.35
    if split_mode == "none":
        r0, r1 = 1.0, 0.0
    elif tensor_split and tensor_split != "auto":
        try:
            parts = [float(x) for x in tensor_split.split(",")]
            if len(parts) >= 2 and (parts[0] + parts[1]) > 0:
                tot = parts[0] + parts[1]
                r0, r1 = parts[0] / tot, parts[1] / tot
        except ValueError:
            pass

    def _kv_bytes_per_elem(q: str) -> float:
        ql = q.lower()
        if ql in ("q4_0", "q4_1"):
            return 0.5625
        if ql == "q8_0":
            return 1.0625
        return 2.0

    # Muse-Glimmer-1.5 scale (13 global + 39 SWA-2048 layers, 2 KV heads x 128 dim x K&V)
    global_kv_mib = (13 * ctx * 2 * 128 * 2 * _kv_bytes_per_elem(kv_global)) / (1024 * 1024)
    swa_kv_mib = (39 * min(ctx, 2048) * 2 * 128 * 2 * _kv_bytes_per_elem(kv_swa)) / (1024 * 1024)
    total_kv_mib = global_kv_mib + swa_kv_mib
    overhead_mib = 950.0 if split_mode == "tensor" else 700.0

    gpu0 = model_size_mib * r0 + total_kv_mib * r0 + overhead_mib
    gpu1 = model_size_mib * r1 + total_kv_mib * r1 + (overhead_mib * 0.7 if r1 > 0 else 0.0)
    if use_dflash:
        if draft_dev.upper() == "CUDA0":
            gpu0 += draft_size_mib
        else:
            gpu1 += draft_size_mib
    return round(gpu0, 1), round(gpu1, 1)


def generate_candidates(
    *,
    model_path: str,
    profile: str,
    mode: str = "full",
    ctx: int | None = None,
    kv_global: str | None = None,
    kv_swa: str | None = None,
    batch: int | None = None,
    ubatch: int | None = None,
    threads: int = 8,
    draft_model: str = "",
    is_patched: bool = True,
    engine_exe: Path = Path("llama-server.exe"),
    backend_port: int = 9197,
    validate_paths: bool = False,
    vram_budget_mib: tuple[float, float] = (15600.0, 11800.0),
    model_size_mib: float | None = None,
    include_guarded: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generates validated, deduplicated candidate specs AND explicit excluded records.

    Returns `(active_candidates, excluded_candidates)`.
    Every candidate includes `requested_config`, `resolved_config`, `actual_cmd`,
    `actual_env`, `fingerprint`, and `estimated_vram_mib`.
    """
    prof_key = profile.upper()
    if prof_key not in OPERATING_PROFILES:
        raise ConfigValidationError(f"Unknown profile '{profile}'", field="profile")
    preset = OPERATING_PROFILES[prof_key]

    eff_ctx = int(ctx if ctx is not None else preset["ctx"])
    eff_kv_g = str(kv_global if kv_global is not None else preset["kv_global"]).lower()
    eff_kv_s = str(kv_swa if kv_swa is not None else preset["kv_swa"]).lower()
    eff_batch = int(batch if batch is not None else preset["batch"])
    eff_ubatch = int(ubatch if ubatch is not None else preset["ubatch"])

    if model_size_mib is None:
        mp = Path(model_path)
        model_size_mib = round(mp.stat().st_size / (1024 * 1024), 1) if mp.exists() else 16800.0

    is_moe = is_moe_model_name(model_path)
    is_glimmer = is_glimmer_model_name(model_path)
    eff_draft_path = draft_model.strip() or (DEFAULT_DFLASH if is_glimmer else "")
    draft_available = bool(eff_draft_path) and (not validate_paths or Path(eff_draft_path).exists())

    raw_specs: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    if mode == "legacy-split":
        raw_specs = [
            {"name": "tensor_60_40", "split_mode": "tensor", "tensor_split": "60,40", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "tensor_65_35", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "tensor_70_30", "split_mode": "tensor", "tensor_split": "70,30", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "layer_75_25", "split_mode": "layer", "tensor_split": "75,25", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "layer_80_20", "split_mode": "layer", "tensor_split": "80,20", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
        ]
    else:
        # Production-aligned full matrix (§3):
        # 1. Core baselines: layer 75/25 & tensor 65/35 with Draft OFF and G256 OFF/ON
        raw_specs.extend([
            {"name": "layer_75_25_nodraft_g256off", "split_mode": "layer", "tensor_split": "75,25", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "layer_75_25_nodraft_g256on", "split_mode": "layer", "tensor_split": "75,25", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": True, "mirror_lm_head": False},
            {"name": "tensor_65_35_nodraft_g256off", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": False, "mirror_lm_head": False},
            {"name": "tensor_65_35_nodraft_g256on", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": False, "draft_n_max": 0, "draft_dev": "", "use_g256": True, "mirror_lm_head": False},
            # 2. DFlash-2 sweep (n=8, n=15 on CUDA1; MIRROR_LM_HEAD ON/OFF for tensor 65/35 + layer 75/25)
            {"name": "tensor_65_35_dflash8_cuda1_mirror1", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": True, "draft_n_max": 8, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": True},
            {"name": "tensor_65_35_dflash8_cuda1_mirror0", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": True, "draft_n_max": 8, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": False},
            {"name": "tensor_65_35_dflash15_cuda1_mirror1", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": True, "draft_n_max": 15, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": True},
            {"name": "tensor_65_35_dflash15_cuda1_mirror0", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": True, "draft_n_max": 15, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": False},
            {"name": "layer_75_25_dflash8_cuda1", "split_mode": "layer", "tensor_split": "75,25", "use_dflash": True, "draft_n_max": 8, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": False},
            {"name": "layer_75_25_dflash15_cuda1", "split_mode": "layer", "tensor_split": "75,25", "use_dflash": True, "draft_n_max": 15, "draft_dev": "CUDA1", "use_g256": False, "mirror_lm_head": False},
            # Guarded reference pair (excluded by default under empirical dflash_g256_conflict_guard!)
            {"name": "tensor_65_35_dflash8_g256on_guarded", "split_mode": "tensor", "tensor_split": "65,35", "use_dflash": True, "draft_n_max": 8, "draft_dev": "CUDA1", "use_g256": True, "mirror_lm_head": True},
        ])

    active: list[dict[str, Any]] = []
    seen_fps: dict[str, str] = {}

    for spec in raw_specs:
        req: dict[str, Any] = {
            "profile": prof_key,
            "model": model_path,
            "ctx": eff_ctx,
            "kv_global": eff_kv_g,
            "kv_swa": eff_kv_s,
            "batch": eff_batch,
            "ubatch": eff_ubatch,
            "threads": threads,
            "split_mode": spec["split_mode"],
            "tensor_split": spec["tensor_split"],
            "tensor_overrides": list(spec.get("tensor_overrides", [])),
            "use_dflash": bool(spec["use_dflash"]),
            "draft_n_max": int(spec["draft_n_max"]),
            "draft_dev": str(spec["draft_dev"]),
            "use_g256": bool(spec["use_g256"]),
            "mirror_lm_head": bool(spec["mirror_lm_head"]),
            "use_vision": False,
        }
        if req["use_dflash"] and eff_draft_path:
            req["draft_model"] = eff_draft_path

        # Explicit pre-filter guards (record exclusion_reason rather than silently mutating!)
        reason = ""
        if is_moe and req["split_mode"] == "tensor":
            reason = "moe_wddm_guard: MoE models stall under -sm tensor on WDDM"
        elif eff_ctx >= 262144 and req["split_mode"] == "tensor":
            reason = f"extreme_ctx_guard: ctx={eff_ctx} >= 262144 requires layer split for VRAM safety"
        elif eff_ctx >= 262144 and req["use_dflash"]:
            reason = f"extreme_ctx_guard: ctx={eff_ctx} >= 262144 reserves VRAM for KV cache (no DFlash)"
        elif req["use_dflash"] and (not is_glimmer and not draft_model.strip()):
            reason = "dflash_model_mismatch: default DFlash-2 drafter is Muse-Glimmer-1.5 only"
        elif req["use_dflash"] and not draft_available:
            reason = f"dflash_missing: draft model file not found ({eff_draft_path or 'none'})"
        elif req["use_dflash"] and req["use_g256"] and not include_guarded:
            reason = "dflash_g256_conflict_guard: empirical ~3x regression combining scalar Q4_G256 with DFlash M>=4"
        elif not is_patched and req["use_g256"]:
            reason = "unpatched_engine: Q4_G256 requires patch 0003"
        elif not is_patched and req["mirror_lm_head"]:
            reason = "unpatched_engine: NINE_CORE_MIRROR_LM_HEAD requires patch 0002"

        est_g0, est_g1 = estimate_candidate_vram_mib(
            model_size_mib=model_size_mib,
            split_mode=req["split_mode"],
            tensor_split=req["tensor_split"],
            ctx=eff_ctx,
            kv_global=eff_kv_g,
            kv_swa=eff_kv_s,
            use_dflash=req["use_dflash"],
            draft_dev=req["draft_dev"],
        )
        if not reason and (est_g0 > vram_budget_mib[0] or est_g1 > vram_budget_mib[1]):
            reason = (
                f"vram_budget_exceeded: est GPU0={est_g0:.0f}/{vram_budget_mib[0]:.0f} MiB, "
                f"GPU1={est_g1:.0f}/{vram_budget_mib[1]:.0f} MiB"
            )

        if reason:
            excluded.append({
                "name": spec["name"],
                "requested_config": req,
                "estimated_vram_mib": {"gpu0": est_g0, "gpu1": est_g1},
                "exclusion_reason": reason,
            })
            continue

        resolved = resolve_engine_config(
            req,
            is_patched=is_patched,
            default_threads=threads,
            validate_paths=validate_paths,
            default_model=model_path,
            default_dflash=eff_draft_path or DEFAULT_DFLASH,
        )
        cmd, env_flags = build_engine_launch_spec(
            resolved,
            engine_exe=engine_exe,
            backend_port=backend_port,
            no_warmup=True,
        )
        # Extract placement subset for fingerprint consistency with nine_server.py
        place_args = ["-sm", resolved["split_mode"], "-mg", str(resolved.get("main_gpu", 0)), "--fit", "off"]
        if resolved["split_mode"] != "none" and resolved["tensor_split"] and resolved["tensor_split"] != "auto":
            place_args += ["-ts", resolved["tensor_split"]]
        if resolved["tensor_overrides"]:
            place_args += ["-ot", ",".join(resolved["tensor_overrides"])]

        fp = effective_config_fingerprint(resolved, engine_exe=engine_exe, place_args=place_args, env_flags=env_flags)
        if fp in seen_fps:
            excluded.append({
                "name": spec["name"],
                "requested_config": req,
                "resolved_config": resolved,
                "fingerprint": fp,
                "exclusion_reason": f"duplicate_effective_fingerprint_of:{seen_fps[fp]}",
            })
            continue

        seen_fps[fp] = spec["name"]
        active.append({
            "name": spec["name"],
            "requested_config": req,
            "resolved_config": resolved,
            "actual_cmd": cmd,
            "actual_env": env_flags,
            "fingerprint": fp,
            "estimated_vram_mib": {"gpu0": est_g0, "gpu1": est_g1},
        })

    return active, excluded


def generate_local_refinements(
    parent_candidate: dict[str, Any],
    *,
    seen_fingerprints: set[str],
    is_patched: bool,
    engine_exe: Path,
    backend_port: int,
    validate_paths: bool = False,
    vram_budget_mib: tuple[float, float] = (15600.0, 11800.0),
    model_size_mib: float = 16800.0,
) -> list[dict[str, Any]]:
    """Generates local split-ratio neighbors while PRESERVING ALL parent settings!"""
    parent_req = dict(parent_candidate["requested_config"])
    sm = parent_req["split_mode"]
    ts = str(parent_req.get("tensor_split", ""))
    if sm not in ("tensor", "layer") or "," not in ts:
        return []
    try:
        r0_best = int(round(float(ts.split(",")[0])))
    except ValueError:
        return []

    deltas = (-2, +2) if sm == "tensor" else (-5, +5)
    lo, hi = (55, 75) if sm == "tensor" else (60, 85)
    neighbors: list[dict[str, Any]] = []

    for d in deltas:
        r0 = max(lo, min(hi, r0_best + d))
        if r0 == r0_best:
            continue
        new_ts = f"{r0},{100 - r0}"
        # Inherit EVERY parent field (use_dflash, draft_n_max, draft_dev, use_g256, mirror_lm_head, kv, batch, etc.)!
        child_req = dict(parent_req)
        child_req["tensor_split"] = new_ts

        est_g0, est_g1 = estimate_candidate_vram_mib(
            model_size_mib=model_size_mib,
            split_mode=sm,
            tensor_split=new_ts,
            ctx=int(child_req["ctx"]),
            kv_global=str(child_req["kv_global"]),
            kv_swa=str(child_req["kv_swa"]),
            use_dflash=bool(child_req["use_dflash"]),
            draft_dev=str(child_req.get("draft_dev", "")),
        )
        if est_g0 > vram_budget_mib[0] or est_g1 > vram_budget_mib[1]:
            continue

        resolved = resolve_engine_config(
            child_req,
            is_patched=is_patched,
            default_threads=int(child_req.get("threads", 8)),
            validate_paths=validate_paths,
            default_model=str(child_req["model"]),
            default_dflash=str(child_req.get("draft_model") or DEFAULT_DFLASH),
        )
        cmd, env_flags = build_engine_launch_spec(
            resolved,
            engine_exe=engine_exe,
            backend_port=backend_port,
            no_warmup=True,
        )
        place_args = ["-sm", resolved["split_mode"], "-mg", str(resolved.get("main_gpu", 0)), "--fit", "off", "-ts", resolved["tensor_split"]]
        if resolved["tensor_overrides"]:
            place_args += ["-ot", ",".join(resolved["tensor_overrides"])]
        fp = effective_config_fingerprint(resolved, engine_exe=engine_exe, place_args=place_args, env_flags=env_flags)
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)

        suffix = f"local_{r0}_{100 - r0}"
        neighbors.append({
            "name": f"{parent_candidate['name']}__{suffix}",
            "parent_name": parent_candidate["name"],
            "requested_config": child_req,
            "resolved_config": resolved,
            "actual_cmd": cmd,
            "actual_env": env_flags,
            "fingerprint": fp,
            "estimated_vram_mib": {"gpu0": est_g0, "gpu1": est_g1},
        })
    return neighbors


def score_candidate_metrics(
    profile: str,
    metrics: dict[str, Any],
    *,
    vram_totals_mib: tuple[float, float] = (16376.0, 12288.0),
) -> tuple[float, dict[str, Any]]:
    """Workload-aligned objective scoring.

    STRICT RULES:
      - Failed runs, invalid/missing core metrics, or zero success rate -> `-inf` (NEVER wins!).
      - Evaluates BOTH GPU0 & GPU1 headroom for LOW_VRAM.
      - Explicitly flags `workload_coverage_sufficient=False` when a workload-specific profile
        (CODING / AGENTIC / LONG_CONTEXT / LOW_POWER) was only tested with synthetic prompts.
    """
    p = profile.upper()
    if metrics.get("status", "ok") != "ok" or metrics.get("error"):
        return -math.inf, {"rejected": True, "reason": str(metrics.get("error") or "candidate_failed"), "workload_coverage_sufficient": False}

    pp = metrics.get("prefill_tps")
    tg = metrics.get("decode_tps")
    ttft = metrics.get("ttft_ms")
    if pp is None or tg is None or ttft is None or float(tg) <= 0.0 or float(pp) <= 0.0:
        return -math.inf, {"rejected": True, "reason": "missing_or_nonpositive_throughput_metrics", "workload_coverage_sufficient": False}

    pp_f = float(pp)
    tg_f = float(tg)
    ttft_f = float(ttft)
    ej = float(metrics.get("energy_j_per_tok") or 0.0)
    g0_peak = float(metrics.get("gpu0_peak_vram_mib") or 0.0)
    g1_peak = float(metrics.get("gpu1_peak_vram_mib") or 0.0)
    g0_free = float(metrics.get("gpu0_free_mib", max(0.0, vram_totals_mib[0] - g0_peak)))
    g1_free = float(metrics.get("gpu1_free_mib", max(0.0, vram_totals_mib[1] - g1_peak)))
    success_rate = metrics.get("task_success_rate")
    if success_rate is not None and float(success_rate) <= 0.0:
        return -math.inf, {"rejected": True, "reason": "zero_task_success_rate", "workload_coverage_sufficient": True}

    meta: dict[str, Any] = {
        "rejected": False,
        "reason": "",
        "workload_coverage_sufficient": True,
        "notes": [],
    }

    if p == "FAST_DECODE":
        score = tg_f
    elif p == "FAST_PREFILL":
        score = 0.7 * (pp_f / 50.0) + 0.3 * tg_f - 0.002 * ttft_f
    elif p == "CODING":
        comp_ms = metrics.get("coding_completion_ms")
        sr = metrics.get("task_success_rate")
        if comp_ms is not None and sr is not None and float(comp_ms) > 0:
            score = (10000.0 / float(comp_ms)) * float(sr) * 100.0
        else:
            meta["workload_coverage_sufficient"] = False
            meta["notes"].append("coding_workload_missing_using_throughput_proxy_do_not_claim_optimal")
            tot_ms = float(metrics.get("total_latency_ms") or max(1.0, (128.0 / tg_f) * 1000.0 + ttft_f))
            score = 0.65 * tg_f + 0.35 * (10000.0 / max(tot_ms, 1.0))
    elif p == "AGENTIC":
        tool_sr = metrics.get("tool_success_rate")
        comp_ms = metrics.get("agentic_completion_ms")
        if tool_sr is not None and comp_ms is not None and float(comp_ms) > 0:
            if float(tool_sr) < 0.5:
                return -math.inf, {"rejected": True, "reason": f"tool_success_rate_below_0.5 ({tool_sr})", "workload_coverage_sufficient": True}
            score = (10000.0 / float(comp_ms)) * float(tool_sr) * 100.0
        else:
            meta["workload_coverage_sufficient"] = False
            meta["notes"].append("agentic_multiturn_tool_workload_missing_do_not_claim_optimal")
            score = 0.6 * tg_f + 0.4 * (pp_f / 50.0) - 0.003 * ttft_f
    elif p == "LONG_CONTEXT":
        actual_in = int(metrics.get("actual_prompt_tokens") or 0)
        niah_acc = metrics.get("niah_accuracy")
        if actual_in >= 8192 and niah_acc is not None:
            if float(niah_acc) <= 0.0:
                return -math.inf, {"rejected": True, "reason": "zero_niah_accuracy", "workload_coverage_sufficient": True}
            score = float(niah_acc) * math.log2(max(2, actual_in)) * 10.0 + 0.2 * tg_f + 0.1 * (pp_f / 50.0)
        else:
            meta["workload_coverage_sufficient"] = False
            meta["notes"].append("long_context_niah_workload_missing_do_not_claim_optimal")
            score = 0.5 * (pp_f / 50.0) + 0.5 * tg_f
    elif p == "LOW_POWER":
        j_task = metrics.get("energy_j_per_success_task")
        sr = metrics.get("task_success_rate")
        max_ttft = float(metrics.get("max_ttft_ms_budget", 5000.0))
        if ttft_f > max_ttft:
            return -math.inf, {"rejected": True, "reason": f"ttft_exceeds_low_power_budget ({ttft_f:.1f}ms > {max_ttft:.1f}ms)", "workload_coverage_sufficient": j_task is not None}
        if j_task is not None and float(j_task) > 0 and sr is not None:
            if float(sr) < 0.8:
                return -math.inf, {"rejected": True, "reason": f"quality_below_0.8 ({sr})", "workload_coverage_sufficient": True}
            score = (1000.0 / float(j_task)) * float(sr)
        else:
            meta["workload_coverage_sufficient"] = False
            meta["notes"].append("task_energy_missing_using_gpu_only_j_per_tok")
            if ej <= 0.0:
                return -math.inf, {"rejected": True, "reason": "missing_gpu_power_measurement", "workload_coverage_sufficient": False}
            score = tg_f / max(ej, 0.25)
    elif p == "LOW_VRAM":
        # Strictly evaluate BOTH GPU0 and GPU1 headroom!
        min_headroom = min(g0_free, g1_free)
        if min_headroom < 512.0:
            return -math.inf, {
                "rejected": True,
                "reason": f"dual_gpu_headroom_below_512mib (gpu0_free={g0_free:.0f}, gpu1_free={g1_free:.0f})",
                "workload_coverage_sufficient": True,
            }
        # Reward balanced dual-GPU headroom + decode throughput
        score = tg_f + 0.006 * min_headroom + 0.002 * (g0_free + g1_free)
    else:
        # BALANCED / VISION
        sr_mult = float(success_rate) if success_rate is not None else 1.0
        score = (0.75 * tg_f + 0.25 * (pp_f / 50.0) - 0.001 * ttft_f) * sr_mult

    return round(score, 4), meta


def verify_observed_effective(
    resolved: dict[str, Any],
    trial_metrics: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Checks whether the measured run actually executed as requested (e.g., DFlash active)."""
    observed: dict[str, Any] = {
        "dflash_requested": bool(resolved.get("use_dflash")),
        "draft_n_observed": trial_metrics.get("draft_n"),
        "g256_requested": bool(resolved.get("use_g256")),
        "mirror_lm_head_requested": bool(resolved.get("mirror_lm_head")),
    }
    mismatch = ""
    if resolved.get("use_dflash") and int(resolved.get("draft_n_max", 0)) > 0:
        dn = trial_metrics.get("draft_n")
        if dn is not None and int(dn) == 0:
            mismatch = "requested_dflash_not_active_in_timings (draft_n==0)"
            observed["dflash_effective"] = False
        else:
            observed["dflash_effective"] = True
    else:
        observed["dflash_effective"] = False
    return observed, mismatch


def run_autotune_pipeline(
    *,
    model_path: str,
    profile: str,
    mode: str = "full",
    ctx: int | None = None,
    kv_global: str | None = None,
    kv_swa: str | None = None,
    draft_model: str = "",
    engine_exe: Path,
    is_patched: bool,
    db_path: Path,
    port: int = 9197,
    coarse_runs: int = 1,
    refine_runs: int = 3,
    top_k: int = 2,
    max_candidates: int = 30,
    time_budget_s: float = 3600.0,
    resume_file: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
    evaluator: Callable[[dict[str, Any], str, int], dict[str, Any]] | None = None,
    validate_paths: bool = True,
    vram_budget_mib: tuple[float, float] = (15600.0, 11800.0),
    model_size_mib: float | None = None,
) -> dict[str, Any]:
    """3-stage production-aligned Auto-Tuner with budget, cancel, and resume support.

    `evaluator(candidate, stage, runs) -> metrics_dict` is injectable for deterministic
    fixture testing without touching any GPU.
    """
    t0 = time.monotonic()
    prof_key = profile.upper()
    db = init_db(db_path)

    candidates, excluded = generate_candidates(
        model_path=model_path,
        profile=prof_key,
        mode=mode,
        ctx=ctx,
        kv_global=kv_global,
        kv_swa=kv_swa,
        draft_model=draft_model,
        is_patched=is_patched,
        engine_exe=engine_exe,
        backend_port=port,
        validate_paths=validate_paths,
        vram_budget_mib=vram_budget_mib,
        model_size_mib=model_size_mib,
    )

    state: dict[str, Any] = {
        "completed_keys": {},  # f"{stage}:{fingerprint}" -> trial record
        "all_trials": [],
    }
    if resume_file is not None and resume_file.exists():
        try:
            loaded = json.loads(resume_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("completed_keys"), dict):
                state = loaded
        except Exception:
            pass

    def _save_resume() -> None:
        if resume_file is not None:
            resume_file.parent.mkdir(parents=True, exist_ok=True)
            resume_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    def _budget_exhausted() -> tuple[bool, str]:
        if cancel_check is not None and cancel_check():
            return True, "cancelled"
        if (time.monotonic() - t0) >= time_budget_s:
            return True, "time_budget_exceeded"
        if len(state["all_trials"]) >= max_candidates:
            return True, "max_candidates_reached"
        return False, ""

    def _default_evaluator(cand: dict[str, Any], stage: str, runs: int) -> dict[str, Any]:
        from run_benchmark import benchmark_server_config  # lazy import to avoid top-level side effects

        res_cfg = cand["resolved_config"]
        cmd = cand["actual_cmd"]
        # benchmark_server_config prepends [exe, --host, 127.0.0.1, --port, port]
        # Build matching server_args slice cleanly after "--port", str(port)
        port_idx = cmd.index("--port")
        s_args = cmd[port_idx + 2:]
        prompts = [2048] if stage == "heldout" else [1024]
        dec_n = 192 if stage == "heldout" else 128
        try:
            res = benchmark_server_config(
                label=f"autotune_{stage}_{cand['name']}",
                server_exe=engine_exe,
                extra_env_paths=[engine_exe.parent],
                server_args=s_args,
                prompt_lengths=prompts,
                decode_tokens=dec_n,
                runs=runs,
                port=port,
                cache_prompt=False,
                extra_env_vars=cand["actual_env"],
            )
            case = res["cases"][0]
            gpus = case.get("telemetry", {}).get("gpus", [])
            g0_peak = gpus[0]["peak_vram_used_mib"] if len(gpus) > 0 else 0.0
            g1_peak = gpus[1]["peak_vram_used_mib"] if len(gpus) > 1 else 0.0
            g0_free = gpus[0]["min_vram_free_mib"] if len(gpus) > 0 else max(0.0, 16376.0 - g0_peak)
            g1_free = gpus[1]["min_vram_free_mib"] if len(gpus) > 1 else max(0.0, 12288.0 - g1_peak)
            trials = case.get("trials", [])
            draft_ns = [t.get("draft_n") for t in trials if t.get("draft_n") is not None]
            return {
                "status": "ok",
                "prefill_tps": case["prefill_tps"]["median"],
                "decode_tps": case["decode_tps"]["median"],
                "ttft_ms": case["ttft_ms"]["median"],
                "total_latency_ms": case["total_latency_ms"]["median"],
                "energy_j_per_tok": case["energy_j_per_decode_token"],
                "gpu0_peak_vram_mib": g0_peak,
                "gpu1_peak_vram_mib": g1_peak,
                "gpu0_free_mib": g0_free,
                "gpu1_free_mib": g1_free,
                "actual_prompt_tokens": int(case.get("actual_prompt_tokens_avg", prompts[0])),
                "draft_n": max(draft_ns) if draft_ns else (0 if res_cfg["use_dflash"] else None),
                "raw": res,
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    eval_fn = evaluator or _default_evaluator
    stop_reason = "completed"

    def _run_one(cand: dict[str, Any], stage: str, runs: int) -> dict[str, Any] | None:
        nonlocal stop_reason
        ckey = f"{stage}:{cand['fingerprint']}"
        if ckey in state["completed_keys"]:
            return state["completed_keys"][ckey]
        exhausted, reason = _budget_exhausted()
        if exhausted:
            stop_reason = reason
            return None

        raw_m = eval_fn(cand, stage, runs)
        res_cfg = cand["resolved_config"]
        observed, mismatch = verify_observed_effective(res_cfg, raw_m)
        if mismatch and raw_m.get("status", "ok") == "ok":
            raw_m = dict(raw_m)
            raw_m["status"] = "mismatch"
            raw_m["error"] = mismatch

        sc, sc_meta = score_candidate_metrics(prof_key, raw_m)
        rec = {
            "name": cand["name"],
            "stage": stage,
            "mode": mode,
            "fingerprint": cand["fingerprint"],
            "status": raw_m.get("status", "ok") if not sc_meta["rejected"] else (raw_m.get("status") if raw_m.get("status") != "ok" else "rejected"),
            "exclusion_reason": sc_meta["reason"] if sc_meta["rejected"] else "",
            "workload_coverage_sufficient": bool(sc_meta["workload_coverage_sufficient"]),
            "score_notes": list(sc_meta.get("notes", [])),
            "split_mode": res_cfg["split_mode"],
            "tensor_split": res_cfg["tensor_split"],
            "tensor_overrides": list(res_cfg["tensor_overrides"]),
            "kv_global": res_cfg["kv_global"],
            "kv_swa": res_cfg["kv_swa"],
            "use_dflash": bool(res_cfg["use_dflash"]),
            "draft_n_max": int(res_cfg["draft_n_max"]),
            "draft_dev": str(res_cfg["draft_dev"]),
            "use_g256": bool(res_cfg["use_g256"]),
            "mirror_lm_head": bool(res_cfg["mirror_lm_head"]),
            "prefill_tps": float(raw_m.get("prefill_tps") or 0.0),
            "decode_tps": float(raw_m.get("decode_tps") or 0.0),
            "ttft_ms": float(raw_m.get("ttft_ms") or 0.0),
            "energy_j_per_tok": float(raw_m.get("energy_j_per_tok") or 0.0),
            "gpu0_peak_vram_mib": float(raw_m.get("gpu0_peak_vram_mib") or 0.0),
            "gpu1_peak_vram_mib": float(raw_m.get("gpu1_peak_vram_mib") or 0.0),
            "gpu0_free_mib": float(raw_m.get("gpu0_free_mib") or 0.0),
            "gpu1_free_mib": float(raw_m.get("gpu1_free_mib") or 0.0),
            "score": sc if math.isfinite(sc) else None,
            "requested_config": cand["requested_config"],
            "resolved_config": res_cfg,
            "actual_cmd": cand["actual_cmd"],
            "actual_env": cand["actual_env"],
            "observed_effective": observed,
        }

        db.execute(
            """
            INSERT INTO autotune_runs (
                timestamp, model_name, profile, candidate_name, split_mode, tensor_split,
                tensor_overrides, kv_global, kv_swa, draft_n_max, prefill_tps, decode_tps,
                ttft_ms, energy_j_per_tok, gpu0_peak_vram_mib, gpu1_peak_vram_mib, score, raw_json,
                mode, stage, use_g256, mirror_lm_head, draft_dev, fingerprint, status,
                exclusion_reason, workload_sufficient, gpu0_free_mib, gpu1_free_mib,
                requested_json, resolved_json, actual_cmd_json, actual_env_json, observed_effective_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.datetime.now().isoformat(timespec="seconds"),
                Path(model_path).stem,
                prof_key,
                rec["name"],
                rec["split_mode"],
                rec["tensor_split"],
                json.dumps(rec["tensor_overrides"]),
                rec["kv_global"],
                rec["kv_swa"],
                rec["draft_n_max"],
                rec["prefill_tps"],
                rec["decode_tps"],
                rec["ttft_ms"],
                rec["energy_j_per_tok"],
                rec["gpu0_peak_vram_mib"],
                rec["gpu1_peak_vram_mib"],
                rec["score"] if rec["score"] is not None else -1e9,
                json.dumps(raw_m, default=str),
                mode,
                stage,
                int(rec["use_g256"]),
                int(rec["mirror_lm_head"]),
                rec["draft_dev"],
                rec["fingerprint"],
                rec["status"],
                rec["exclusion_reason"],
                int(rec["workload_coverage_sufficient"]),
                rec["gpu0_free_mib"],
                rec["gpu1_free_mib"],
                json.dumps(rec["requested_config"]),
                json.dumps(rec["resolved_config"]),
                json.dumps(rec["actual_cmd"]),
                json.dumps(rec["actual_env"]),
                json.dumps(rec["observed_effective"]),
            ),
        )
        db.commit()

        state["completed_keys"][ckey] = rec
        state["all_trials"].append(rec)
        _save_resume()
        return rec

    # Stage 1: Coarse screening
    coarse_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for c in candidates:
        rec = _run_one(c, "coarse", coarse_runs)
        if rec is None:
            break
        coarse_records.append((c, rec))

    valid_coarse = [(c, r) for (c, r) in coarse_records if r["score"] is not None]
    valid_coarse.sort(key=lambda pair: float(pair[1]["score"]), reverse=True)

    # Stage 2: Top-K re-measure + Local refinements preserving ALL parent fields!
    refine_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_fps = {c["fingerprint"] for c in candidates}
    if valid_coarse and stop_reason == "completed":
        top_parents = valid_coarse[: max(1, top_k)]
        local_neighbors: list[dict[str, Any]] = []
        best_parent_cand = top_parents[0][0]
        local_neighbors = generate_local_refinements(
            best_parent_cand,
            seen_fingerprints=seen_fps,
            is_patched=is_patched,
            engine_exe=engine_exe,
            backend_port=port,
            validate_paths=validate_paths,
            vram_budget_mib=vram_budget_mib,
            model_size_mib=model_size_mib or 16800.0,
        )
        stage2_pool = [c for (c, _) in top_parents] + local_neighbors
        for c in stage2_pool:
            rec = _run_one(c, "refine", refine_runs)
            if rec is None:
                break
            refine_records.append((c, rec))

    # Stage 3: Held-out verification on top-2 finalists
    heldout_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    stage2_valid = [(c, r) for (c, r) in refine_records if r["score"] is not None]
    stage2_valid.sort(key=lambda pair: float(pair[1]["score"]), reverse=True)
    finalist_pool = [c for (c, _) in (stage2_valid[:2] if stage2_valid else valid_coarse[:2])]
    if finalist_pool and stop_reason == "completed":
        for c in finalist_pool:
            rec = _run_one(c, "heldout", max(1, refine_runs))
            if rec is None:
                break
            heldout_records.append((c, rec))

    # Winner selection: strictly from valid (non-rejected) highest-stage results
    valid_heldout = [r for (_, r) in heldout_records if r["score"] is not None]
    valid_refine = [r for (_, r) in refine_records if r["score"] is not None]
    valid_all = [r for r in state["all_trials"] if r["score"] is not None]

    ranking_pool = valid_heldout or valid_refine or valid_all
    ranking_pool.sort(key=lambda r: float(r["score"]), reverse=True)
    winner = ranking_pool[0] if ranking_pool else None

    db.close()
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model_path,
        "profile": prof_key,
        "mode": mode,
        "stop_reason": stop_reason,
        "schema_version": SCHEMA_VERSION,
        "winner": winner,
        "best": winner,  # backward-compatible key
        "workload_coverage_sufficient": bool(winner["workload_coverage_sufficient"]) if winner else False,
        "claim_optimal": bool(winner and winner["workload_coverage_sufficient"] and stop_reason == "completed" and bool(valid_heldout)),
        "excluded_candidates": excluded,
        "all_trials": state["all_trials"],
        "defaults_modified": False,  # NEVER mutates OPERATING_PROFILES without explicit user approval
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NINE-Core Production-Aligned Auto-Tuner")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--profile", default="FAST_DECODE")
    ap.add_argument("--mode", choices=["full", "legacy-split"], default="full")
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--kv-global", default=None)
    ap.add_argument("--kv-swa", default=None)
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--port", type=int, default=9197)
    ap.add_argument("--runs", type=int, default=2, help="Repetitions for Stage 2/3 refine/heldout")
    ap.add_argument("--coarse-runs", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--max-candidates", type=int, default=30)
    ap.add_argument("--time-budget-s", type=float, default=3600.0)
    ap.add_argument("--resume", default="", help="Checkpoint JSON path to resume/save search state")
    ap.add_argument("--cancel-file", default="", help="If this file exists, stop cleanly after current candidate")
    ap.add_argument("--upstream-only", action="store_true")
    ap.add_argument("--db", default=str(PROFILES_DIR / "autotune_history.db"))
    args = ap.parse_args()

    exe, is_patched = resolve_engine(prefer_patched=not args.upstream_only)
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    cancel_path = Path(args.cancel_file) if args.cancel_file else None
    resume_path = Path(args.resume) if args.resume else None

    summary = run_autotune_pipeline(
        model_path=args.model,
        profile=args.profile,
        mode=args.mode,
        ctx=args.ctx,
        kv_global=args.kv_global,
        kv_swa=args.kv_swa,
        draft_model=args.draft_model,
        engine_exe=exe,
        is_patched=is_patched,
        db_path=Path(args.db),
        port=args.port,
        coarse_runs=args.coarse_runs,
        refine_runs=args.runs,
        top_k=args.top_k,
        max_candidates=args.max_candidates,
        time_budget_s=args.time_budget_s,
        resume_file=resume_path,
        cancel_check=(lambda: cancel_path.exists()) if cancel_path else None,
        validate_paths=True,
    )

    out_file = PROFILES_DIR / f"autotune_{Path(args.model).stem}_{args.profile.upper()}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== AUTOTUNE RESULT ({args.profile.upper()}, mode={args.mode}, stop={summary['stop_reason']}) ===")
    print(json.dumps(summary["winner"], indent=2, ensure_ascii=False))
    print(f"Saved: {out_file}")
    return 0 if summary["winner"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
NINE-Core Shared Engine Configuration Resolver (src/core/engine_config.py)

Single source of truth used by BOTH `src/server/nine_server.py` and
`src/autotune/autotuner.py` so auto-tuning candidates and production serving
resolve identical launch arguments, environment flags, guards, and validation.

Resolution Priority (explicitly documented & enforced):
  1. Explicit request fields (validated strictly; invalid values -> ConfigValidationError / HTTP 4xx)
  2. Active model preservation when `model` is omitted on a profile-only switch while an engine is loaded
  3. Operating profile preset (`OPERATING_PROFILES[profile]`)
  4. Initial cold-start defaults (`DEFAULT_MODEL`, `DEFAULT_DFLASH`, `DEFAULT_MMPROJ`)

Implicit guards (MoE protection, extreme context >=256K, non-Glimmer DFlash, DFlash+G256
conflict, missing optional default draft/mmproj) are NEVER silent: every adjustment is
recorded in `resolved["adjustments"]` with requested value, effective value, and reason.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROFILES_DIR = ROOT_DIR / "profiles"

DEFAULT_MODEL = r"D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DEFAULT_MMPROJ = r"D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
DEFAULT_DFLASH = str(ROOT_DIR / "models" / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

VALID_SPLIT_MODES = {"layer", "tensor", "row", "none"}
VALID_KV_TYPES = {"f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"}
MOE_NAME_TAGS = ("moe", "-a3b", "-a4b", "a3b-", "a4b-", "mixtral", "gpt-oss")

# Muse-Glimmer Jinja template maps reasoning_effort -> prompt-level "Reasoning strength: N."
# (NOT a hard token limit; hard token budget is controlled independently via reasoning_budget / --reasoning-budget).
MUSE_REASONING_STRENGTH_MAP: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}
VALID_REASONING_EFFORTS = {"default", "none", "off", "low", "medium", "high", "xhigh"}

OPERATING_PROFILES: dict[str, dict[str, Any]] = {
    "FAST_DECODE": {
        "description": "最大Decode速度優先（非対称Tensor Split 65:35 + DFlash-2 n=8 + MIRROR_LM_HEAD + Hybrid KV + P-Core固定）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "FAST_PREFILL": {
        "description": "長プロンプトPrefill / TTFT短縮優先（Layer Split 75:25 + 大バッチ + DFlash-2 n=8）",
        "split_mode": "layer",
        "tensor_split": "75,25",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 4096,
        "ubatch": 1024,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "BALANCED": {
        "description": "速度・品質・省電力のバランス構成（Tensor Split 65:35 + DFlash-2 n=8 + Hybrid KV）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "LONG_CONTEXT": {
        "description": "長文コンテキスト優先（Hybrid KV: Global Q4_1 / Local SWA F16, 128K〜1M 設定対応）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 131072,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "LOW_POWER": {
        "description": "GPU消費電力効率優先（Layer 75:25 + DFlash-2 n=15）",
        "split_mode": "layer",
        "tensor_split": "75,25",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 1024,
        "ubatch": 256,
        "use_dflash": True,
        "draft_n_max": 15,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "LOW_VRAM": {
        "description": "VRAM消費最小化・Draft OFF特化（Tensor 65:35 + 独自Q4_G256カーネル + Hybrid KV: Global Q4_1 / Local SWA F16）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 8192,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 1024,
        "ubatch": 256,
        "use_dflash": False,
        "draft_n_max": 0,
        "draft_dev": "",
        "use_vision": False,
        "use_g256": True,
    },
    "AGENTIC": {
        "description": "ツール呼び出し・マルチステップAgent向け（Tensor 65:35 + 32K Hybrid KV + DFlash-2 n=8）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "CODING": {
        "description": "コード生成特化（Tensor 65:35 + DFlash-2 n=8 + 32K Hybrid KV ※実測でn=8がPython生成でn=15比+12.4%高速）",
        "split_mode": "tensor",
        "tensor_split": "65,35",
        "ctx": 32768,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": True,
        "draft_n_max": 8,
        "draft_dev": "CUDA1",
        "use_vision": False,
        "use_g256": False,
    },
    "VISION": {
        "description": "マルチモーダル（画像解析 mmproj + Layer 65:35 + Hybrid KV ※16K時のGPU0 VRAM余裕1.7GiB超確保）",
        "split_mode": "layer",
        "tensor_split": "65,35",
        "ctx": 16384,
        "kv_global": "q4_1",
        "kv_swa": "f16",
        "batch": 2048,
        "ubatch": 512,
        "use_dflash": False,
        "draft_n_max": 0,
        "draft_dev": "",
        "use_vision": True,
        "use_g256": False,
    },
}


class ConfigValidationError(ValueError):
    """Raised on invalid load/autotune request parameters (mapped to HTTP 400/422)."""

    def __init__(self, message: str, *, field: str | None = None, status_code: int = 400) -> None:
        super().__init__(message)
        self.field = field
        self.status_code = status_code


def _require_bool(val: Any, field: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ConfigValidationError(f"Field '{field}' must be a boolean, got {type(val).__name__}", field=field)


def _require_int(val: Any, field: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigValidationError(f"Field '{field}' must be an integer, got {type(val).__name__}", field=field)
    if min_val is not None and val < min_val:
        raise ConfigValidationError(f"Field '{field}' must be >= {min_val}, got {val}", field=field)
    if max_val is not None and val > max_val:
        raise ConfigValidationError(f"Field '{field}' must be <= {max_val}, got {val}", field=field)
    return val


def _require_str(val: Any, field: str) -> str:
    if not isinstance(val, str):
        raise ConfigValidationError(f"Field '{field}' must be a string, got {type(val).__name__}", field=field)
    return val


def _validate_tensor_split(val: str) -> str:
    s = val.strip()
    if s == "auto" or s == "":
        return s
    parts = [p.strip() for p in s.split(",")]
    if len(parts) < 1 or any(not p for p in parts):
        raise ConfigValidationError(f"Invalid tensor_split '{val}'; expected comma-separated positive numbers or 'auto'", field="tensor_split")
    nums: list[float] = []
    for p in parts:
        try:
            v = float(p)
        except ValueError as exc:
            raise ConfigValidationError(f"Invalid tensor_split element '{p}' in '{val}'", field="tensor_split") from exc
        if v < 0.0:
            raise ConfigValidationError(f"Negative tensor_split value {v} in '{val}'", field="tensor_split")
        nums.append(v)
    if sum(nums) <= 0.0:
        raise ConfigValidationError(f"Sum of tensor_split '{val}' must be > 0", field="tensor_split")
    return ",".join(parts)


def is_moe_model_name(model_path: str) -> bool:
    mlow = Path(model_path).name.lower()
    return any(tag in mlow for tag in MOE_NAME_TAGS)


def is_glimmer_model_name(model_path: str) -> bool:
    return "muse-glimmer" in Path(model_path).name.lower()


def _extract_reasoning_budget_field(req: dict[str, Any]) -> tuple[bool, int]:
    """Extracts optional integer reasoning token budget (-1 unrestricted, 0 immediate end, >0 cap)."""
    budget_keys = [k for k in ("reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens") if k in req and req[k] is not None]
    if not budget_keys:
        return False, -1
    vals: list[int] = []
    for k in budget_keys:
        vals.append(_require_int(req[k], k, min_val=-1, max_val=2_097_152))
    if len(set(vals)) > 1:
        raise ConfigValidationError(
            f"Conflicting reasoning budget values across {budget_keys}: {vals}",
            field="reasoning_budget",
        )
    return True, vals[0]


def normalize_reasoning_controls(
    *,
    raw_effort: Any,
    budget_explicit: bool,
    raw_budget: int,
    is_glimmer: bool,
) -> dict[str, Any]:
    """Separates prompt-level Reasoning strength (`reasoning_effort`) from sampler token budget (`reasoning_budget`).

    For Muse-Glimmer:
      - `low`/`medium`/`high`/`xhigh` set prompt `Reasoning strength: 8/32/256/512.` without forcing a token cap.
      - `none`/`off` cannot be passed verbatim into Muse's Jinja template (which only accepts low..xhigh and
        otherwise raises an exception, while upstream server-common.cpp erases `none`/`off` causing Jinja's
        `default('xhigh', true)` to invert `none` into strength 512!). We therefore map template kwarg
        `reasoning_effort` to `'low'` (minimum strength 8) paired with hard sampler `effective_reasoning_budget=0`.
    """
    if raw_effort is None:
        effort = "default"
    else:
        effort = _require_str(raw_effort, "reasoning_effort").strip().lower()
        if not effort:
            raise ConfigValidationError("Field 'reasoning_effort' must not be empty", field="reasoning_effort")
        if effort not in VALID_REASONING_EFFORTS:
            raise ConfigValidationError(
                f"Invalid reasoning_effort '{raw_effort}'. Valid: {sorted(VALID_REASONING_EFFORTS)}",
                field="reasoning_effort",
            )

    if effort in ("none", "off"):
        if budget_explicit and raw_budget > 0:
            raise ConfigValidationError(
                f"reasoning_effort='{effort}' disables reasoning and conflicts with reasoning_budget={raw_budget} (> 0)",
                field="reasoning_budget",
            )
        template_effort = "low" if is_glimmer else effort
        effective_budget = 0
        strength = 0
        template_strength = MUSE_REASONING_STRENGTH_MAP["low"] if is_glimmer else None
    elif effort == "default":
        template_effort = ""
        effective_budget = raw_budget if budget_explicit else -1
        strength = (
            0
            if (budget_explicit and raw_budget == 0)
            else (MUSE_REASONING_STRENGTH_MAP["xhigh"] if is_glimmer else None)
        )
        template_strength = MUSE_REASONING_STRENGTH_MAP["xhigh"] if is_glimmer else None
    else:
        template_effort = effort
        effective_budget = raw_budget if budget_explicit else -1
        strength = MUSE_REASONING_STRENGTH_MAP[effort] if is_glimmer else None
        template_strength = strength

    return {
        "reasoning_effort": effort,
        "template_reasoning_effort": template_effort,
        "reasoning_strength": strength,
        "template_reasoning_strength": template_strength,
        "reasoning_budget": raw_budget if budget_explicit else -1,
        "effective_reasoning_budget": effective_budget,
        "reasoning_disabled": effort in ("none", "off") or (budget_explicit and raw_budget == 0),
    }


def _extract_enable_thinking_field(
    payload: dict[str, Any],
    ctk_raw: dict[str, Any] | None,
) -> tuple[bool, bool]:
    """Extracts optional `enable_thinking` boolean from top-level or `chat_template_kwargs`."""
    has_top = "enable_thinking" in payload and payload["enable_thinking"] is not None
    has_kw = isinstance(ctk_raw, dict) and ("enable_thinking" in ctk_raw and ctk_raw["enable_thinking"] is not None)
    if not has_top and not has_kw:
        return False, True
    top_v = _require_bool(payload["enable_thinking"], "enable_thinking") if has_top else None
    kw_v = _require_bool(ctk_raw["enable_thinking"], "chat_template_kwargs.enable_thinking") if has_kw and ctk_raw else None
    if has_top and has_kw and top_v != kw_v:
        raise ConfigValidationError(
            f"Conflicting enable_thinking ({top_v}) vs chat_template_kwargs.enable_thinking ({kw_v})",
            field="enable_thinking",
        )
    return True, bool(top_v if has_top else kw_v)


def normalize_chat_completion_payload(
    payload: dict[str, Any],
    *,
    is_glimmer: bool,
) -> dict[str, Any]:
    """Normalizes OpenAI `/v1/chat/completions` reasoning strength, budget, and alias fields before proxying."""
    if not isinstance(payload, dict):
        raise ConfigValidationError("Chat completion payload must be a JSON object")

    ctk_raw = payload.get("chat_template_kwargs")
    if ctk_raw is not None and not isinstance(ctk_raw, dict):
        raise ConfigValidationError("Field 'chat_template_kwargs' must be a JSON object", field="chat_template_kwargs")

    top_effort = payload.get("reasoning_effort")
    kw_effort = ctk_raw.get("reasoning_effort") if isinstance(ctk_raw, dict) else None
    et_explicit, et_val = _extract_enable_thinking_field(payload, ctk_raw)
    budget_explicit, raw_budget = _extract_reasoning_budget_field(payload)

    if top_effort is None and kw_effort is None and (not et_explicit) and (not budget_explicit):
        return payload

    if top_effort is not None and kw_effort is not None:
        s_top = _require_str(top_effort, "reasoning_effort").strip().lower()
        s_kw = _require_str(kw_effort, "chat_template_kwargs.reasoning_effort").strip().lower()
        if s_top != s_kw:
            raise ConfigValidationError(
                f"Conflicting reasoning_effort ('{top_effort}') vs chat_template_kwargs.reasoning_effort ('{kw_effort}')",
                field="reasoning_effort",
            )
    chosen_effort = top_effort if top_effort is not None else kw_effort

    if et_explicit:
        if not et_val:
            if chosen_effort is not None:
                s_eff = _require_str(chosen_effort, "reasoning_effort").strip().lower()
                if s_eff not in ("none", "off", "default"):
                    raise ConfigValidationError(
                        f"enable_thinking=false conflicts with reasoning_effort='{chosen_effort}'",
                        field="enable_thinking",
                    )
                chosen_effort = s_eff if s_eff in ("none", "off") else "off"
            else:
                chosen_effort = "off"
            if budget_explicit and raw_budget > 0:
                raise ConfigValidationError(
                    f"enable_thinking=false conflicts with positive reasoning_budget={raw_budget}",
                    field="reasoning_budget",
                )
        else:
            if chosen_effort is not None:
                s_eff = _require_str(chosen_effort, "reasoning_effort").strip().lower()
                if s_eff in ("none", "off"):
                    raise ConfigValidationError(
                        f"enable_thinking=true conflicts with reasoning_effort='{chosen_effort}'",
                        field="enable_thinking",
                    )

    norm = normalize_reasoning_controls(
        raw_effort=chosen_effort,
        budget_explicit=budget_explicit,
        raw_budget=raw_budget,
        is_glimmer=is_glimmer,
    )

    out = dict(payload)
    # Strip non-canonical alias fields so upstream receives one unambiguous contract
    out.pop("reasoning_budget", None)
    out.pop("thinking_budget_tokens", None)
    out.pop("enable_thinking", None)
    ctk = dict(ctk_raw) if isinstance(ctk_raw, dict) else {}

    eff = norm["reasoning_effort"]
    if eff in ("none", "off"):
        if is_glimmer:
            out["reasoning_effort"] = "low"
            ctk["reasoning_effort"] = "low"
            ctk.pop("enable_thinking", None)
        else:
            out["reasoning_effort"] = eff
            ctk.pop("reasoning_effort", None)
            ctk["enable_thinking"] = False
        out["reasoning_budget_tokens"] = 0
    elif eff in ("low", "medium", "high", "xhigh"):
        out["reasoning_effort"] = eff
        ctk["reasoning_effort"] = eff
        if is_glimmer:
            ctk.pop("enable_thinking", None)
        elif et_explicit:
            ctk["enable_thinking"] = bool(et_val)
        if budget_explicit:
            out["reasoning_budget_tokens"] = norm["effective_reasoning_budget"]
    else:
        # effort == "default" (caller supplied budget only, enable_thinking=True only, or "default")
        out.pop("reasoning_effort", None)
        ctk.pop("reasoning_effort", None)
        if is_glimmer:
            ctk.pop("enable_thinking", None)
        elif et_explicit:
            ctk["enable_thinking"] = bool(et_val)
        if budget_explicit:
            out["reasoning_budget_tokens"] = norm["effective_reasoning_budget"]

    if ctk:
        out["chat_template_kwargs"] = ctk
    else:
        out.pop("chat_template_kwargs", None)
    return out


def resolve_engine_config(
    req: dict[str, Any],
    *,
    current_active_config: dict[str, Any] | None = None,
    is_patched: bool = True,
    default_threads: int = 8,
    p_core_mask_hex: str = "0xc03c03",
    validate_paths: bool = True,
    default_model: str = DEFAULT_MODEL,
    default_dflash: str = DEFAULT_DFLASH,
    default_mmproj: str = DEFAULT_MMPROJ,
) -> dict[str, Any]:
    """Pure, side-effect-free config resolution and pre-validation.

    Raises `ConfigValidationError` on unknown profile, invalid types/ranges, or
    missing explicitly requested model/draft/mmproj paths BEFORE any running engine
    is stopped.
    """
    if not isinstance(req, dict):
        raise ConfigValidationError("Request payload must be a JSON object")

    adjustments: list[dict[str, Any]] = []
    active = current_active_config or {}

    # 1. Profile resolution (STRICT: unknown profile -> 400!)
    if "profile" in req and req["profile"] is not None:
        raw_profile = _require_str(req["profile"], "profile").strip()
        if not raw_profile:
            raise ConfigValidationError("Field 'profile' must not be empty", field="profile")
        profile_name = raw_profile.upper()
        if profile_name not in OPERATING_PROFILES:
            raise ConfigValidationError(
                f"Unknown profile '{raw_profile}'. Valid profiles: {sorted(OPERATING_PROFILES.keys())}",
                field="profile",
            )
    elif active.get("profile") in OPERATING_PROFILES:
        profile_name = str(active["profile"]).upper()
    else:
        profile_name = "BALANCED"

    preset = OPERATING_PROFILES[profile_name]

    # 2. Model resolution: explicit > currently loaded active model > cold-start DEFAULT_MODEL
    model_explicit = "model" in req and req["model"] is not None and str(req["model"]).strip() != ""
    if "model" in req and req["model"] is not None:
        raw_model = _require_str(req["model"], "model").strip()
        if not raw_model:
            raise ConfigValidationError("Field 'model' must not be empty string", field="model")
        model_path = raw_model
        model_source = "explicit"
    elif active.get("model"):
        model_path = str(active["model"])
        model_source = "preserved_active"
    else:
        model_path = default_model
        model_source = "default_initial"

    if validate_paths and not Path(model_path).exists():
        raise ConfigValidationError(
            f"Model file not found ({model_source}): {model_path}",
            field="model",
            status_code=400 if model_explicit else 404,
        )

    # 3. Numeric / string / bool fields (explicit request overrides profile preset)
    ctx = _require_int(req["ctx"], "ctx", min_val=512, max_val=2_097_152) if "ctx" in req and req["ctx"] is not None else int(preset["ctx"])
    batch = _require_int(req["batch"], "batch", min_val=1, max_val=65536) if "batch" in req and req["batch"] is not None else int(preset["batch"])
    ubatch = _require_int(req["ubatch"], "ubatch", min_val=1, max_val=65536) if "ubatch" in req and req["ubatch"] is not None else int(preset["ubatch"])
    if ubatch > batch:
        raise ConfigValidationError(f"ubatch ({ubatch}) must be <= batch ({batch})", field="ubatch")

    threads = _require_int(req["threads"], "threads", min_val=1, max_val=256) if "threads" in req and req["threads"] is not None else int(default_threads)
    parallel = _require_int(req["parallel"], "parallel", min_val=1, max_val=16) if "parallel" in req and req["parallel"] is not None else 1

    kv_global_raw = _require_str(req["kv_global"], "kv_global") if "kv_global" in req and req["kv_global"] is not None else str(preset["kv_global"])
    kv_global = kv_global_raw.strip().lower()
    if kv_global not in VALID_KV_TYPES:
        raise ConfigValidationError(f"Invalid kv_global '{kv_global_raw}'. Valid: {sorted(VALID_KV_TYPES)}", field="kv_global")

    kv_swa_raw = _require_str(req["kv_swa"], "kv_swa") if "kv_swa" in req and req["kv_swa"] is not None else str(preset["kv_swa"])
    kv_swa = kv_swa_raw.strip().lower()
    if kv_swa not in VALID_KV_TYPES:
        raise ConfigValidationError(f"Invalid kv_swa '{kv_swa_raw}'. Valid: {sorted(VALID_KV_TYPES)}", field="kv_swa")

    split_mode_explicit = "split_mode" in req and req["split_mode"] is not None
    split_mode_raw = _require_str(req["split_mode"], "split_mode") if split_mode_explicit else str(preset.get("split_mode", "tensor"))
    split_mode = split_mode_raw.strip().lower()
    if split_mode not in VALID_SPLIT_MODES:
        raise ConfigValidationError(f"Invalid split_mode '{split_mode_raw}'. Valid: {sorted(VALID_SPLIT_MODES)}", field="split_mode")

    tensor_split_explicit = "tensor_split" in req and req["tensor_split"] is not None
    tensor_split_raw = _require_str(req["tensor_split"], "tensor_split") if tensor_split_explicit else str(preset.get("tensor_split", "auto"))
    tensor_split = _validate_tensor_split(tensor_split_raw)

    tensor_overrides: list[str] = []
    if "tensor_overrides" in req and req["tensor_overrides"] is not None:
        raw_ot = req["tensor_overrides"]
        if not isinstance(raw_ot, list) or not all(isinstance(x, str) for x in raw_ot):
            raise ConfigValidationError("Field 'tensor_overrides' must be a list of strings", field="tensor_overrides")
        tensor_overrides = [x.strip() for x in raw_ot if x.strip()]

    use_dflash_explicit = "use_dflash" in req and req["use_dflash"] is not None
    use_dflash = _require_bool(req["use_dflash"], "use_dflash") if use_dflash_explicit else bool(preset["use_dflash"])

    draft_n_explicit = "draft_n_max" in req and req["draft_n_max"] is not None
    draft_n_max = _require_int(req["draft_n_max"], "draft_n_max", min_val=0, max_val=64) if draft_n_explicit else int(preset["draft_n_max"])
    if draft_n_explicit and draft_n_max == 0 and not use_dflash_explicit:
        use_dflash = False
    elif use_dflash and draft_n_max == 0:
        if draft_n_explicit:
            adjustments.append({
                "field": "use_dflash",
                "requested": True,
                "effective": False,
                "reason": "draft_n_max explicitly set to 0",
            })
            use_dflash = False
        else:
            draft_n_max = 8

    draft_model_explicit = "draft_model" in req and req["draft_model"] is not None and str(req["draft_model"]).strip() != ""
    draft_model = _require_str(req["draft_model"], "draft_model").strip() if "draft_model" in req and req["draft_model"] is not None else default_dflash
    draft_dev = _require_str(req["draft_dev"], "draft_dev").strip() if "draft_dev" in req and req["draft_dev"] is not None else str(preset.get("draft_dev", "CUDA1"))
    if use_dflash and not draft_dev:
        draft_dev = "CUDA1"

    use_vision_explicit = "use_vision" in req and req["use_vision"] is not None
    use_vision = _require_bool(req["use_vision"], "use_vision") if use_vision_explicit else bool(preset["use_vision"])

    mmproj_explicit = "mmproj" in req and req["mmproj"] is not None and str(req["mmproj"]).strip() != ""
    mmproj = _require_str(req["mmproj"], "mmproj").strip() if "mmproj" in req and req["mmproj"] is not None else default_mmproj

    use_g256_explicit = "use_g256" in req and req["use_g256"] is not None
    use_g256 = _require_bool(req["use_g256"], "use_g256") if use_g256_explicit else bool(preset.get("use_g256", False))

    mirror_explicit = "mirror_lm_head" in req and req["mirror_lm_head"] is not None
    mirror_lm_head = _require_bool(req["mirror_lm_head"], "mirror_lm_head") if mirror_explicit else None

    main_gpu = _require_int(req["main_gpu"], "main_gpu", min_val=0, max_val=8) if "main_gpu" in req and req["main_gpu"] is not None else 0
    cache_prompt = _require_bool(req["cache_prompt"], "cache_prompt") if "cache_prompt" in req and req["cache_prompt"] is not None else True

    # Separated Reasoning Strength (`reasoning_effort`) vs Reasoning Token Budget (`reasoning_budget`)
    is_glimmer = is_glimmer_model_name(model_path)
    budget_explicit, raw_reasoning_budget = _extract_reasoning_budget_field(req)
    reasoning_norm = normalize_reasoning_controls(
        raw_effort=req.get("reasoning_effort"),
        budget_explicit=budget_explicit,
        raw_budget=raw_reasoning_budget,
        is_glimmer=is_glimmer,
    )
    if is_glimmer and reasoning_norm["reasoning_effort"] in ("none", "off"):
        adjustments.append({
            "field": "reasoning_effort/reasoning_budget",
            "requested": reasoning_norm["reasoning_effort"],
            "effective": "template_reasoning_effort=low + reasoning_budget=0",
            "reason": (
                "muse_jinja_none_off_compat (Muse Jinja rejects 'none'/'off' and defaults erased kwarg to "
                "'xhigh'=512; mapped to minimum template strength 'low'=8 with hard sampler budget=0)"
            ),
        })

    # Validate EXPLICIT draft_model / mmproj files strictly (never silently fall back!)
    if validate_paths and draft_model_explicit and not Path(draft_model).exists():
        raise ConfigValidationError(f"Explicit draft_model not found: {draft_model}", field="draft_model")
    if validate_paths and mmproj_explicit and not Path(mmproj).exists():
        raise ConfigValidationError(f"Explicit mmproj not found: {mmproj}", field="mmproj")

    # 4. Transparent Empirical Guards (NEVER silent — always recorded in adjustments!)
    if ctx >= 524288 and not split_mode_explicit:
        new_ts = "55,45" if ctx >= 1048576 else "60,40"
        if split_mode != "layer" or (not tensor_split_explicit and tensor_split != new_ts):
            adjustments.append({
                "field": "split_mode/tensor_split",
                "requested": f"{split_mode} {tensor_split}",
                "effective": f"layer {new_ts}",
                "reason": f"extreme_ctx_guard (ctx={ctx} >= 524288 requires layer split for WDDM VRAM safety)",
            })
            split_mode = "layer"
            if not tensor_split_explicit:
                tensor_split = new_ts
        if use_dflash and not use_dflash_explicit:
            adjustments.append({
                "field": "use_dflash",
                "requested": True,
                "effective": False,
                "reason": f"extreme_ctx_guard (ctx={ctx} >= 524288 reserves VRAM for KV cache)",
            })
            use_dflash = False
    elif ctx >= 262144 and not split_mode_explicit:
        if split_mode != "layer" or (not tensor_split_explicit and tensor_split != "70,30"):
            adjustments.append({
                "field": "split_mode/tensor_split",
                "requested": f"{split_mode} {tensor_split}",
                "effective": "layer 70,30",
                "reason": f"extreme_ctx_guard (ctx={ctx} >= 262144 switches to layer 70,30)",
            })
            split_mode = "layer"
            if not tensor_split_explicit:
                tensor_split = "70,30"
        if use_dflash and not use_dflash_explicit:
            adjustments.append({
                "field": "use_dflash",
                "requested": True,
                "effective": False,
                "reason": f"extreme_ctx_guard (ctx={ctx} >= 262144 reserves VRAM for KV cache)",
            })
            use_dflash = False

    # MoE guard: MoE stalls under -sm tensor on WDDM
    if is_moe_model_name(model_path) and split_mode == "tensor" and not split_mode_explicit:
        adjustments.append({
            "field": "split_mode/tensor_split",
            "requested": f"{split_mode} {tensor_split}",
            "effective": "layer 60,40",
            "reason": "moe_wddm_guard (MoE models stall under tensor split on WDDM)",
        })
        split_mode = "layer"
        if not tensor_split_explicit:
            tensor_split = "60,40"

    # Non-Glimmer model guard for default Glimmer DFlash-2 drafter
    if use_dflash and not is_glimmer_model_name(model_path) and not draft_model_explicit:
        adjustments.append({
            "field": "use_dflash",
            "requested": True,
            "effective": False,
            "reason": "dflash_model_mismatch (default DFlash-2 drafter is Muse-Glimmer-1.5 only)",
        })
        use_dflash = False

    # Default optional draft/mmproj existence check (only when not explicitly requested)
    if use_dflash and validate_paths and not draft_model_explicit and not Path(draft_model).exists():
        adjustments.append({
            "field": "use_dflash",
            "requested": True,
            "effective": False,
            "reason": f"default_dflash_missing ({draft_model})",
        })
        use_dflash = False

    if use_vision and validate_paths and not mmproj_explicit and not Path(mmproj).exists():
        adjustments.append({
            "field": "use_vision",
            "requested": True,
            "effective": False,
            "reason": f"default_mmproj_missing ({mmproj})",
        })
        use_vision = False

    # Unpatched engine guard for Hybrid SWA KV & G256 & MIRROR_LM_HEAD
    if not is_patched:
        if kv_swa != kv_global:
            adjustments.append({
                "field": "kv_swa",
                "requested": kv_swa,
                "effective": kv_global,
                "reason": "unpatched_engine (Hybrid SWA KV requires pr35154 patch)",
            })
            kv_swa = kv_global
        if use_g256:
            adjustments.append({
                "field": "use_g256",
                "requested": True,
                "effective": False,
                "reason": "unpatched_engine (Q4_G256 requires patch 0003)",
            })
            use_g256 = False

    # Empirical guard: Q4_G256 scalar dp4a regresses ~3x with DFlash-2 (M=9..16)
    if use_dflash and use_g256 and not use_g256_explicit:
        adjustments.append({
            "field": "use_g256",
            "requested": True,
            "effective": False,
            "reason": "dflash_g256_conflict_guard (Q4_G256 scalar kernel is ~3x slower than Tensor Core mmq-few at M>=4)",
        })
        use_g256 = False

    eff_draft_n = draft_n_max if use_dflash else 0
    eff_draft_dev = draft_dev if use_dflash else ""
    eff_mirror = mirror_lm_head if mirror_lm_head is not None else (is_patched and split_mode == "tensor" and use_dflash)
    if not is_patched and eff_mirror:
        adjustments.append({
            "field": "mirror_lm_head",
            "requested": True,
            "effective": False,
            "reason": "unpatched_engine (NINE_CORE_MIRROR_LM_HEAD requires patch 0002)",
        })
        eff_mirror = False

    env_flags: dict[str, str] = {}
    if is_patched:
        env_flags["NINE_CORE_MIRROR_LM_HEAD"] = "1" if eff_mirror else "0"
        env_flags["NINE_CORE_G256"] = "1" if use_g256 else "0"

    return {
        "profile": profile_name,
        "model": model_path,
        "model_name": Path(model_path).stem,
        "model_source": model_source,
        "ctx": ctx,
        "kv_global": kv_global,
        "kv_swa": kv_swa,
        "batch": batch,
        "ubatch": ubatch,
        "threads": threads,
        "parallel": parallel,
        "main_gpu": main_gpu,
        "p_core_mask_hex": p_core_mask_hex,
        "split_mode": split_mode,
        "tensor_split": tensor_split,
        "tensor_overrides": tensor_overrides,
        "use_dflash": use_dflash,
        "draft_model": draft_model if use_dflash else "",
        "draft_n_max": eff_draft_n,
        "draft_dev": eff_draft_dev,
        "use_vision": use_vision,
        "mmproj": mmproj if use_vision else "",
        "use_g256": use_g256,
        "mirror_lm_head": eff_mirror,
        "cache_prompt": cache_prompt,
        "reasoning_effort": reasoning_norm["reasoning_effort"],
        "template_reasoning_effort": reasoning_norm["template_reasoning_effort"],
        "reasoning_strength": reasoning_norm["reasoning_strength"],
        "reasoning_budget": reasoning_norm["reasoning_budget"],
        "effective_reasoning_budget": reasoning_norm["effective_reasoning_budget"],
        "reasoning_disabled": reasoning_norm["reasoning_disabled"],
        "is_patched": is_patched,
        "env_flags": env_flags,
        "adjustments": adjustments,
    }


def build_engine_launch_spec(
    resolved: dict[str, Any],
    *,
    engine_exe: Path,
    backend_port: int,
    place_args: list[str] | None = None,
    no_warmup: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Builds exact native llama-server CLI args + deterministic env overrides from a resolved config.

    Shared identically between `nine_server.py` and `autotuner.py`.
    """
    if place_args is None:
        place_args = ["-sm", resolved["split_mode"], "-mg", str(resolved.get("main_gpu", 0)), "--fit", "off"]
        ts = resolved.get("tensor_split", "")
        if resolved["split_mode"] != "none" and ts and ts != "auto":
            place_args += ["-ts", ts]
        ots = resolved.get("tensor_overrides") or []
        if ots:
            place_args += ["-ot", ",".join(ots)]

    cmd: list[str] = [
        str(engine_exe),
        "--host", "127.0.0.1",
        "--port", str(backend_port),
        "-m", resolved["model"],
        "-ngl", "999",
        "-c", str(resolved["ctx"]),
        "-fa", "on",
        "-ctk", resolved["kv_global"],
        "-ctv", resolved["kv_global"],
        "-b", str(resolved["batch"]),
        "-ub", str(resolved["ubatch"]),
        "-t", str(resolved["threads"]),
        "--parallel", str(resolved.get("parallel", 1)),
        "--jinja",
    ] + list(place_args)

    if no_warmup:
        cmd.append("--no-warmup")

    if resolved.get("is_patched") and resolved["kv_swa"] and resolved["kv_swa"] != resolved["kv_global"]:
        cmd += ["--cache-type-k-swa", resolved["kv_swa"], "--cache-type-v-swa", resolved["kv_swa"]]

    if resolved.get("use_dflash") and int(resolved.get("draft_n_max", 0)) > 0:
        cmd += [
            "--model-draft", resolved["draft_model"],
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(resolved["draft_n_max"]),
            "-ngld", "999",
        ]
        if resolved.get("draft_dev"):
            cmd += ["-devd", resolved["draft_dev"]]

    if resolved.get("use_vision") and resolved.get("mmproj"):
        cmd += ["--mmproj", resolved["mmproj"], "--image-max-tokens", "4096"]

    tmpl_effort = str(resolved.get("template_reasoning_effort") or "").strip()
    if tmpl_effort:
        cmd += ["--reasoning-effort", tmpl_effort]

    eff_rbudget = int(resolved.get("effective_reasoning_budget", -1))
    if eff_rbudget >= 0:
        cmd += ["--reasoning-budget", str(eff_rbudget)]

    # Explicit env flags (always set explicitly so inherited parent env vars NEVER leak!)
    env_flags: dict[str, str] = {
        "NINE_CORE_G256": "1" if resolved.get("use_g256") else "0",
        "NINE_CORE_MIRROR_LM_HEAD": "1" if resolved.get("mirror_lm_head") else "0",
    }
    return cmd, env_flags


def effective_config_fingerprint(
    resolved: dict[str, Any],
    *,
    engine_exe: Path,
    place_args: list[str],
    env_flags: dict[str, str],
) -> str:
    """Stable SHA-256 fingerprint of effective engine parameters (excluding ephemeral port/profile label)."""
    canonical = {
        "engine_exe": str(engine_exe).lower(),
        "model": str(Path(resolved["model"])).lower(),
        "ctx": resolved["ctx"],
        "kv_global": resolved["kv_global"],
        "kv_swa": resolved["kv_swa"],
        "batch": resolved["batch"],
        "ubatch": resolved["ubatch"],
        "threads": resolved["threads"],
        "parallel": resolved.get("parallel", 1),
        "place_args": list(place_args),
        "use_dflash": bool(resolved["use_dflash"]),
        "draft_model": str(Path(resolved["draft_model"])).lower() if resolved.get("draft_model") else "",
        "draft_n_max": int(resolved.get("draft_n_max", 0)),
        "draft_dev": resolved.get("draft_dev", ""),
        "use_vision": bool(resolved["use_vision"]),
        "mmproj": str(Path(resolved["mmproj"])).lower() if resolved.get("mmproj") else "",
        "template_reasoning_effort": str(resolved.get("template_reasoning_effort") or ""),
        "effective_reasoning_budget": int(resolved.get("effective_reasoning_budget", -1)),
        "env_flags": dict(sorted(env_flags.items())),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]

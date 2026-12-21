#!/usr/bin/env python3
"""
Isolated Live Hardware Evaluation:
- K22 (§8): Main LLM interference (LLM only vs LLM+OpenVINO CPU vs LLM+OpenVINO NPU)
- Vision (§9): Randomized colored-shapes probe scored strictly against ground truth.

Runs an ephemeral NINE-Core server on 127.0.0.1:9193 (backend 9194) so any existing
user server on :9191 is untouched. Always unloads & terminates children on exit.
"""

from __future__ import annotations

import base64
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

CORE_ROOT = Path(__file__).resolve().parent.parent
AGENT_ROOT = CORE_ROOT.parent / "NINE-Agent"
SERVER_PY = CORE_ROOT / "src" / "server" / "nine_server.py"
EMBED_PY = CORE_ROOT / "src" / "backends" / "openvino" / "embed_service.py"
OUT_DIR = AGENT_ROOT / "artifacts" / "hard_roast"
OUT_JSON = AGENT_ROOT / "docs" / "benchmarks" / "k22_and_vision_results.json"

PORT = 9193
BACKEND_PORT = 9194
BASE = f"http://127.0.0.1:{PORT}"

SAMPLE_TEXTS = [
    "RTX 4070 Ti SUPER has 16GB GDDR6X VRAM on PCIe Gen4 x16 for asymmetric multi-GPU LLM inference.",
    "RTX 3060 has 12GB VRAM on PCIe Gen4 x4 and executes tail layers in NINE-Core layer split mode.",
    "狐の尻尾は8ボーンの曲線チェーンと滑らかな断面ロフトで自然な毛並みを表現する。",
    "Intel AI Boost NPU runs OpenVINO INT8/FP16 sentence embeddings with zero CUDA VRAM overhead.",
    "Flash Attention and KV cache quantization reduce VRAM pressure for long context prompts.",
    "Zstandard compressed Blender 5.3 files begin with magic bytes 28 b5 2f fd.",
    "Reciprocal Rank Fusion combines SQLite FTS5 BM25 rankings with neural dense cosine similarity.",
    "Dynamic skill loading keeps SKILL.md out of the base prompt until a matching task arrives.",
]

PROMPT_LONG = (
    "You are evaluating a local heterogeneous LLM engine. Explain step by step, in clear technical English, "
    "how asymmetric layer splitting balances memory bandwidth, PCIe transfer latency, KV cache placement, "
    "and batch prefill across two GPUs with different SM architectures and VRAM sizes. "
    "Include concrete equations, trade-offs between tensor split and layer split, and guidelines for profiling "
    "TTFT versus steady-state decode throughput. Background notes: "
    + " ".join(SAMPLE_TEXTS * 3)
)


def http_json(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_nvidia_smi() -> list[dict[str, float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        rows = []
        for ln in out.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 5:
                rows.append({
                    "index": int(p[0]),
                    "vram_used_mib": float(p[1]),
                    "vram_free_mib": float(p[2]),
                    "util_pct": float(p[3]),
                    "power_w": float(p[4]),
                })
        return rows
    except Exception:
        return []


def wait_server_ready(timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            st = http_json("GET", "/health", timeout=2.0)
            if st.get("status") == "ok" or "engine" in st:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("Ephemeral NINE-Core server did not come up on port 9193")


def wait_model_loaded(timeout_s: float = 180.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = http_json("GET", "/nine/status", timeout=5.0)
        if st.get("state") == "ready":
            return st
        if st.get("state") == "error":
            raise RuntimeError(f"Model load error: {st.get('last_error')}")
        time.sleep(1.0)
    raise RuntimeError("Timed out waiting for model load")


def run_llm_stream_once(prompt: str, max_tokens: int = 128, cache_prompt: bool = False) -> dict[str, Any]:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_any_t: float | None = None
    first_vis_t: float | None = None
    chunks_text = 0
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="ignore").strip()
            if not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                if (content or reasoning) and first_any_t is None:
                    first_any_t = time.perf_counter()
                if content:
                    if first_vis_t is None:
                        first_vis_t = time.perf_counter()
                    chunks_text += 1
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft_ms = (first_any_t - t0) * 1000.0 if first_any_t is not None else None
    vis_ttft_ms = (first_vis_t - t0) * 1000.0 if first_vis_t is not None else None
    gen_s = (t1 - first_any_t) if first_any_t is not None else total_s
    comp_tok = int(timings.get("predicted_n") or usage.get("completion_tokens") or chunks_text)
    prompt_tok = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    decode_tps = float(timings["predicted_per_second"]) if "predicted_per_second" in timings else (comp_tok / max(1e-6, gen_s))
    prefill_tps = float(timings["prompt_per_second"]) if "prompt_per_second" in timings else (
        (prompt_tok / max(1e-6, (ttft_ms / 1000.0))) if (prompt_tok and ttft_ms) else None
    )
    return {
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "visible_ttft_ms": round(vis_ttft_ms, 2) if vis_ttft_ms is not None else None,
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2),
        "has_backend_timings": bool(timings),
    }


class EmbedBurstWorker:
    """Runs py -3.11 embed_service.py --backend openvino-{cpu|npu} --worker continuously during LLM test."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.proc = subprocess.Popen(
            ["py", "-3.11", str(EMBED_PY), "--backend", backend, "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.req_id = 0
        self.device_reported = "unknown"
        self.stop_evt = threading.Event()
        self.batches = 0
        self.texts = 0
        self.errors = 0
        self.thread: threading.Thread | None = None
        # Read worker startup banner explicitly
        assert self.proc.stdout
        banner = json.loads(self.proc.stdout.readline())
        if not banner.get("ok"):
            raise RuntimeError(f"Worker {backend} failed startup: {banner}")
        binfo = banner.get("info") or {}
        self.device_reported = str(binfo.get("device", "unknown"))
        self.backend_reported = str(binfo.get("backend", "unknown"))
        self.fallback_reason = binfo.get("fallback_reason")
        self.req_id = 1
        warm = self._rpc({"id": 1, "op": "embed", "texts": SAMPLE_TEXTS[:4], "use_cache": False})
        if not warm.get("ok"):
            raise RuntimeError(f"Worker {backend} failed warmup: {warm}")
        wres = warm.get("result") or warm
        self.device_reported = str(wres.get("device", self.device_reported))
        self.req_id = 2

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker {self.backend} closed stdout")
        return json.loads(line)

    def _loop(self) -> None:
        while not self.stop_evt.is_set():
            try:
                self.req_id += 1
                res = self._rpc({"id": self.req_id, "op": "embed", "texts": SAMPLE_TEXTS, "use_cache": False})
                if res.get("ok"):
                    self.batches += 1
                    self.texts += len(SAMPLE_TEXTS)
                else:
                    self.errors += 1
            except Exception:
                self.errors += 1
                break

    def start_burst(self) -> None:
        self.batches = 0
        self.texts = 0
        self.errors = 0
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop_burst(self) -> dict[str, Any]:
        self.stop_evt.set()
        if self.thread:
            self.thread.join(timeout=10.0)
        return {
            "backend_requested": self.backend,
            "backend_reported": self.backend_reported,
            "device_reported": self.device_reported,
            "fallback_reason": self.fallback_reason,
            "batches": self.batches,
            "texts": self.texts,
            "errors": self.errors,
        }

    def close(self) -> None:
        self.stop_evt.set()
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({"id": 999999, "op": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def generate_vision_probe(out_path: Path) -> dict[str, Any]:
    """Generates a randomized shapes image with zero hints in filename."""
    rng = random.SystemRandom()
    w, h = 640, 400
    img = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    colors = {
        "red": (220, 40, 40),
        "blue": (35, 90, 225),
        "green": (35, 175, 70),
        "yellow": (235, 195, 25),
    }
    shapes = ["circle", "square", "triangle"]
    zones = [("left", 95), ("center", 320), ("right", 545)]
    chosen_zones = rng.sample(zones, 3)
    items: list[dict[str, str]] = []
    chosen_colors = rng.sample(list(colors.keys()), 3)
    chosen_shapes = [rng.choice(shapes) for _ in range(3)]
    for (zname, cx), cname, sname in zip(chosen_zones, chosen_colors, chosen_shapes):
        cy = rng.randint(135, 265)
        r = rng.randint(46, 58)
        rgb = colors[cname]
        if sname == "circle":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=3)
        elif sname == "square":
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=3)
        else:
            draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb, outline=(20, 20, 20))
        items.append({"zone": zname, "color": cname, "shape": sname})
    items.sort(key=lambda x: ["left", "center", "right"].index(x["zone"]))
    img.save(out_path, format="PNG")
    return {"image_size": [w, h], "count": len(items), "items": items}


def score_vision_answer(answer_text: str, truth: dict[str, Any]) -> dict[str, Any]:
    low = answer_text.lower()
    expected = truth["items"]
    color_hits = sum(1 for it in expected if it["color"] in low)
    shape_hits = sum(1 for it in expected if it["shape"] in low)
    # Try parsing JSON block if model returned JSON
    exact_item_matches = 0
    parsed = None
    s_i = answer_text.find("{")
    e_i = answer_text.rfind("}")
    if s_i != -1 and e_i > s_i:
        try:
            parsed = json.loads(answer_text[s_i : e_i + 1])
            pred_items = parsed.get("items") or parsed.get("shapes") or []
            if isinstance(pred_items, list):
                for exp in expected:
                    if any(
                        str(p.get("zone", p.get("position", ""))).lower() == exp["zone"]
                        and str(p.get("color", "")).lower() == exp["color"]
                        and str(p.get("shape", "")).lower() == exp["shape"]
                        for p in pred_items
                        if isinstance(p, dict)
                    ):
                        exact_item_matches += 1
        except Exception:
            pass
    # Also fallback phrase check: all 3 keywords near each other isn't assumed — keep strict!
    return {
        "expected_count": len(expected),
        "color_mention_hits": color_hits,
        "shape_mention_hits": shape_hits,
        "strict_json_parsed": parsed is not None,
        "exact_zone_color_shape_matches": exact_item_matches,
        "exact_match_rate": round(exact_item_matches / len(expected), 3),
        "passed_strict": exact_item_matches == len(expected),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    probe_png = OUT_DIR / "eval_probe.png"
    truth = generate_vision_probe(probe_png)
    (OUT_DIR / "eval_probe_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"[EVAL] Generated randomized probe: {truth}")

    srv_proc = subprocess.Popen(
        [sys.executable, str(SERVER_PY), "--host", "127.0.0.1", "--port", str(PORT), "--backend-port", str(BACKEND_PORT), "--no-autoload"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "port": PORT,
        "k22": {},
        "vision": {},
    }
    cpu_w: EmbedBurstWorker | None = None
    npu_w: EmbedBurstWorker | None = None
    try:
        wait_server_ready()
        print("[EVAL] Ephemeral NINE-Core server ready on :9193")

        # 1. Load BALANCED profile for K22
        t_load0 = time.perf_counter()
        http_json("POST", "/nine/load", {"profile": "BALANCED", "ctx": 8192}, timeout=180.0)
        st_loaded = wait_model_loaded()
        load_s = round(time.perf_counter() - t_load0, 2)
        results["k22"]["load_s"] = load_s
        results["k22"]["active_config"] = st_loaded.get("active_config", {})
        results["k22"]["gpus_after_load"] = query_nvidia_smi()
        print(f"[EVAL] BALANCED loaded in {load_s}s")

        # Warmup LLM
        warm = run_llm_stream_once("Reply with OK.", max_tokens=16)
        print(f"[EVAL] Warmup done: {warm}")

        # Condition 1: Main LLM only (2 measured runs, cache_prompt=False for clean prefill+TTFT)
        runs_only = []
        for idx in range(2):
            r = run_llm_stream_once(f"[run-only-{idx}] " + PROMPT_LONG, max_tokens=160, cache_prompt=False)
            runs_only.append(r)
        st_only = http_json("GET", "/nine/status", timeout=5.0)
        results["k22"]["main_only"] = {
            "runs": runs_only,
            "avg_decode_tps": round(sum(r["decode_tps"] for r in runs_only) / len(runs_only), 2),
            "avg_ttft_ms": round(sum(r["ttft_ms"] for r in runs_only if r["ttft_ms"] is not None) / max(1, sum(1 for r in runs_only if r["ttft_ms"] is not None)), 2),
            "avg_prefill_tps": round(sum(r["prefill_tps"] for r in runs_only if r["prefill_tps"] is not None) / max(1, sum(1 for r in runs_only if r["prefill_tps"] is not None)), 2),
            "cpu_util_pct": st_only.get("cpu_util_pct"),
            "ram_used_gib": st_only.get("host_memory", {}).get("ram_used_gib"),
            "gpus": query_nvidia_smi(),
        }
        print(f"[EVAL] Main-only: {results['k22']['main_only']['avg_decode_tps']} tok/s, prefill={results['k22']['main_only']['avg_prefill_tps']} tok/s, TTFT={results['k22']['main_only']['avg_ttft_ms']} ms")

        # Condition 2: Main LLM + OpenVINO CPU Embedding Burst
        cpu_w = EmbedBurstWorker("openvino-cpu")
        runs_cpu = []
        cpu_w.start_burst()
        t_c0 = time.perf_counter()
        for idx in range(2):
            runs_cpu.append(run_llm_stream_once(f"[run-cpu-{idx}] " + PROMPT_LONG, max_tokens=160, cache_prompt=False))
        c_dur = time.perf_counter() - t_c0
        cpu_burst = cpu_w.stop_burst()
        st_cpu = http_json("GET", "/nine/status", timeout=5.0)
        results["k22"]["main_plus_cpu_embed"] = {
            "runs": runs_cpu,
            "avg_decode_tps": round(sum(r["decode_tps"] for r in runs_cpu) / len(runs_cpu), 2),
            "avg_ttft_ms": round(sum(r["ttft_ms"] for r in runs_cpu if r["ttft_ms"] is not None) / max(1, sum(1 for r in runs_cpu if r["ttft_ms"] is not None)), 2),
            "avg_prefill_tps": round(sum(r["prefill_tps"] for r in runs_cpu if r["prefill_tps"] is not None) / max(1, sum(1 for r in runs_cpu if r["prefill_tps"] is not None)), 2),
            "embed_burst": {**cpu_burst, "texts_per_s": round(cpu_burst["texts"] / max(1e-6, c_dur), 2), "duration_s": round(c_dur, 2)},
            "cpu_util_pct": st_cpu.get("cpu_util_pct"),
            "ram_used_gib": st_cpu.get("host_memory", {}).get("ram_used_gib"),
            "gpus": query_nvidia_smi(),
        }
        print(f"[EVAL] Main+CPU({cpu_burst['device_reported']}): {results['k22']['main_plus_cpu_embed']['avg_decode_tps']} tok/s, prefill={results['k22']['main_plus_cpu_embed']['avg_prefill_tps']} tok/s, embed={results['k22']['main_plus_cpu_embed']['embed_burst']['texts_per_s']} txt/s")
        cpu_w.close()
        cpu_w = None

        # Condition 3: Main LLM + OpenVINO NPU Embedding Burst
        npu_w = EmbedBurstWorker("openvino-npu")
        runs_npu = []
        npu_w.start_burst()
        t_n0 = time.perf_counter()
        for idx in range(2):
            runs_npu.append(run_llm_stream_once(f"[run-npu-{idx}] " + PROMPT_LONG, max_tokens=160, cache_prompt=False))
        n_dur = time.perf_counter() - t_n0
        npu_burst = npu_w.stop_burst()
        st_npu = http_json("GET", "/nine/status", timeout=5.0)
        results["k22"]["main_plus_npu_embed"] = {
            "runs": runs_npu,
            "avg_decode_tps": round(sum(r["decode_tps"] for r in runs_npu) / len(runs_npu), 2),
            "avg_ttft_ms": round(sum(r["ttft_ms"] for r in runs_npu if r["ttft_ms"] is not None) / max(1, sum(1 for r in runs_npu if r["ttft_ms"] is not None)), 2),
            "avg_prefill_tps": round(sum(r["prefill_tps"] for r in runs_npu if r["prefill_tps"] is not None) / max(1, sum(1 for r in runs_npu if r["prefill_tps"] is not None)), 2),
            "embed_burst": {**npu_burst, "texts_per_s": round(npu_burst["texts"] / max(1e-6, n_dur), 2), "duration_s": round(n_dur, 2)},
            "cpu_util_pct": st_npu.get("cpu_util_pct"),
            "ram_used_gib": st_npu.get("host_memory", {}).get("ram_used_gib"),
            "gpus": query_nvidia_smi(),
        }
        print(f"[EVAL] Main+NPU({npu_burst['device_reported']}): {results['k22']['main_plus_npu_embed']['avg_decode_tps']} tok/s, prefill={results['k22']['main_plus_npu_embed']['avg_prefill_tps']} tok/s, embed={results['k22']['main_plus_npu_embed']['embed_burst']['texts_per_s']} txt/s")
        npu_w.close()
        npu_w = None

        # Compute deltas honestly vs Main-only
        base_tps = results["k22"]["main_only"]["avg_decode_tps"]
        for k in ("main_plus_cpu_embed", "main_plus_npu_embed"):
            tps = results["k22"][k]["avg_decode_tps"]
            results["k22"][k]["decode_tps_delta_pct"] = round((tps - base_tps) / max(1e-6, base_tps) * 100.0, 2)

        # 2. Vision Probe (§9): verify capability before load (should be false) then load VISION profile
        caps_before = http_json("GET", "/nine/capabilities", timeout=5.0)
        results["vision"]["caps_before_vision_profile"] = caps_before.get("vision")
        try:
            t_v0 = time.perf_counter()
            http_json("POST", "/nine/load", {"profile": "VISION", "ctx": 8192}, timeout=240.0)
            st_vis = wait_model_loaded(timeout_s=240.0)
            caps_after = http_json("GET", "/nine/capabilities", timeout=5.0)
            results["vision"]["load_s"] = round(time.perf_counter() - t_v0, 2)
            results["vision"]["caps_after_vision_profile"] = caps_after.get("vision")
            results["vision"]["gpus_after_vision_load"] = query_nvidia_smi()

            img_b64 = base64.b64encode(probe_png.read_bytes()).decode("ascii")
            vis_req = {
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Identify all 3 colored geometric shapes from left to right. "
                                "Respond ONLY with strict JSON in this exact schema: "
                                '{"items":[{"zone":"left","color":"red|blue|green|yellow","shape":"circle|square|triangle"},'
                                '{"zone":"center","color":"...","shape":"..."},'
                                '{"zone":"right","color":"...","shape":"..."}]}'
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                }],
                "max_tokens": 1536,
                "temperature": 0.0,
                "stream": False,
            }
            req_t0 = time.perf_counter()
            vis_resp = http_json("POST", "/v1/chat/completions", vis_req, timeout=180.0)
            vis_lat = round(time.perf_counter() - req_t0, 2)
            ans = str(vis_resp["choices"][0]["message"].get("content", ""))
            score = score_vision_answer(ans, truth)
            results["vision"]["truth"] = truth
            results["vision"]["model_response"] = ans
            results["vision"]["latency_s"] = vis_lat
            results["vision"]["usage"] = vis_resp.get("usage")
            results["vision"]["score"] = score
            print(f"[EVAL] Vision result ({vis_lat}s): score={score}")
        except Exception as exc:
            results["vision"]["error"] = str(exc)
            results["vision"]["status"] = "failed_or_blocked"
            print(f"[EVAL] Vision error: {exc}")

    finally:
        if cpu_w:
            cpu_w.close()
        if npu_w:
            npu_w.close()
        try:
            http_json("POST", "/nine/unload", {}, timeout=15.0)
        except Exception:
            pass
        try:
            http_json("POST", "/nine/shutdown", {"kill_engine": True}, timeout=10.0)
        except Exception:
            pass
        time.sleep(0.5)
        try:
            srv_proc.terminate()
            srv_proc.wait(timeout=8)
        except Exception:
            srv_proc.kill()

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EVAL] Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

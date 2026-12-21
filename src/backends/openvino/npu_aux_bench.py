#!/usr/bin/env python3
"""
NINE-Core Phase 7: Intel AI Boost NPU vs Core Ultra 9 285K CPU Synthetic IR Microbenchmark

IMPORTANT (§5 Transparency):
  - This benchmark constructs a **synthetic random-weight 4-layer 384d FP16 MLP IR**
    (NOT a trained embedding/reranker model).
  - It is **NOT connected to live NINE-Core `/v1/embeddings` serving** (`adoption_status: candidate_only`).
  - It does NOT measure tokenizer/pre-post processing, retrieval accuracy, or concurrent GPU load.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import openvino as ov
from openvino.runtime import opset13 as ops


def build_tiny_encoder_ir(batch: int = 1, seq_len: int = 128, hidden: int = 384, n_layers: int = 4) -> ov.Model:
    """Builds a realistic 4-layer MiniLM-class transformer/MLP encoder IR (FP16 weights) for reproducible aux bench."""
    rng = np.random.default_rng(42)
    inp = ops.parameter([batch, seq_len, hidden], np.float32, name="input_emb")
    x = inp
    for i in range(n_layers):
        # FFN / projection block representative of MiniLM-L6 / BGE-small / reranker workload
        w1 = ops.constant(rng.standard_normal((hidden, hidden * 4)).astype(np.float16) * 0.02, name=f"l{i}_w1")
        w1_f = ops.convert(w1, np.float32)
        h = ops.matmul(x, w1_f, False, False)
        h = ops.gelu(h, "tanh")
        w2 = ops.constant(rng.standard_normal((hidden * 4, hidden)).astype(np.float16) * 0.02, name=f"l{i}_w2")
        w2_f = ops.convert(w2, np.float32)
        h2 = ops.matmul(h, w2_f, False, False)
        x = ops.add(x, h2)
    # Mean pool over sequence -> [batch, hidden] embedding
    axes = ops.constant(np.array([1], dtype=np.int64))
    pooled = ops.reduce_mean(x, axes, keep_dims=False)
    return ov.Model([pooled], [inp], "nine_aux_encoder_384d_4L")


def bench_device(core: ov.Core, device: str, batch: int, seq_len: int, hidden: int, iters: int = 30) -> dict:
    model = build_tiny_encoder_ir(batch=batch, seq_len=seq_len, hidden=hidden, n_layers=4)
    t0 = time.perf_counter()
    try:
        compiled = core.compile_model(model, device)
    except Exception as exc:
        return {"device": device, "status": "unsupported", "error": str(exc)}
    compile_ms = (time.perf_counter() - t0) * 1000.0

    req = compiled.create_infer_request()
    x = np.random.default_rng(7).standard_normal((batch, seq_len, hidden)).astype(np.float32)

    # Warmup
    for _ in range(5):
        req.infer({0: x})

    latencies_ms = []
    out_sample = None
    for _ in range(iters):
        ts = time.perf_counter()
        res = req.infer({0: x})
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)
        if out_sample is None:
            out_sample = next(iter(res.values())).copy()

    med_ms = statistics.median(latencies_ms)
    return {
        "device": device,
        "status": "ok",
        "batch": batch,
        "seq_len": seq_len,
        "compile_ms": round(compile_ms, 1),
        "median_ms": round(med_ms, 3),
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "p95_ms": round(sorted(latencies_ms)[int(0.95 * len(latencies_ms))], 3),
        "throughput_req_s": round(1000.0 * batch / med_ms, 1),
        "out_norm": round(float(np.linalg.norm(out_sample)), 5),
    }


def main() -> int:
    core = ov.Core()
    devs = list(core.available_devices)
    dev_names = {}
    for d in devs:
        try:
            dev_names[d] = core.get_property(d, "FULL_DEVICE_NAME")
        except Exception:
            dev_names[d] = d

    results = {
        "openvino_version": ov.__version__,
        "model_kind": "synthetic_random_weight_ir_4L_384d",
        "trained_model_used": False,
        "connected_to_live_serving": False,
        "adoption_status": "candidate_only_not_integrated",
        "caveat": (
            "Measures synthetic random-weight FP16 MLP IR inference only; excludes tokenizer/"
            "pre-post processing, real retrieval accuracy, and concurrent GPU inference contention."
        ),
        "available_devices": dev_names,
        "benchmarks": [],
    }

    target_devs = [d for d in ("CPU", "NPU") if d in devs]
    for batch, seq_len in [(1, 128), (1, 512), (8, 128)]:
        for d in target_devs:
            r = bench_device(core, d, batch=batch, seq_len=seq_len, hidden=384, iters=30)
            results["benchmarks"].append(r)
            print(f"[OpenVINO] {d:4s} B={batch} S={seq_len:3d} -> status={r['status']} compile={r.get('compile_ms','-')}ms med={r.get('median_ms','-')}ms ({r.get('throughput_req_s','-')} req/s)")

    out_path = Path(__file__).resolve().parent.parent.parent.parent / "benchmarks" / "results" / "phase7_openvino_npu_vs_cpu.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

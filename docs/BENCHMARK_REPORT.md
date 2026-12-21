# NINE-Core 実機性能比較・品質検証レポート (`docs/BENCHMARK_REPORT.md`)

**最終更新**: 2026-12-21（§5 証拠整合・計測条件厳密化反映）
**測定環境（既存 LM Studio 2.89.0・モデル本体は無改造のまま読み取り専用利用）**:
- **CPU**: Intel Core Ultra 9 285K（24C/24T: 8 P-Core `[0,1,10,11,12,13,22,23]`, 16 E-Core, AVX2/FMA/F16C/AVX-VNNI, 64 GiB DDR5-4800 / 実測 63.3 GB/s）
- **GPU 0**: NVIDIA GeForce RTX 4070 Ti SUPER（16 GB, `sm_89`, 実測 Stream BW **587.1 GB/s**, FP16 93.2 TFLOPS, INT8 331.3 TOPS, Display Active / 228W 上限）
- **GPU 1**: NVIDIA GeForce RTX 3060（12 GB, `sm_86`, 実測 Stream BW **362.6 GB/s**, FP16 28.3 TFLOPS, INT8 99.1 TOPS, PCIe Gen4 x4 / 127.5W 上限）
- **NPU**: Intel AI Boost NPU（OpenVINO 2024.0.0 — 合成 IR ベンチのみ実施、実推論経路未接続）
- **OS / Driver / CUDA**: Windows 11 WDDM（P2P 非対応）、CUDA Toolkit 13.5、MSVC 19.44 (`/O2 /Ob2 /DNDEBUG`)
- **主対象モデル**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（14.60 GiB, 27.85B params, 52層 Dense-Hybrid-SWA）＋公式 Apache-2.0 ドラフタ `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.74 GiB）

> **計測スコープに関する注記（重要）**:
> - 本レポート内の電力（W）およびエネルギー効率（J/tok）はすべて **`nvidia-smi` による GPU 2 枚合計のボード消費電力のみ** であり、CPU・マザーボード・電源を含む **PC 全体の消費電力ではありません**。
> - 比較は **(A) LM Studio 2.89.0 標準構成 vs NINE-Core 最適化一式（エンドツーエンド比較）** と **(B) 同一バックエンド内での一因子変更比較** を明確に分離して記載しています。
> - 稼働中サーバー（`127.0.0.1:9191`, `llama-server.exe`）を無停止保護しているため、§5 で追加した **5 回交互試行ベンチ・段階的 8K→1M 実トークン NIAH・同一 `tensor 65/35` G256 一因子再計測** は「未実施」とし、`scripts/run_exclusive_gpu_verification.ps1` に一括実行手順を収録しています。

---

## 1. 性能サマリーと根拠条件（Muse Glimmer 1.5 30B INT4 Q4_K）

| 指標 | 比較種別 | 基準実測値 | NINE-Core 実測値 | 測定条件・注記 |
|---|---|---|---|---|
| **Draft OFF Decode (`llama-bench tg128`)** | 同一バックエンド一因子比較 | 28.54 ± 0.68 tok/s (`layer 75/25`, `G256=0`) | **37.47 ± 0.24 tok/s** (`tensor 65/35 + G256=1`) | 5回平均 (`pp1024 / tg128`, FA=ON, `t=8`) |
| **実運用チャット 5 課題横断（単回 `n=1`/課題）** | エンドツーエンド比較（LM Studio 標準 vs NINE-Core 一式） | 26.15 avg / 26.82 med tok/s (`LMS 2.89.0, 75:25, Draft OFF`) | **68.55 avg / 62.71 med tok/s** (`Tensor 65/35 + DFlash n=8 + MIRROR=1`) | 5 異種課題の横断集計（各課題 1 試行）。同一課題 5 回交互分布は **未実施** (`bench_chat_realworld.py --runs 5`) |
| **Python 単課題 (Decode)** | エンドツーエンド比較 | 26.28 tok/s | **110.76 tok/s** (`n=15`) / **105.56 tok/s** (`n=8`) | `max_tokens=256`, `temp=0`, `seed=42`, `n=1` |
| **GPU のみエネルギー効率 (J/tok)** | エンドツーエンド比較 | 8.74 J/tok（GPU 2 枚のみ） | **3.47〜3.81 J/tok**（GPU 2 枚のみ） | `nvidia-smi` ボード電力 / Decode tok/s（**PC 全体電力ではない**） |
| **1M Context (`-c 1048576`) 確保と短プロンプト動作** | 同一バックエンド（Hybrid SWA KV） | ~64K（F16 KV 上限目安） | **設定 `1,048,576` を専用 VRAM 内確保確認（実投入 6,966 tok で 25.63 tok/s）** | **重要**: 1M 実トークン投入・1M 位置別 NIAH 検索は **未実施**（§4 参照） |
| **Prefix Cache TTFT（6.8K プロンプト）** | 同一バックエンド（cold vs same prefix） | 8,302.7 ms（初回 cold） | **205.5 ms**（同一 prefix 2 回目） | 変更 prefix (`mutated_prefix`) の分離再測は **未実施** (`--prefix-cache-bench` で対応済み) |

---

## 2. Draft OFF：同一バックエンド内での配置戦略・独自カーネル A/B 比較（`llama-bench`, 5 回平均）

条件: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `pp1024`, `tg128`, Flash Attention ON, `threads=8`, `b=2048`, `ub=512`, 同一量子化・同一モデル・同一パッチ済みビルド。

| 構成 | Split Mode / Ratio | `NINE_CORE_G256` | `pp1024` (tok/s) | `tg128` (tok/s) | 所見 |
|---|---|---:|---:|---:|---|
| Layer Split（基準） | `layer 75/25` | `0` | **1,767.37 ± 7.82** | 28.54 ± 0.68 | Prefill 最速、Decode は直列律速 |
| Layer Split + 独自 `Q4_G256` | `layer 75/25` | `1` | 1,131.59 ± 60.81 | **29.61 ± 1.00** | Decode **+3.75%**（全 417 テンソル SoA 化）、Prefill は `-36%`（長入力では不利） |
| Layer Split 過多 GPU0（**不採用**） | `layer 85/15` / `90/10` | `0` | — | 25.67 / 24.30 | WDDM VRAM 圧迫＋228W 電力上限により悪化 |
| 逆順 Layer Split | `layer CUDA1/CUDA0 25/75` | `0` | 1,601.8 | 28.50 ± 0.51 | 75/25 とほぼ同等 |
| Parallel Tensor Split | `tensor 60/40` / `70/30` | `0` | 922.7 / 1,022.3 | 34.97 / 35.14 | 並列帯域活用で大幅向上 |
| **Parallel Tensor Split** | **`tensor 65/35`** | `0` | 979.96 ± 1.15 | **36.34 ± 0.44** | **+27.3%**（Prefill は Layer 比 `-44.6%` のため入出力比に依存） |
| **Parallel Tensor Split + 独自 `Q4_G256`** | **`tensor 65/35`** | **`1`** | 869.73 ± 0.79 | **37.47 ± 0.24** | **Draft OFF Decode 最速（+31.3%）、ただし `pp1024` は `-11.2%`。パッチ 0003 改修後の排他再測は未実施** |

---

## 3. DFlash-2 投機デコード・配置比較・実運用チャット（5 異種課題の単回横断集計）

条件: 同一 GGUF (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), `ctx=8192`, `FA=ON`, `temperature=0.0`, `top_k=1`, `seed=42`, `max_tokens=256`, 公式チャットテンプレート (`--jinja`, `reasoning_effort=low`), `cache_prompt=False`。
**統計上の注記**: 下表は **5 つの異なる課題（各 `n=1`）を横断した単純平均・中央値** であり、同一課題の反復分布や安定した p95 ではありません。また `GPU J/tok` は **GPU 2 枚のボード電力のみ** です。5 回交互反復＋正答率付き再測は `benchmarks/bench_chat_realworld.py --runs 5`（未実施・排他検証スクリプト収録）で取得します。

| エンジン / 構成 | 比較種別 | 日本語解説 | Python | C++20 | 英語分析 | 日本語JSON | 5課題単純平均 | 5課題横断中央値 | TTFT 中央値 | GPUのみ J/tok | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LM Studio 2.89.0 (`layer 75/25`, Draft OFF) | E2E基準 | 27.35 | 26.28 | 27.17 | 26.82 | 23.12 | 26.15 | 26.82 | 438 ms | 8.74 | 外部比較基準 |
| NINE-Core `layer 75/25` + DFlash **CPU** (`n=8`) | 一因子(配置) | 16.02 | 30.93 | 21.50 | 15.70 | 14.82 | 19.79 | 16.02 | 793 ms | 5.27 | **不採用**（-40%） |
| NINE-Core `layer 75/25` + DFlash **CUDA1** (`n=15`) | 一因子(配置) | 44.78 | 99.81 | 61.45 | 48.71 | 52.44 | 61.44 | 52.44 | 473 ms | **3.47** | 採用（`LOW_POWER`） |
| NINE-Core `tensor 65/35` + DFlash **CUDA1** (`n=15`, `MIRROR=1`) | 一因子(n) | 57.93 | **110.76** | 67.91 | 48.70 | 50.81 | 67.22 | 57.93 | 477 ms | 3.76 | **採用（`CODING`）** |
| **NINE-Core `tensor 65/35` + DFlash CUDA1 (`n=8`, `MIRROR=1`)** | 一因子(n) | **62.71** | **105.56** | **68.12** | **52.82** | **53.54** | **68.55** | **62.71** | 478 ms | **3.81** | **現行既定（`BALANCED`/`FAST_DECODE`）** |
| NINE-Core `tensor 65/35` + DFlash (`n=8/15`, `G256=1`) | 一因子(G256) | 28.3 / 16.9 | 48.4 / 30.0 | 32.5 / 19.5 | 23.7 / 13.8 | 25.0 / 13.9 | 31.6 / 18.8 | 28.3 / 16.9 | 789 / 892 ms | 8.57 / 13.94 | **DFlash併用時は不採用**（`dflash_g256_conflict_guard`） |

---

## 4. Phase 4 Hybrid SWA KV Cache（Global `Q4_1` / Local SWA `F16`）長文コンテキスト計測

> **重要な区別（§5 修正済み）**: 以下の既存測定は **設定コンテキスト長 (`-c`) の専用 VRAM 確保** と **6,966〜13,916 トークン入力での推論動作** を確認したものであり、**256K / 512K / 1M のフル入力長に対する実トークン投入・検索正答率は未実施** です。フル入力長の段階的 NIAH 検証には `benchmarks/bench_long_context_niah.py`（8K→32K→128K→256K→512K→1M、序盤/中盤/終盤＋更新前後識別・複数 seed・専用/共有メモリ記録）を使用します。

| 設定 Context (`-c`) | VRAM 確保確認 | Split / Draft | 実投入非キャッシュ入力 | 完了処理トークン | 段階 NIAH 検索正答率 | Prefill (tok/s) | Decode (tok/s) | GPU0 専用 Peak (空き) | GPU1 専用 Peak (空き) |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| **8,192** | 専用 VRAM 内 OK | `tensor 65/35` + DFlash `n=15` | 1,684 tok | 1,812 tok | **未実施** (16K文字別試験のみPASS) | 796.8 | 47.58 | 11,695 MiB (+4,367) | 8,504 MiB (+3,610) |
| **32,768** | 専用 VRAM 内 OK | `tensor 65/35` + DFlash `n=8` | 6,966 tok | 7,094 tok | **未実施** | 834.5 | 78.43 | 11,795 MiB (+4,267) | 8,552 MiB (+3,562) |
| **131,072** | 専用 VRAM 内 OK | `tensor 65/35` + DFlash `n=8` | 13,916 tok | 14,044 tok | **未実施** | 839.5 | 66.44 | 12,205 MiB (+3,857) | 8,788 MiB (+3,326) |
| **262,144** | 専用 VRAM 内 OK | `layer 70/30` (Draft OFF) | 13,916 tok | 14,044 tok | **未実施** | 2,015.2 | 25.97 | 13,257 MiB (+2,805) | 6,222 MiB (+5,892) |
| **524,288** | 専用 VRAM 内 OK | `layer 60/40` (Draft OFF) | **6,966 tok** | 7,094 tok | **未実施** | 1,491.8 | 25.07 | 13,515 MiB (+2,547) | 9,554 MiB (+2,560) |
| **1,048,576 (1M)** | 専用 VRAM 内 OK | `layer 55/45` (Draft OFF) | **6,966 tok** | 7,094 tok | **未実施** | 1,360.6 | 25.63 | 13,096 MiB (+2,966) | 10,628 MiB (+1,486) |

---

## 5. 品質・数値精度検証（隠蔽なし）

### A. 短窓 Perplexity 比較（実技術文書 8,192 トークン / 16 chunks × **`c=512`**）

> **適用範囲の限定**: 本 PPL は **`c=512` の短窓（8,192 トークン分割評価）における KV / 重み量子化誤差の比較** であり、**128K〜1M 長文における遠距離参照・検索品質の証明にはなりません**。

| 構成 | Perplexity (PPL, `c=512`) | ΔPPL | 評価 |
|---|---:|---:|---|
| 基準 `F16 / F16` KV (`G256=0`) | **5.2727 ± 0.2039** | 基準 | — |
| 独自 `Q4_G256` カーネル (`G256=1`, `F16/F16` KV) | **5.2767 ± 0.2041** | **+0.0040 (+0.076%)** | 短窓 PPL ほぼ等価（SM89/SM86 数値検証 `max_abs <= 2.74e-05`、`docs/CUDA_G256_VERIFICATION.md`） |
| **Hybrid SWA KV (`Q4_1` Global / `F16` SWA)** | **5.2885 ± 0.2048** | **+0.0158 (+0.30%)** | 短窓劣化は軽微（128K〜1M での長距離検索品質は `bench_long_context_niah.py` で別途検証要） |
| All-`Q4_1` KV (`Q4_1` Global / `Q4_1` SWA) | 5.3691 ± 0.2080 | +0.0964 (+1.83%) | Hybrid KV 比 6.1× 劣化が大きく、SWA F16 維持の有効性を確認 |

### B. タスク品質検証 (`benchmarks/verify_quality.py`)

- **改修前（旧テスト）の限界**: C++20・OpenSCAD・PowerShell は単語一致（smoke）のみで無効なコードでも通り得たほか、Python はホスト `exec()` を直接実行し、Agentic は JSON 配列形式のみだった。
- **改修後（§5 刷新版 `benchmarks/verify_quality.py`）**:
  - `tier: "smoke"`（単語一致）と `tier: "functional"`（Python AST 構造検査・C++20 コンパイル構文検査・OpenSCAD 構造＋CLI STL 貫通穴/寸法検査・PowerShell 非実行 AST パース・Agentic モックツール状態変更確認）を厳密分離。
  - ホスト上での生成コード直接実行を全面廃止（未隔離実行は明示的に `skipped`）。
  - 負例ユニットテスト（`tests/test_quality_and_benchmarks.py`）により、キーワードだけ詰めた無効コードで全機能試験が確実に FAIL することを確認済み。
  - 新規機能試験のライブモデル一括実行は稼働中サーバー保護のため排他検証時に実施（旧 10 項目ライブ結果は 9/10 初回 PASS・PowerShell 上限修正後再確認済みの参考記録）。

---

## 6. Phase 7（Intel AI Boost NPU 合成 IR ベンチ）および Phase 8（多モデル横断）

### Phase 7: Intel AI Boost NPU vs Core Ultra 9 285K CPU（**合成 4 層 384d ランダム重み IR**）

> **ステータス: 採用候補（実運用経路未接続 / `connected_to_live_serving: false`）**
> 以下は `src/backends/openvino/npu_aux_bench.py` による **合成ランダム重み 4 層 FP16 MLP IR** の単体計測であり、学習済み Embedding/Reranker モデル・トークナイザ前後処理・検索品質・GPU 推論同時実行時の競合影響は含みません。

| 合成 IR ワークロード | 285K CPU 中央値 | Intel NPU 中央値 | 速度比 | 現状区分 |
|---|---:|---:|---:|---|
| 短文単発 (`B=1, S=128`) | **1.048 ms** (955 req/s) | 1.557 ms (642 req/s) | 0.67× | 不採用候補（CPU 優位） |
| 長文 (`B=1, S=512`) | 4.382 ms (228 req/s) | **3.291 ms (304 req/s)** | 1.33× | **採用候補（未接続・実モデル未検証）** |
| バッチ (`B=8, S=128`) | 6.510 ms (1,229 req/s) | **4.965 ms (1,611 req/s)** | 1.31× | **採用候補（未接続・実モデル未検証）** |

### Phase 8: 多アーキテクチャ横断検証（`D:\AI\LLM` 既存モデル読み取り専用, `pp512 / tg128`, 3 回平均）

| モデル | アーキテクチャ / サイズ | Layer Split (`tg128`) | Tensor 65/35 (`tg128`) | 効果 / 運用ルール |
|---|---|---:|---:|---|
| **Muse Glimmer 1.5 30B** | Dense-Hybrid-SWA / 14.60 GiB | 28.54 tok/s | **36.34〜37.47 tok/s** | **+27〜31%**（+DFlash-2 で 5 課題横断平均 68.6） |
| **Qwen3.8-27B** | Dense / 15.65 GiB Q4_K_M | 26.27 ± 0.28 tok/s | **32.59 ± 0.02 tok/s** | **+24.1%** |
| **Gemma-4-31B-it-QAT** | Dense-Hybrid-SWA / 16.42 GiB Q4_0 | 23.73 ± 0.26 tok/s | **28.83 ± 0.70 tok/s** | **+21.5%** |
| **Qwen3.5-35B-A3B** | MoE / 19.71 GiB Q4_K_M | **136.05 ± 3.88 tok/s** (PP 3,659) | WDDM ストール（不採用） | **`moe_wddm_guard` により `-sm layer 60,40` へ保護** |
| **Gemma-4-26B-A4B-it** | MoE+SWA / 21.07 GiB Q6_K | **95.84 ± 0.43 tok/s** (PP 3,488) | 不採用（MoE 保護） | `moe_wddm_guard` により Layer Split 保護 |

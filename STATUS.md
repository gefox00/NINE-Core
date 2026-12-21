# STATUS.md — Project NINE-Core

**最終更新**: 2026-12-21
**全体ステータス**: **Phase 0 〜 Phase 9 全フェーズ完了・実機検証済み（挑戦目標 60 tok/s 突破: 実運用平均 68.55 tok/s / Python 最大 110.76 tok/s / ライブ API 平均 104.64 tok/s）**

---

## フェーズ別進捗一覧

| Phase | 内容 | 状態 | 主な成果物・実測値 |
|---|---|---|---|
| **Phase 0** | 実機調査・OSS調査・リポジトリ初期化 | **完了** | Core Ultra 9 285K / 4070 Ti SUPER / 3060 / NPU 実測監査、Strata / llama.cpp / muse-inference / SGLang / vLLM 調査 |
| **Phase 1** | 独立 CUDA ビルド・基準ベンチマーク | **完了** | `build-upstream/bin/` (`sm_86;sm_89`, `/O2 /Ob2 /DNDEBUG`), LM Studio 2.89.0 vs 独立ビルド実測 |
| **Phase 2** | Hardware Profiler / Model Analyzer / 非対称配置 / Auto-Tuner | **完了** | `nine-probe.exe`, `nine-analyze.exe` (100% 均一 Q4_K 監査発見), `nine-plan.exe`, `autotuner.py` (SQLite 履歴で `tensor 65:35` 自動確定) |
| **Phase 3** | DFlash-2 統合・配置比較・Issue #27833 解消 | **完了** | Patch 2 (`NINE_CORE_MIRROR_LM_HEAD=1`) で `Tensor 65/35 + DFlash-2 CUDA1` 実現: **平均 68.55 / 中央値 62.71 / 最大 110.76 tok/s** (2.62×)、CPU配置 (-40%) は不採用 |
| **Phase 4** | Hybrid SWA KV Cache・1M 長文・Prefix Cache | **完了** | Patch 1 (PR #35154) 統合: **32K 78.4 tok/s・128K 66.4 tok/s・1M (1,048,576) 専用 VRAM 収容実動作** (ΔPPL +0.0158 vs All-Q4_1 +0.0964)、Prefix Cache TTFT 40.4× 短縮 |
| **Phase 5** | Nsight Systems 実機解析・Roofline 特定 | **完了** | `docs/PROFILING_ANALYSIS.md`: Layer 75/25 は 95.0% `mul_mat_vec_q`、Tensor 65/35 は 23.1% BF16 AllReduce (中央値 22.4 µs)、実測物理上限の ~82% 到達 |
| **Phase 6** | 独自 SM86/SM89 CUDA カーネル (`Q4_G256`) | **完了** | `nine_q4g256.{cuh,cu}`: M=1 Decode **+3.1〜+3.8%** (`37.47 tok/s`, ΔPPL `+0.0040`)、M≥4 は Tensor Core `mmq-few` に劣後するため Draft OFF 専用条件付き採用 |
| **Phase 7** | Intel AI Boost NPU / CPU OpenVINO 検証 | **完了** | `src/backends/openvino/npu_aux_bench.py`: `S=512`/`B=8` で NPU が 285K CPU を **+31〜+33%** 上回り GPU/CPU 競合ゼロを確認 |
| **Phase 8** | 多モデル横断対応（Qwen / Gemma / Dense / MoE） | **完了** | Qwen3.8-27B Dense (+24.1%)・Gemma-4-31B Dense (+21.5%) で Tensor 65/35 汎用効果実証、Qwen3.5 MoE (136.1 tok/s)・Gemma-4 MoE (95.8 tok/s) は自動 Layer 保護 |
| **Phase 9** | 運用 GUI・API サーバー・テスト・ドキュメント | **完了** | `127.0.0.1:9191` 全 OpenAI/`/nine/*` API＋6 タブ日本語運用コンソール (`/ui`, リアルタイム PCIe/CPU/GPU グラフ・43 モデル自動検出・SSE チャット・ログ・品質診断・`NINE-Core-GUI.bat` ワンクリック起動)、9/9 自動テスト PASS、`README.md`・レポート一式 |

---

## 次回セッション向け発展候補（Phase 10 以降）

1. **Tensor Core (`mma.sync`) 対応 `Q4_G256` Few-Row MMQ カーネル (`M=4..16`)**: DFlash-2 検証バッチでも `Q4_G256` の帯域削減 (-8.3%) と INT8 Tensor Core 演算性能を両立する次世代カーネル開発。
2. **Meta 純正 Packed INT4 (`safetensors` + `packed_quant_config.json`) ダイレクトローダー**: 分数ゼロ点・Group256 係数をそのまま読み込む直接ロード経路の追加。
3. **Intel NPU 補助推論の `/v1/embeddings` 常駐ワーカー統合**: `S≥512` / バッチ埋め込みリクエストを OpenVINO NPU へ自動ルーティング。

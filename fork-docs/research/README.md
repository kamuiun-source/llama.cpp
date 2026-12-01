# 調査・試作の目次

現行設定と最新の速度は [フォーク資料の目次](../README.md) から参照する。ここには実装候補、比較試作、保留・見送りを含む過去の結果を置く。

## プリフィル

- [gfx906の公開実装調査](prefill/rocm-prefill-public-implementations-20261129.md)
- [プリフィル専用経路の初期計画](prefill/prefill-stage1.md)
- [統合版の幅2,048設定と実測](../rocm/11-prefill-width.md)

## Furnace

- [MI50単体の27B起動設定・実験フラグ](furnace/README.md) · [エンジン比較と計測結果](furnace/27b-benchmarks.md)

## MTP

- [固定3幅の効率化](mtp/mtp3-efficiency-20261125.md) · [固定4幅・自動幅の調査](mtp/mtp4-methods-20261126.md)
- [同じ履歴と候補を使う固定リプレイ](mtp/rocm-mtp3-fixed-replay.md) · [CUDA上のpending hidden row](mtp/mtp-device-pending.md)
- [Packed ExpertでのMTP](mtp/packed-expert-mtp.md) · [2位置をまとめた検証](mtp/packed-expert-mtp-batch.md)

## Expertの常駐と計算分担

- [動的常駐](expert/expert-dynamic-residency.md) · [仮置き枠のLRU](expert/rocm-mtp3-scratch-lru.md)
- [RTXへの1〜2層常駐](expert/rocm-mtp3-rtx-expert-layer.md) · [公開ランキング301〜310位の常駐](expert/rocm-mtp3-rtx-ranked-experts.md) · [RTXへの初期分担試作](expert/rtx-expert-assist.md)
- [MI50のIQ3_XXS・IQ2_SのStrata方式](expert/rocm-iq3-strata-reuse-20261126.md)

## GPU間の受け渡しとExpert転送

- [固定3幅の公開転送実装](transfers/rocm-handoff-expert-transfer-20261127.md) · [vLLM・Strataの転送比較](transfers/vllm-strata-transfers.md) · [GPU間の受け渡し計測](transfers/gpu-expert-handoff.md)
- [共有RAM入力とQ8_1量子化](transfers/rocm-mtp3-mapped-input-q8.md) · [Shared Expertの並行化](transfers/shared-expert-overlap.md)
- [Expert転送前のRAMコピーの提案・結果](transfers/improvement1-upload-memcpy.md#expert-upload-copy-results) · [MI50→RTXの戻り同期の提案・結果](transfers/step2-shared-return-sync.md#mi50-return-sync-results)

## GPUカーネルとデコード内訳

- [MI50での27B Q4_K dense投影の重み再配置](kernels/gfx906-q4k-dense-repack.md)
- [gfx906のIQ2_SとIQ4_NL](kernels/gfx906-iq2s-iq4nl-20261126.md) · [CUDA HC投影・融合の実験](kernels/hc-projections.md)
- [RTXのAttention・Shared Expert・HC](kernels/cuda-components.md) · [RTXとMTPの待ち時間](kernels/cuda-wait-breakdown.md)
- [Decodeパイプラインの試作](kernels/decode-pipeline-experiments.md) · [2026-11-17時点のボトルネック](kernels/decode-bottleneck-review-20261117.md)

## Windows Vulkan

- [Expert転送と動的常駐](vulkan/vulkan-expert-overlap.md) · [Hot Expert計算と転送](vulkan/vulkan-full-hot-overlap.md) · [昇格の転送](vulkan/vulkan-promotion-overlap.md)
- [転送キューと演算キュー](vulkan/vulkan-transfer-compute.md) · [Submitの削減](vulkan/vulkan-submit-reduction.md) · [待ち時間の内訳](vulkan/vulkan-wait-breakdown.md)
- [2位置のIQ4_NL重み復号](vulkan/vulkan-iq4nl-pair.md)

## 参考実装と移植

- [公開フォークの採否一覧](reference/performance-reference-forks.md) · [Qwen3.8用フォークの比較](reference/qwen38-forks-decode.md) · [公開投稿と計測条件の比較](reference/reference-decode-comparison-20261119.md)
- [VulkanからROCmへ移植できる経路](reference/linux-rocm-portability.md) · [tandem.cppの取り込み候補](reference/tandem-adoption-review.md) · [コミュニティの改善案](reference/community-performance-approaches.md)

## 再現用入力と計測方法

- Linux ROCmの過去ログはローカル `/home/t-saka/Documents/Codex/benchmark-archive/rocm/` の日付別フォルダに保存。旧パスは同じ場所の `locations.tsv` で引ける。
- [固定5問](dialogue-benchmark-prompts.md) · [数値検証20問](numeric-accuracy-prompts-ja.json)
- [対話別テレメトリー](benchmark/dialogue-telemetry.md) · [Router IDと待ちの計測](benchmark/spin-router-telemetry.md)
- [起動中のフラグ切り替えと出力比較](benchmark/rocm-live-output-flags-20261127.md) · [共通の検証ビルド](benchmark/shared-validation-build.md)

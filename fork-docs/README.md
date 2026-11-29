# フォーク資料の目次

現在の主対象は、LinuxでRTX 4070 TiとMI50を併用する `codex/rocm-integrated-test`。通常起動は固定MTP 3幅・プリフィル幅2,048。以下から目的別に参照する。

| 知りたいこと | 資料 |
| --- | --- |
| 通常起動の引数・環境変数 | [固定3幅の採用設定](rocm/10-decode-pipeline.md#単一バンク固定3幅の採用設定)、[採用フラグと比較用フラグ](teams/runtime-flags.md#linux-rocm固定3幅の採用設定) |
| 最新の速度・処理時間 | [ROCm最新計測サマリ](rocm/latest-performance.md)、[プリフィル幅と8K計測](rocm/11-prefill-width.md) |
| 今の作業・次に検討すること | [現在の作業](teams/current-work.md)、[チームの引き継ぎ](teams/README.md) |
| 試作の採否・以前の比較結果 | [テーマ別の調査・試作一覧](research/README.md)、[作業・判断の履歴](teams/coordinator-memory.md) |
| 実行の再現 | [固定5問](research/dialogue-benchmark-prompts.md)、[数値検証20問](research/numeric-accuracy-prompts-ja.json)、[計測・比較スクリプト](scripts/) |
| 作業手順・コミット方針 | [フォークの作業ルール](agent.md) |

## ROCmの実装と設計

- **Expert配置と演算** — [Routed Expert](rocm/01-routed-expert.md)、[Expert配置](rocm/03-expert-placement.md)、[Expert融合](rocm/05-expert-fusions.md)
- **GPU間転送と転送の重ね合わせ** — [CUDA・HIP間の転送](rocm/02-cuda-hip-transfer.md)、[MI50の転送と計算の並行化](rocm/04-mi50-transfer-overlap.md)、[Decodeの転送](rocm/06-decode-transfers.md)
- **生成とプリフィル** — [単一バンク・MTP固定3幅](rocm/09-single-bank-mtp3.md)、[Decodeパイプライン](rocm/10-decode-pipeline.md)、[プリフィル幅](rocm/11-prefill-width.md)
- **設計の背景** — [基本設計](design/basic-design.md)、[実装計画](design/implementation-plan.md)、[VulkanからROCmへの移植計画](design/linux-rocm-port.md)

## 過去の構成

Windows・Vulkanの測定は[テーマ別のVulkan資料](research/README.md#windows-vulkan)と[Windows用の採用設定](teams/runtime-flags.md#windows-vulkan高速固定3幅の採用設定)を参照。Linux CUDA＋HIPの起動と開発環境には[引き継ぎ資料](teams/linux-cuda-hip.md)がある。

生ログ、応答JSON、プロファイルはGit外に保管する。リポジトリでは、各比較資料に実行条件・結果・採否と生ログの場所を記録する。

# Furnace・MI50単体の27B

対象はHuihui Qwen3.8-27B abliterated UD-Q4_K_XL。Furnaceの基点は `fb81dc9`。ローカル試作の基準ブランチは `codex/furnace-mi50-27b-port`。

## 通常起動

`llama-server` に `--spec-type draft-mtp --spec-draft-n-max 2` を指定する。MTPで候補2個、本体は3位置を検証する。比較時の共通設定はMI50（ROCm0）のみ・全層GPU・Flash Attention有効・コンテキスト4,096・バッチ2,048・マイクロバッチ512、Q4_K・Q5_K・IQの再配置を有効。

## 実験フラグ

| 設定 | 値 | 運用 |
| --- | --- | --- |
| `GGML_CUDA_REPACK_Q8_0` | 起動時に `1` | 既定OFF。短文・約2K入力の生成改善を確認できなかった |
| `LLAMA_HIP_GFX906_MTP_DRAFT_D2D_MODE_FILE` | ファイル内容が `on` / `off` | 既定OFF。候補間の隠れ状態D2Dのみ |
| `GGML_CUDA_REPACK_ADD_MODE_FILE` | ファイル内容が `1` / `0` | 既定OFF。3位置の投影と残差加算を融合 |

モードファイルのフラグはサーバー起動時にパスを指定し、ファイル内容はリクエスト間に変更できる。コンテナで使う場合は、モードファイルを置くディレクトリをマウントする。

[計測結果と今回の試作](27b-benchmarks.md)

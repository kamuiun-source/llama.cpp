# MI50でのQ4_K dense投影の重み再配置

開始点は `codex/rocm-integrated-test` の `4896bc1ed`。試作ブランチは `codex/rocm-27b-dense`。対象モデルは手元の Huihui Qwen3.8-27B abliterated UD-Q4_K_XL。

## 比較する処理

- 対象はGGUF内で型が実際にQ4_Kのdense投影1つ。既存HIP MMVQと試作に、同じ重みと同じ入力を渡す。
- NInferのVolta向けロード時再配置を参考に、Q4_Kの量子化コードとスケールをgfx906の各レーンが読みやすい順に配置する。Q4_Kの値とQ8_1の入力量子化は共通とする。
- 最初は独立した計測プログラムで、通常のモデルロードや推論スケジューラへの組み込みは計測結果を見て判断する。生成やMTPを挟まず、単一投影のデコード相当の負荷を測る。

## 確認項目

- 同じ入力に対する全出力要素のビット一致数と最大絶対差。
- GPUイベントでウォームアップ後の投影時間を測り、実行順を入れ替えて比較する。
- 再配置の一回限りの費用と追加VRAMを記録する。カーネル単体に改善が出た場合は、連続した入力行やプリフィルへの影響を別に調べる。

参考資料 [NInferのV100実装ノート](https://github.com/dollarwong/ninfer-v100/blob/f17d37f/docs/v100.md)。

## 実機結果

MI50 gfx906、ROCm 7.2.1。比較元の `libggml-hip` は統合ブランチの `4896bc1ed` から gfx906 のみを対象にビルドした。GGUFから `blk.6.ffn_gate.weight`（内積長5,120、出力17,408）のQ4_K重みを読み、固定シードの1本の入力を既存HIPカーネルで一度だけQ8_1化して全方式で共有した。

GPUイベントでHIP Graph内の連続500投影を測り、順番を反転した4ラウンドを3プロセス実行した。表は投影1回あたりの中央値と範囲。量子化、GGUF読み込み、再配置、H2D、出力読み戻しは投影の区間外。

| 方式 | 投影時間 | 範囲 | 常駐重み容量 | 出力 |
| --- | ---: | ---: | ---: | --- |
| 既存HIP MMVQ | 110.436 µs | 110.101–110.569 µs | 50,135,040 B | 比較元 |
| 圧縮スケールのままレーン向け再配置（144 B/ブロック） | 133.563 µs | 133.215–134.097 µs | 50,135,040 B | ビット一致 |
| スケールと最小値も展開して再配置（148 B/ブロック） | 113.462 µs | 113.063–113.773 µs | 51,527,680 B | ビット一致 |
| 148 Bの再配置と1 wave/出力行 | 92.028 µs | 90.990–92.115 µs | 51,527,680 B | ビット一致 |
| 元のQ4_K配置と1 wave/出力行 | 102.334 µs | 102.047–102.540 µs | 50,135,040 B | ビット一致 |

各試作は3回とも17,408要素すべてが一致し、非有限値は0。1 wave版は、元の2 waveの部分和をレジスタ内で別々に作って最後に加算する。逆アセンブルでLDSとワークグループバリアが消えることを確認した。CPUで両レイアウトを同時に生成した時間は3.177–3.357 msで、ファイルI/Oと転送は含まない。

先行計測でも既存版110.432 µs、148 B・1 wave版92.198 µsだった。対照を追加した計測では、元の重み配置でも1 wave化で7.3%短縮した。1 wave化に148 Bの再配置を組み合わせると、さらに10.1%短縮し、既存版に対して16.7%短縮した。148 Bレイアウトの常駐重みは2.78%増える。再配置単独ではどちらのレイアウトも遅くなったため、既存経路へ適用する際は1 wave化と併せて判断する。

試作は単体ベンチマーク専用。通常のモデルロードと実行経路への組み込み、実モデル全体の生成速度、MTP検証、プリフィルの速度は未検証。

## 再現方法

`llama-cuda-rocm-dev:latest` 内で、ソースルートからHIPのみのRelease版 `ggml-hip` を作る。計測時の設定は `CMAKE_HIP_ARCHITECTURES=gfx906`、`GGML_HIP=ON`、`GGML_CUDA=OFF`、`GGML_HIP_GRAPHS=ON`、`GGML_HIP_NO_VMM=ON`。CUDA用のGPUデバイス指定は不要。計測用コンテナには `/dev/kfd` とMI50のrenderデバイスを渡す。バイナリは現在のHIPデバイスがgfx906であることを検査する。

`ggml_bin` にビルドした `libggml-hip.so` と `libggml-base.so` のあるディレクトリ、`model_path` にコンテナ内のGGUFパスを指定する。

```bash
/opt/rocm/bin/hipcc -O3 --offload-arch=gfx906 -std=c++17 -DGGML_USE_HIP \
  -Iggml/include -Iggml/src fork-docs/scripts/bench-hip-q4-k-repack.cu \
  -L"$ggml_bin" -Wl,-rpath,"$ggml_bin" -Wl,-rpath-link,/opt/rocm/lib \
  -lggml-hip -lggml-base -o /tmp/bench-hip-q4-k-repack
LD_LIBRARY_PATH="$ggml_bin:/opt/rocm/lib" /tmp/bench-hip-q4-k-repack \
  "$model_path" blk.6.ffn_gate.weight 500
```

終了コード0は全方式の出力が一致したことを示す。ログはGit管理外に保存する。

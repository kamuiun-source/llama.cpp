# ROCmプリフィルの公開実装調査

対象は統合版 `ae0f4e639`、RTX 4070 Ti＋MI50、Qwen3.8 Flash Next UD-IQ3_XXS、非同期プリフィル幅2,048、単一バンク固定MTP 3幅。8,173入力の2,048→3,072幅では、Expertアップロード47.26→38.67 GB、計算チャンク10,653→10,503、プリフィル23.239→22.827秒。数値は各1回で、転送の削減量から露出待ちの長さは判定できない。[8K実測](../../rocm/11-prefill-width.md#約8k入力での2048幅と3072幅2026-11-29) · [2,048幅のログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-29/rocm-prefill-8k-width-20261129/retry-after-marker/capacity-2048/server.log:691)

## 現行経路

- Router IDをホストでExpertごとに集めて、常駐分を計算し、未常駐分は10枠ずつ交互に転送する。各グループを最大512 **Expertレーン**に分ける。外側の2,048は入力トークン数で、固定MTP 3幅と内側の512レーン上限は独立している。
- `compact_chunk()` はチャンクごとにggmlの小グラフを作成する。入力行を集め、`MUL_MAT_ID`、SwiGLU、down、`SET_ROWS` を実行する。実行後は両分岐でMI50ストリームを同期する。ワークスペースのGPUバッファは再利用済み。Q8_1への変換とExpert別タイル表もMMQ側にある。
- 既存のMMQには、1トークンを複数Expertへ渡すときに一度だけ量子化する分岐がある。compact prefillは事前にF32の入力をExpertレーン単位で集め、`mm_ids` の各行を1 Expertにするため、このMMQ内の入力共有条件は満たさない。再利用するなら、元のトークン行と各レーンをつなぐ対応表を用い、広幅MMQと同じQ8_1配置・丸めを維持する。
- 一般のMMQ gate/up＋GLU融合にはNVIDIAのMMAに依存する条件がある。MI50の広幅SwiGLUやdown量子化の短縮は、固定3幅で採用した融合とは別に評価する。[compact経路](../../../src/llama-moe-cache.cpp#L1867) · [同期](../../../ggml/src/ggml-backend.cpp#L805) · [MMQの量子化](../../../ggml/src/ggml-cuda/mmq.cu#L330) · [MMQ融合の対応条件](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L2462)

## 公開実装との対応

| 公開実装 | この構成での試作候補 |
| --- | --- |
| [vLLMのExpert別タイル表](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)・[Castagna Veloceのgfx906 Grouped GEMM](https://github.com/benpeterson40/castagna-veloce) | 既存のExpertグループ化とGPUタイル表を活かし、内側の512レーン上限だけを比較する。常駐分または同一転送バンクの中でまとめ、グラフ生成・入力設定・同期待ちの回数を減らす。HIP Graphで再利用する場合は、形状と参照バッファの寿命を固定できるところに限る。[AMDのHIP Graph仕様](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/how-to/hip_runtime_api/hipgraph.html) |
| [CastagnaのGrouped GEMM](https://github.com/benpeterson40/castagna-veloce)・[Furnaceのgfx906再配置とGrouped GEMM](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/gfx906-perf/README.md) | Castagnaのローカルソース `3483d46` の `mmq.cu` では、gfx906でK=2,560のgate/upとK=640のdownでタイル幅の選び方を変えている。現行のMMQはExpert平均で選ぶ。内部512レーンで実際に実行される量子型と行数分布を採取し、down側のタイルだけA/Bする。Furnaceは16トークンタイルも参考になるが、重みの再配置と形式の適格条件を確認する。 |
| [Strata gfx906のIQ4_NL down単独repack](https://github.com/rpcribari/Strata/commit/43ff98c)・[IQ3_XXS gate/up repack](https://github.com/rpcribari/Strata/commit/e4f4027) | 別の量子型のgate/upを維持したままIQ4_NL downだけ差し替える公開例がある。IQ3_XXSも候補。IQ2_Sは公開試作でも配置変換の費用がGEMM短縮に近く、丸め差がある。MI50に同じExpertを二重常駐させず、まず一時領域だけで同じ活性・重み・IDを使ったGEMMと配置変換の合算を測る。[公開性能ブランチの検証条件](https://github.com/Niko1221/Strata/pull/5361) |
| [FreeTokenの層先行転送](https://github.com/FlashML-org/FreeToken/blob/main/docs/performance/prefill.md)・[MoE-CORE](https://arxiv.org/abs/2610.01950) | 層まるごとの二重バッファは本構成のMI50最小空き約720 MiBと釣り合いにくい。現行では最初のcoldグループをhot計算の後に転送する。既存のスクラッチで、その層が読むスロットと重ならない枠があれば、最初の転送をhot計算の裏に置く候補がある。空き枠、書き戻し、完了イベントの順序を維持し、対象率を先に計測する。 |
| [FreeTokenの疎Attention中間コピー削減](https://github.com/FlashML-org/FreeToken/pull/795) | GLMのDSAでバッファの寿命を短くした例。QwenのQSAに同じ修正を当てる前に、RTXで8KのQSA/indexer、Attention、GDN、HCの計算・作業領域を別々に測る。RTX側が大きい場合の参照先。 |

## 計測から試作へ進む条件

2,048幅・同じ8K入力で、MI50の `compact_chunk()` の回数とレーン数、グラフ生成・入力コピー発行・同期待ちのCPU時間、gate/up・SwiGLU・downのGPU時間を採る。同じ時刻軸でExpert H2DとRTX側のQSA・GDN等の実行を確認する。コピー実時間と計算に隠れない待ちを区別する。最初に既存バンク内の512→768／1,024レーンを試したときのチャンク数を、保存されたルーティングで推定する。固定費が大きくチャンク数も減る場合はそこを優先し、downが支配的ならタイルまたはrepackを先に比較する。実測のない削減幅は見積もらない。

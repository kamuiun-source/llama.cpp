# ROCm固定3幅の最新計測サマリ

更新日 2026-11-29。RTX 4070 Ti＋MI50、Qwen3.8 Flash Next UD-IQ3_XXS、固定3幅、単一バンク、直接DMA、CPU Expert自動配分ON。採用済みの次層先読み・非同期プリフィル・非同期昇格・Shared Expert先行発行を有効にした固定5問。HC down Split-KはOFF。

## 通常実行

### 約8K入力のHIPプリフィル幅比較

同じ8,173トークンを2,048幅と3,072幅で各1回処理。広幅分割4→3、プリフィル23.239→22.827秒（351.69→358.04 tok/s）、MI50の最小空き720→507 MiB。リクエスト中のスワップアウトは両方0。[分割・転送量・資源](11-prefill-width.md#約8k入力での2048幅と3072幅2026-11-29)

### HIPプリフィル幅3,072の試作

試作 `a04d282cc` で固定5問と同じ入力長4件を完走。4,081入力は2,048幅357.90→3,072幅355.04 tok/s。MI50最小空き718→508 MiB、ホストのスワップアウトはいずれも0。固定5問は全1,217生成IDとMTP採用663/1,098が一致した。[3,072幅の比較](11-prefill-width.md#3072幅と2048幅の比較2026-11-29)

### HIPプリフィル幅1,024・2,048の試作

試作 `6529ec214` で幅ごとに独立起動し、固定5問と前回の入力長別4件を完走。4,081入力のプリフィルは512の参照284.39、1,024で328.31、2,048で357.90 tok/s。固定5問の生成は59.44／60.13 tok/sで全1,217 ID一致。1,024／2,048のMI50最小空きは922／718 MiB、スワップアウト0。[条件・速度・資源](11-prefill-width.md#実モデル比較2026-11-29)

### 統合版の負荷別ベンチマーク（2026-11-29）

統合版 `0cf44ff8e` をビルドし、RTX 4070 Ti＋MI50で通常採用設定、固定MTP 3幅・2候補、Q8_0ドラフト、コンテキスト6,144、1スロットで測定した。事前ウォームアップ、GPUプロファイラーなし。独立試行間でKVを消去し、5ターン対話内ではKVを再利用した。合算速度は処理トークン数の総計を処理時間の総計で割った。

| パターン | 試行 | プリフィル tok/s | デコード tok/s |
| --- | ---: | ---: | ---: |
| 5ターン対話 | 3セット合算 | 129.09 | 60.73 |
| 第4問・Pythonコード | 3応答合算 | 151.24 | 70.34 |
| 512トークン連続生成 | 3試行合算 | 122.57 | 63.04 |
| 実入力485トークン | 1試行 | 234.76 | 66.37 |
| 実入力981トークン | 1試行 | 270.48 | 66.35 |
| 実入力2,035トークン | 1試行 | 281.54 | 63.93 |
| 実入力4,081トークン | 1試行 | 284.39 | 67.57 |

対話は15応答すべてEOSで完了。MTP採用数は2,073/3,306（62.7%）。連続生成はEOSを無視せず、各試行が上限512に到達した。入力長別は各試行128トークン生成。モデル起動後のホスト採取では、VRAMピークはRTX 8.14 GiB・MI50 30.98 GiB。RAM使用の目安（`MemTotal - MemAvailable`）は最大27.48 GiB、スワップアウト増分0。ビルド、計測スクリプト、サーバーの終了コードは0。[計測ログと設定](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-29/rocm-benchmark-infographic-20261129) · [画像と集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-29/rocm-benchmark-cards-20261129)


### LRU採用後の統合版でONを3回・OFFを1回

統合ビルド `c6fb78eb4` の固定3幅・4K・上限512で、自然生成の5問を同一サーバーのON→OFF→ON→ONで実行。ONは61.95／61.44／63.56 tok/s、合算62.30、OFFは60.68 tok/s。本体検証はON合算31.292、OFF 31.220 ms/回。後半ONの2回に限ると31.137 ms/回で、通常H2DはOFFより約14%少ない7.13 MB/検証。MTP採用率と生成テキストに差がある。全20回答EOS、スワップアウト0。[実行順・通常H2D・出力](../research/expert/rocm-mtp3-scratch-lru.md#採用後の統合版でonを3回offを1回)

### D4採用後の統合版で固定5問を1回

統合ブランチ `9ba70d3cf` を増分ビルドし、通常の採用設定・固定3幅・4K・生成上限512・会話内KV再利用で1回実行した。8トークンのウォームアップ後にスロットを消去。GPUプロファイラーなし。ビルドとサーバーの終了コードは0。

| 問 | 新規プリフィルトークン | 生成 tok/s | D4発動 |
| --- | ---: | ---: | --- |
| 1 | 63 | 52.03 | なし |
| 2 | 79 | 57.44 | なし |
| 3 | 67 | 60.40 | なし |
| 4 | 135 | 64.92 | なし |
| 5 | 94 | 69.48 | なし |

生成は合算60.45 tok/s（1,215トークン / 20.099秒）、プリフィルは115.00 tok/s、MTP採用686/1,054。全5問がEOSで終了。第4問のPythonコードは60.00 ms、27.00 ms、55.00%を算出する。第3問には冒頭の「2段階」と本文の3作業の不一致があり、ほかの回答は概ね設問に沿った。

D4の環境変数は `1`。採用設定の非同期広幅プリフィルが有効で、今回の5問では狭幅用のD4経路に入らなかった。広幅の転送・計算とD4の発動ログ0件を確認した。D4が動く条件での速度は[狭幅のON/OFF比較](../research/benchmark/rocm-live-output-flags-20261127.md#固定5問でのd4速度比較)を参照。[今回の設定・全回答・生ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-iq-mmvq-d4-wide-adopted-20261127/session-batch-01)

### 比較用ブランチで第4問のフラグを起動中に切り替え

`codex/rocm-live-output-flags` の `a85324332` で通常のモデル配置を共通にし、固定3幅の同じサーバーで第4問を19条件回した。すべて同じ146生成IDでEOS。各回のMTP採用は97/98、Pythonコードが計算する値は60.00 ms、27.00 ms、55.00%。開始・終了の全OFFは42.35・62.66 tok/s。採用設定での固定5問は下記の測定を参照。[切り替え方法・19条件の比較](../research/benchmark/rocm-live-output-flags-20261127.md)

### Strataと次層Router読み戻しの統合後に5問を2回

`codex/rocm-integrated-test` の `c3c0f3c7f` ビルドでIQ2_S・IQ3_XXS Strataと次層Routerのピン留め読み戻し＋完了待ち後回しをONにした。スロット表圧縮、先読みD2D省略、CPUゼロ枠内積省略は試作ブランチでOFFの条件に相当する。固定3幅、4K、生成上限512、会話内KV再利用、GPUプロファイラーなし。同じサーバー内で各回に8トークンのウォームアップを行い、スロット消去後に固定5問を実行した。

| 指標 | 1回目 | 2回目 | 2回合算 |
| --- | ---: | ---: | ---: |
| 新規プロンプト処理 tok/s | 117.95 | 140.52 | 128.25 |
| 生成 tok/s | 60.93 | 62.96 | 61.97 |
| 生成トークン | 1,215 | 1,307 | 2,522 |
| 本体検証 ms/回 | 32.326 | 31.412 | 31.854 |
| MTP採用 / 提案 | 686 / 1,054 | 741 / 1,128 | 1,427 / 2,182 |

第1〜5問の生成は1回目52.45、57.65、60.65、66.65、69.53 tok/s。2回目は59.26、60.41、64.91、68.57、62.06 tok/s。全10応答がEOSで完了し、応答中のスワップアウト0。元ブランチ `codex/rocm-iq3-strata-reuse` で採用3項目ONかつゼロ枠内積省略OFFの同じ会話位置と照合すると、出力本文・生成ID・MTP採用数が一致した。元ブランチの同条件は生成61.97 tok/s、本体検証31.827 ms/回で、今回と同水準だった。

両回とも日本語は自然で、Wi-Fiの説明・切り分け・改善計画・4項目の家族向け要約は質問に沿っていた。1回目の第3問は冒頭の「2段階」に対して本文は3作業だった。第4問のPythonコードは両回とも正しく60.00 ms、27.00 ms、55.00%を計算した。2回目の説明文だけが52.00 ms、27.00 ms、48.08%と誤り、元ブランチの同条件にも同じ誤りがあった。[計測と全回答](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-integrated-adopted-three-on-repeat-20261127/session-batch-01) · [速度集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-integrated-adopted-three-on-repeat-20261127/integrated-repeat-summary.json)

### 同梱llama.cppで第4問だけ回答

Perplexity試験と同じ `mxxm/llama-cpp-gfx906:rocm-727` 同梱版（`b94959a64`）で、同じQwen3.8 Flash Next UD-IQ3_XXSをMI50＋CPUの自動配置、MTPなし、温度0、seed 1234で実行した。固定5問の第4問だけを会話テンプレート付きの新規会話として1回入力し、146トークンでEOS、サーバー終了コード0。返答はPythonコードのみ。実行結果は60.00 ms、27.00 ms、55.00%で、数値を述べる説明文は付かなかった。統合版の5問を通した試行とは会話履歴と実行構成が異なるため、この1回から説明文の数値誤りの原因は判断しない。[返答全文](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-stock-q4-single-turn-20261127/response.txt) · [実行設定](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-stock-q4-single-turn-20261127/settings.json)

### フォーク版の固定Expert配置で第4問だけ回答

同じ第4問を統合版 `c3c0f3c7f` で新規会話として1回実行した。従来の配置プロファイルで通常層をRTX、各層の常駐Expert 300件をMI50、残りの原本をRAMに置く。動的昇格、直接tuple DMA、先読み、Strata、MTPなどの任意の高速化は外し、MI50のQSA用FP32互換設定を維持した。最初の `-b 1 -ub 1` はサーバーの起動時検査が2トークンを要求するため、推論前に終了した。論理バッチ512・マイクロバッチ1で起動し直し、リクエストは1回だけ実行した。

同梱版と会話テンプレート適用後の入力、146生成ID、回答本文がすべて一致した。両版ともPythonコードのみを返し、出力値は60.00 ms、27.00 ms、55.00%。フォーク版はEOSで完了し、サーバー終了コード0。第4問単独の結果で、会話を続けた場合の挙動はこの試験では比較していない。[返答全文](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-fork-q4-static-placement-retry-20261127/response.txt) · [実行設定](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-fork-q4-static-placement-retry-20261127/settings.json)

### Strataと次層Router読み戻し取り込み前の測定

`codex/rocm-integrated-test` の `7e9dbd296` を増分ビルドし、固定3幅、4K、生成上限512、会話KV再利用で5問を1回計測した。catch-up統合、CPU Expert、IQ3_XXS LDS先読み・4行を維持し、GPUプロファイラーなし。ビルド・サーバーとも終了コード0。全5問EOS、MTP採用759/1,164、応答中スワップアウト0。[今回の実測](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-sweep-20261126/session-batch-01) · [ビルドログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-sweep-20261126/build.log)

| 指標 | 実測 |
| --- | ---: |
| 新規プロンプト処理 | 153.60 tok/s（727トークン / 4.733秒） |
| 生成 | 59.37 tok/s（1,343トークン / 22.623秒） |
| 生成API時間 / 本体検証 | 38.871 ms（582回） |
| 本体検証 | 33.315 ms/回 |
| MTPドラフト | 4.801 ms/本体検証 |
| MTP catch-up | 0.634 ms/本体検証 |
| 本体検証内のExpert H2D完了待ち | 2.078 ms/本体検証 |

Expert H2D完了待ちは第1〜5問で3.323 / 0.943 / 0.725 / 5.929 / 0.996 ms/検証。第1・4問の205検証で全待ち時間の約72%を占める。GPU活動の内訳は下の採用設定トレースを参照する。通常実行の本体検証時間とトレース内訳は別実行。

前回の統合版 `405a676d6` は58.61 tok/s、本体33.432 ms/回、MTP 714/1,114（64.09%）。今回までに実行ソースの差分はなく、全5問の生成IDと本文は異なる。IQ3重み共有試作のOFF（`c3a0b930e`）は56.67 tok/s、本体33.240 ms/回、MTP 643/1,072（59.98%）。今回との本体時間差は0.075 ms/回で、1検証あたりの生成は2.31対2.21トークン。各1回のため出力・採用率の差を各実装に帰属できない。[前回の統合版](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-mtp3-catchup-adopted-20261126/session-batch-01) · [試作OFF](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-iq3-route-plan-off-catchup-on-20261126/session-batch-01)

### 同じ統合ビルドの再実行

同じ実行ファイルとCUDA・HIP・llama/serverライブラリのハッシュを確認し、再ビルドせずコンテナとサーバーを新規起動した。サーバー引数と5問の入力、温度0、seed 1234、8トークンのウォームアップとスロット消去を揃えた。ウォームアップの8 IDと本文は全一致。第1問では15トークンが一致し、16トークン目が `106806` から `159212` に変わった。第2問以降は異なる対話履歴を引き継ぎ、全5問の生成IDと本文が異なった。ログに両実行の該当logitがないため、ここで確認できたのは実行間の出力差まで。

| 指標 | 初回 | 同一ビルド再実行 |
| --- | ---: | ---: |
| 生成 tok/s | 59.37 | 57.74 |
| 生成トークン | 1,343 | 1,264 |
| 本体検証 ms/回 | 33.315（582回） | 33.178（562回） |
| MTP採用 / 提案 | 759/1,164（65.21%） | 699/1,124（62.19%） |

両回とも5問すべてEOS、サーバー終了コード0、応答区間のスワップアウト0。[再実行ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-sweep-repeat-20261126/session-batch-01)

### 同じ統合ビルドでcatch-up統合をOFF

上の2回と同じバイナリ・ライブラリと採用設定で、`CATCHUP_FIRST_DRAFT=off` だけを変更して5問を1回測った。固定3幅、4K、上限512、温度0、seed 1234、同じウォームアップ。ログでOFFの反映とCPU Expert ONを確認した。

| 指標 | ON初回 | ON再実行 | OFF |
| --- | ---: | ---: | ---: |
| 生成 tok/s | 59.37 | 57.74 | 56.15 |
| 本体検証 ms/回 | 33.315 | 33.178 | 33.129 |
| ドラフト＋catch-up ms/検証 | 5.435 | 5.444 | 6.049 |
| MTP採用 / 提案 | 759/1,164（65.21%） | 699/1,124（62.19%） | 720/1,158（62.18%） |

OFFのドラフトは4.379 ms/検証、catch-upは1.670 ms/検証。生成は1,302トークン、5問ともEOS、応答中スワップアウト0、サーバー終了コード0。ウォームアップの8 IDは両ONと一致。第1問ではON初回と69トークン、ON再実行と15トークンが一致した。16トークン目はOFFとON初回が `106806`、ON再実行が `159212`。[OFF実行ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-catchup-off-20261126/session-batch-01)

同じバイナリ・ライブラリ、同じOFF設定で最初の2問を新規サーバーから再実行した。ウォームアップの8 IDと本文は一致。第1問は初回265トークン、再実行248トークンで、16トークン目はON同士の比較と同じく `106806` から `159212` に分岐した。第2問も本文と生成IDが異なり、異なる第1問の回答を履歴に含む。両問ともEOS、サーバー終了コード0。catch-up統合OFFでも出力が変わることを確認した。発生源を示すlogitの計測は未実施。[OFFの2問再実行ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-catchup-off-2q-20261126/session-batch-01)

### CPU Expert統合時の通常実行

実行コードは統合版 `c5e6ac912`。GPUプロファイラーなし。5問完走、スワップアウト0、MTP採用352/560。

| 指標 | 実測 |
| --- | ---: |
| 新規プロンプト処理 | 118.43 tok/s（444トークン / 3.749秒） |
| 生成 | 53.54 tok/s（640トークン / 11.954秒） |
| 本体検証 | 35.823 ms/回（282回） |
| MTPドラフト | 4.243 ms/本体検証 |
| MTP catch-up | 2.102 ms/本体検証 |
| 単位置デコード | 0.169 ms/本体検証（5問で1回） |

通常の本体検証に含まれるExpert H2D完了待ちは3.067 ms/検証（Expertコールバックの計時）。MI50→RTXの転送元待ちは9.057 ms/検証で、MI50の先行計算を待つ時間を含む。CPU Expertの合流待ちはウォームアップ込みで平均0.240 ms/検証。これらは本体検証の内訳。タイマーの計時境界が異なるため、表の各行の合計とAPIの生成時間には差がある。

## RTX・MI50・転送の同時トレース

### D4採用後の統合版で検証を詳細計測

実行ソース `9ba70d3cf`、統合HEAD `8058d57c8`。単一バンク、採用設定、固定3幅、4K、同じ5問と会話内KV再利用。Nsight SystemsのCUDA Graph単位トレース、rocprofv3のHIPカーネル・コピー・API、スケジューラの `GGML_SCHED_HIP_VERIFY_STAGE_TRACE` を同一時計に合わせた。サーバー起動の生成上限は512、計測ランナーが各リクエストで128を指定したため、全問128トークンで上限終了。ウォームアップ・集計用の要求を除いた実3位置270検証を集計した。生成53.79 tok/s、MTP採用360/543、応答中のホストのスワップアウト0。通常速度の基準は上のプロファイラーなし60.45 tok/s。

| 本体検証の活動（重複なし） | ms/検証 |
| --- | ---: |
| RTXのみ | 13.063 |
| MI50のみ | 8.525 |
| 両GPUの計算 | 2.583 |
| コピーのみ（mapped activation blitを含む） | 5.878 |
| 両GPU・コピーともに非活動 | 6.885 |
| **本体検証の壁時計** | **36.934** |

CPU側の記録と照合すると、非活動6.885 msの主な内訳は、重み以外の受け渡し2.516（同期API 1.294）、グラフ投入1.687、Expert重み準備1.650（同期API 0.958）、投入前コールバック0.548 ms/検証。CUDA GraphのGPU実行区間は本体12.757、Shared Expert 1.183、次層Router 1.342 ms/検証。RTX本体の `cudaGraphLaunch` は中央値12.17 µs、GPUとDMAの非活動に重なった時間は0.523 ms/検証。グラフ実行区間の各値は活動表に加算しない。

MI50の主要カーネルは、Strata経路を含むIQ2_S gate/up＋SwiGLUが3.625、IQ4_NL非融合のRouted Expert投影が3.520、IQ3_XXS gate/up＋SwiGLUが2.504、Q8_1量子化が0.451 ms/検証。コピーのみの時間は第4問で12.359、第1問で7.455、他3問は3.331〜4.100 ms/検証。コールバック計時のExpert H2D完了待ちは全問合算3.322、第4問9.317、第1問4.804、他3問は0.963〜1.484 ms/検証。コールバック値には他区間との重なりがある。スケジューラの区間からExpert重みと重み以外の処理を識別した。通常Expertと先読みExpertのDMAはコピー時間を個別に帰属していない。

最初の起動はモード環境変数の照合で計測前に停止。修正後の5問は全応答とトレースを出力しランナーは成功。計測終了後、エクスポート済みのプロファイラーの残留プロセスを終了したためワーカー終了コードは137。[生ログと集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-integrated-d4-full-adopted-trace-20261127-retry)

補助計測はNsightのCUDA Graphノード単位と `GGML_CUDA_MMVQ_TRACE=1` を使い、ROCm側のプロファイラーを外した。ランナーのリクエスト上限を512に修正し、全5問がEOS、終了コード0。各回答と生成IDは60.45 tok/sの通常実行と一致し、補助計測では54.32 tok/s。ウォームアップを除いた実3位置527検証でRTXの対象MMVQ 261,919回を重み名に照合し、未照合0。RTXのMMVQは合計9.307 ms/検証で、Q6_K 6.683、Q8_0 2.625。主なQ6_K投影はQKV 1.758、語彙出力1.121、attention gate 1.043、SSM出力1.031 ms/検証。補助計測の投影時間は上の同時トレース表に加算しない。[補助トレースと投影別集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-integrated-d4-rtx-node-512-20261127)

以後の固定5問ランナーは `LLAMA_BENCH_N_PREDICT` の未設定時に512を送る。短い計測だけ明示値で上書きする。ウォームアップと集計ログ排出用の要求は従来の短い上限を維持する。[固定5問の実行ルール](../research/dialogue-benchmark-prompts.md#実行ルール)

### CPU Expert統合時のグラフ単位トレース

通常実行と同じ採用設定で別実行。Nsight SystemsのCUDA Graph単位トレースとrocprofv3を照合した実3位置275検証。トレースありの生成は50.21 tok/s、MTP採用354/553。RTX側のCUDA Graphは全体の実行区間で集計し、個別ノードの演算時間には分解していない。

| 本体検証中の活動（重複なし） | ms/検証 |
| --- | ---: |
| RTXのみ活動 | 13.053 |
| MI50のみ活動 | 10.232 |
| 両GPUが同時に活動 | 2.586 |
| コピーのみ活動 | 5.659 |
| 両GPU・コピーともに非活動 | 6.730 |
| **本体検証の壁時計** | **38.259** |

GPU活動の各行では、コピーが同時進行している場合がある。コピーのみのうち、観測したExpert tupleのH2Dは4.285 ms、D2Hは0.067 ms/検証。非活動6.730 msのうち、ホスト側の重み以外の受け渡し2.536 ms、Expert重み準備2.274 ms、グラフ投入1.379 msと区間が重なった。RTX本体の `cudaGraphLaunch` に重なる非活動は0.268 ms/検証。ノード単位の旧計測で出た3.167 msは主にプロファイラー負荷だった。

| MI50の主なカーネル群 | ms/検証 |
| --- | ---: |
| IQ2_S gate/up＋SwiGLU | 4.415 |
| IQ4_NL down | 3.763 |
| IQ3_XXS gate/up＋SwiGLU | 2.704 |
| Q8_1量子化 | 0.459 |

MI50のカーネル表は同時トレースの部分集計。GPU活動の表に加算しない。採用設定でのRTXの型別時間は、今回のグラフ単位トレースでは未計測。

## 同じGGUFによるPerplexityの短い比較

Qwen3.8 Flash Next UD-IQ3_XXSの同じGGUFとリポジトリ標準のWikiText-2 testを使用。コンテキスト・論理バッチ・マイクロバッチ512、先頭2区間、KVはF16、Flash AttentionとMTPはOFF。評価テキストのSHA-256は `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`。両条件とも終了コード0。

| 実行条件 | PPL |
| --- | ---: |
| `mxxm/llama-cpp-gfx906:rocm-727` 同梱ライブラリ（`b94959a64`、MI50＋CPU、自動配置） | 2.7831 ± 0.22903 |
| 現行のROCm統合版（RTX＋MI50、通常のExpert配置、HIPプリフィルと対応するRTX融合を指定） | 2.7650 ± 0.22942 |

比較元は同梱の `libllama-perplexity-impl.so` を最小のランチャーから呼んだ。現行版は同じ実行ソースの `d78d0ff09` で `llama-perplexity` をビルドし、MTP専用の直接tuple DMAなどは外した。現行版の最小設定でも表示精度で同じ2.7650だった。差は約0.65%で、2区間の予備比較とGPU配置の違いから品質の優劣は判断しない。固定3幅のMTP採用率やデコード単体の速度は別の計測で確認する。[比較元ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-perplexity-20261126/pilot-baseline/run.log) · [統合版ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-perplexity-20261126/pilot-current-hybrid-no-mtp-tuple/run.log)

### 通常の採用設定と固定3幅でのPerplexity

同じ統合版バイナリを `llama-server` で起動し、固定3幅・2候補、catch-up統合、CPU Expert自動配分、直接tuple DMA、次層先読みを有効にした。WikiText-2の上と同じ512トークン×2区間を、各257トークンの履歴と255トークンの正解列に分けた。トークンID指定の文法で正解列を通し、文法とサンプラーの適用前に本体が返す全語彙での確率から平均負対数尤度を計算した。生成IDと確率のIDの両方が正解と510/510一致し、各区間で固定3位置の本体検証を確認。PPLは **2.8780 ± 0.24514**。各区間は1.9510と4.2454で、サーバー終了コード0。

コンテキスト512の初回は、末尾が1トークン切れたため除外。再実行ではサーバーのコンテキスト上限だけ1024とした。従来の `llama-perplexity` と比べ、今回の実行はFlash Attention自動選択で有効、マイクロバッチ2、確率取得用にホストサンプリングを使用した。同じトークンを採点した短い比較であり、2.7650との差から固定3幅だけの影響や品質差は判断しない。[固定3幅の実行結果](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-perplexity-mtp3-ctx1024-20261126/api/summary.json) · [サーバーログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-perplexity-mtp3-ctx1024-20261126/api/server.log)

## 最新の比較試作

- **未統合。MI50の27B Q4_K dense投影。** `codex/rocm-27b-dense` で実モデルのgate重み1枚、1入力行を計測。既存HIP MMVQ 110.436 µs、元の重みで1 wave 102.334 µs、再配置＋1 wave 92.028 µs。出力17,408要素は全方式でビット一致。再配置＋1 waveは常駐重みが2.78%増える。 [構成と結果](../research/kernels/gfx906-q4k-dense-repack.md)
  同じブランチで実モデルのFFN down 28個に試験導入。MI50単体・同じサーバー・MTPなしで、短文の生成23.68→23.72 tok/s、約2K入力の生成22.25→22.46 tok/s、プリフィル118.81→120.20／211.46→213.43 tok/s。各2回、出力本文一致。元の配置を残すため補助データが約1.34 GiB増える。既定OFF。 [実モデルON/OFF](../research/kernels/gfx906-q4k-dense-repack.md#実モデルのonoff)
  gate/up＋SwiGLU融合も別フラグで試作。Q4_K同士の3/64層に適用、補助データ約295 MiB。単体の融合処理は221.965→172.261 µs（量子化込み、出力ビット一致）。実モデル・down OFFで生成23.69→23.98／22.11→22.41 tok/s、プリフィル119.13→121.10／212.99→214.83 tok/s。各2回で本文一致。既定OFF。 [gate/up実測](../research/kernels/gfx906-q4k-dense-repack.md#gateupの実モデルonoff)
  Q5_K同士の18/64層にも拡張。融合単体は250.201→209.145 µs（量子化込み、ビット一致）。Q4_Kなしの実モデルでは生成24.42→24.82／22.67→23.25 tok/s、プリフィル118.62→115.21／224.26→223.05 tok/s。各2回で本文一致。補助データ約2.10 GiB、既定OFF。 [Q5_K実測](../research/kernels/gfx906-q4k-dense-repack.md#q5_kの実モデルonoff)
  IQ4_XS同士の16/64層にも拡張。融合単体は201.550→175.677 µs（量子化込み、ビット一致）。Q4_K・Q5_Kなしの実モデルでは生成24.40→24.52／22.55→22.95 tok/s、プリフィル118.95→121.49／222.45→221.83 tok/s。各2回で本文一致。補助データ約1.41 GiB、既定OFF。 [IQ4_XS実測](../research/kernels/gfx906-q4k-dense-repack.md#iq4_xsの実モデルonoff)
  3量子型を同時にON、down OFFで、短文と約2Kを各条件3回。生成24.39→24.83／22.57→23.02 tok/s、プリフィル119.45→119.87／219.67→219.56 tok/s。12応答の本文は入力ごとに一致。37組の補助データ3.80 GiB、ロード後の実測15.99→19.82 GiB、ピーク19.89 GiB。 [3量子型の併用](../research/kernels/gfx906-q4k-dense-repack.md#3量子型のgateup融合を併用)

- **MI50単体の27Bエンジン比較。** 風量調整後に同じGGUF、MTPなしで短文・約2Kを各3回。生成は現行フォーク（gate/up 3量子型ON、down OFF）25.41／24.98、Castagna 27.75／27.27、Furnace 31.27／30.62 tok/s。プリフィルはCastagnaが207.76／349.76 tok/sで最速。6応答ずつ完走。 [設定と温度・VRAM実測](../research/furnace/27b-benchmarks.md#風量調整後の再計測)

- **Furnaceの27BをMI50単体でMTP候補1〜7個比較。** 同一ビルド・同じ短文と約2K、各3回。生成は短文で候補1が37.11、約2Kで候補2が38.56 tok/sと各最速（MTPなし31.27／30.62）。候補2→3は本文が一致したままドラフト5.36→8.05 ms/検証。固定6・7個目の採用0回。4個以上は自動調整を切って比較し、全42応答が自然終了。27Bの通常起動は候補2個（本体検証3位置）を採用。 [MTP幅別の計測結果](../research/furnace/27b-benchmarks.md#furnaceでmtpの候補数を比較)

- **Furnaceの27Bへの追加移植。** ローカル `codex/furnace-mi50-27b-port` の同一サーバーでMTP候補2個・短文と約2Kを各3回。生成は両方OFF 34.65／38.23、候補間の隠れ状態D2D 34.56／38.14、投影＋残差加算 34.39／37.94 tok/s。全18応答の本文とMTP採用数498 / 996が一致。両試作は既定OFF。既存のQ8_0再配置ONも短文35.05／約2K 38.13 tok/sで、追加採用なし。 [設定と比較](../research/furnace/27b-benchmarks.md#furnaceへの追加移植)

- **Furnaceの27B・MI50単体、MTP候補2個の追加3試作。** 短文／約2Kの生成中央値はQ5_Kの3位置融合34.39→34.59／38.16→38.47、catch-up統合34.80→33.45／38.32→34.26、候補2個のGPUグラフ34.59→34.66／38.14→38.15 tok/s。各条件3回、出力本文が一致。3試作は既定OFF。コードと詳細メモはFurnaceのローカルcloneに保存。 [Furnace側の計測資料](/home/t-saka/Documents/Codex/furnace/source/fork-docs/27b-benchmarks.md#furnaceでの3件の追加試作)

- **資料のみ統合。公開順位301〜310位のRTX追加常駐。** 試作は `codex/rocm-rtx-ranked-experts`（記録元 `ccfdf6d4f`）。先行投入ONで常駐OFF/ONを各3回。通常Expert H2Dは3.796→3.342 GB、本体30.334→30.451 ms/検証、生成64.450→64.234 tok/s。RTX空きVRAMは約1 GiB減。空の層の省略、集約融合、先行投入、レーン絞り込み、自然生成の計算20問の結果も記録。 [試作と計測メモ](../research/expert/rocm-mtp3-rtx-ranked-experts.md)

- **未統合。RTXに1層・2層分の全Expertを常駐。** 試作ブランチ名は `codex/rocm-rtx-expert-layer`（最終 `437ff74cc`）。固定3幅の実測で、現行配置から層0だけを移すと本体31.455→31.086 ms/検証。層2を追加した同一ビルド比較では31.320→31.247 ms/検証、RTX空きVRAMは2,801→1,841 MiB。試作コードは未統合。[選定根拠と計測メモ](../research/expert/rocm-mtp3-rtx-expert-layer.md)

- **未統合。共有RAM入力の直接Q8_1量子化。** 試作ブランチ `codex/rocm-mapped-input-q8`（記録元 `7957a7453`）。固定3幅のリプレイ後半はON平均30.399、OFF 30.277 ms/検証で短縮を確認できなかった。16 BロードとRTX先行量子化も見送り。比較条件、ビット一致、単体計測、Astraによるログ再分析を記録した。[計測メモ](../research/transfers/rocm-mtp3-mapped-input-q8.md)

- **仮置き枠LRUを同一履歴・候補で比較。** `0f6e96d1b` の固定3幅・4K・上限512でOFF→ON→ON→OFF。各回527検証・MTP採用686/1,054・生成1,215 ID一致。通常H2D 8,129→3,767件、16.41→7.49 GB、本体31.621→30.290 ms/検証、生成62.04→64.75 tok/s。後半の組もONが0.486 ms/検証短い。全20応答EOS、ホストのスワップアウト0。この比較を経て統合版の既定ONに採用。[固定候補比較](../research/expert/rocm-mtp3-scratch-lru.md#5問の履歴とmtp候補を固定した比較)

- **仮置き枠が満杯のときだけLRU。** 試作 `14b35bc29` を固定3幅・4K・上限512でOFF→ON→ON→OFF。通常H2Dは8,469→3,985件、17.08→7.90 GB。検証あたりも7.40→3.62件。本体31.76→31.49 ms/検証、生成59.45→62.84 tok/s、MTP採用60.53→65.61%。自然生成のため候補・生成IDとExpert常駐状態の差を含む。20回答EOS、スワップアウト0。試作時の既定はOFF。[実機比較](../research/expert/rocm-mtp3-scratch-lru.md#固定3幅上限512の実モデル比較)

`codex/rocm-iq3-strata-reuse` から、IQ3_XXS・IQ2_S Strataと次層Router読み戻しの3施策を採用した。ここでの比較値は試作ブランチで計測した。順位付きTop-10、スロット表圧縮、先読みD2D省略、CPU担当Expertのゼロ枠内積省略のフラグ・条件・数値は、[採用と見送りの一覧](10-decode-pipeline.md#strata再利用ブランチの採用と計測結果)を参照。

- **固定3幅のcatch-up＋第1候補の統合（通常起動ON）。** `codex/rocm-mtp3-catchup-first-draft` の `4336cdca7`。会話KV再利用、生成上限512、4K、device-pending有効の5問を同一サーバーでON/OFF各2回。生成57.55→60.20 tok/s（+4.6%）、ドラフト＋catch-up 6.03→5.20 ms/検証、MTP採用1,459/2,324→1,395/2,194。第5問は4回とも自然なEOSで、2K・上限128の試行で起きた43トークンの途中EOSは再現しなかった。以前の診断では両候補棄却後と第1候補だけ採用した場合のドラフトKV末尾を照合した。[手法・計測・出力](../research/mtp/mtp3-efficiency-20261125.md#固定3幅でのcatch-up統合の追加調査)
  統合後の採用設定で5問を1回再計測し、全5問合算58.61 tok/s、第2〜5問合算61.36 tok/s。ドラフト＋catch-upは5.43 ms/検証。全5問が自然に完結し、スワップアウト0。[統合後の確認](../research/mtp/mtp3-efficiency-20261125.md#統合後の通常起動確認)
- **MI50→RTXの戻りイベント（不採用、既定OFF）。** 試作ブランチ `codex/rocm-return-ready-event` の修正版 `332bb26fe`。詳細ログ付きでON・OFF各2回。Expert転送待ちが近かったOFF 2回とON 2回目では、戻り待ち8.922→8.859 ms/検証、イベント発行0.048 msを含めると8.907 ms。本体検証32.783→33.499 ms、生成60.15→57.09 tok/s。試作の計測結果は通常実行の基準値とは分けて記録する。[詳細計測](https://github.com/kamuiun-source/llama.cpp/blob/41f275d38/fork-docs/rocm/10-decode-pipeline.md#戻りイベントの詳細ログによるonoff各2回の再計測)

## 更新方法

- 計測が完了したらこのファイルを更新し、対象コミット、採用設定、入力、試行数、計測方法、出力・MTP・完走状況と計時境界を記録する。通常実行の基準値は同用途の新しい基準計測で更新し、試作のON/OFFとプロファイラー付き結果は対応する段に記録する。部分計測では測った項目だけ更新し、他の数値の出典を保持する。
- 通常実行とトレースの元ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-bottlenecks-20261126/` と `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-graph-granularity-20261126/`。試作の元ログは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-return-ready-detail-20261126/`。[通常実行と旧トレース](10-decode-pipeline.md#cpu-expert統合後の固定3幅の速度とボトルネック) · [採用設定のグラフ単位トレース](10-decode-pipeline.md#グラフ単位トレースの再計測)

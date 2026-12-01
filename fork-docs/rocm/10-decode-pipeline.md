# ROCm固定3幅のデコード全体の改善

`codex/rocm-single-bank-mtp3` の `ac5bb7770` を起点にする。RTX 4070 TiとMI50で、単一バンク・固定3位置、同じ8,192トークンの入力とMTP設定を使う。Expert転送隠蔽の試作を切り、各変更を個別に比較する。

| 順位 | 変更範囲 | 確認条件 |
| --- | --- | --- |
| 1. Shared Expertの並行化 | Routed ExpertのROCm側のグラフを発行した後、依存関係と上書きの安全性を確認したCUDA側Shared Expertを先に発行する。 | 固定3位置で先行発行が発動し、同じ生成結果を得る。CUDA側のShared ExpertとROCm側のRouted Expertの実行区間、および生成速度を確認する。 |
| 2. RTXとMI50間のホストステージング | 入力の一括転送と戻りの単独転送について、両ランタイムで使えるピン留め領域を比較する。Router IDのホスト参照を維持する。 | 両方向の発動、出力、転送バイト数、同期と生成速度を確認する。 |
| 3. 幅3のSSM畳み込みと履歴の融合 | CUDAの3位置向けに畳み込み・SiLUと履歴保存を融合する。巻き戻り位置から選ぶ履歴を既存経路と合わせる。 | 3位置の融合発動、候補棄却後の出力と巻き戻し、生成速度を確認する。 |
| 4. 固定3幅のdevice pending | 固定3幅で2候補を扱う装置側pending行を切り替えて試す。採用位置の選び直しとチェックポイント復元を維持する。 | 装置間コピーの発動、ホスト往復の件数、候補採用と巻き戻し後の出力、生成速度を確認する。 |

以前の同じ8K入力の再実行ではRTXとMI50の計算の重なりは0 msだった。MI50側でExpert重み以外のメモリコピーはD2Hが14.36 ms、H2Dが18.16 msで、GPU間のactivationのほか同じ方向の転送も含む。RTXの通常SSM畳み込みカーネルの合計は2.91 msで、履歴を作るコピーは別に実行される。MTPのpending行のホスト処理は計算と重ならなかった時間が1.91 msだった。これらの範囲の差を考慮して、GPU同士の並行化と受け渡しを先に試す。

## Shared Expertの先行発行

`GGML_SCHED_HIP_SHARED_OVERLAP=1`。固定3位置で、ROCm側のRouted Expertの出力を待たずにCUDA側Shared Expertの独立した部分を発行する。既存の依存関係、コピー先へのエイリアス、バッファ所有者の確認を通過した場合に使う。合流は従来のホスト経由の戻り転送を待つ。

OFF、ON、ON、OFFの順で、各試行の8K初回とキャッシュ再実行を取得。全8応答で128トークンのIDと生成テキストが一致し、MTPは各応答100提案中76採用。ONは各試行で4,500回のShared Expert先行発行を記録した。実行した3位置検証100回に対して1回あたり45層。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s、合算） | 33.01 | 33.87 |
| キャッシュ再実行の生成速度（tok/s、合算） | 41.66 | 42.64 |
| 初回のExpert転送完了待ち（ms / 応答、平均） | 399.43 | 410.36 |
| 再実行のExpert転送完了待ち（ms / 応答、平均） | 161.23 | 166.01 |

生成速度は初回+2.62%、再実行+2.36%。Expert重みの転送量は全試行一致した。生ログと集計は Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/shared-overlap/`。

別のキャッシュ再実行でNsight Systemsとrocprofv3を時刻合わせした。以前のOFFトレースではRTXとMI50の計算の重なりが0 ms、今回のONは64.64 ms。ONではスケジューラログにもROCmのRouted Expert直後のCUDA Shared Expert発行がある。Expert重みのH2DはONでも248.96 msがGPU計算と重ならず、主な効果は両GPUの計算の重複だった。プロファイル付きの128トークン生成とトレース書き出しは完了した。終了処理で残ったプロファイル用コンテナは停止した（終了コード143）。この実行の時間は通常の速度集計に含めていない。

### 直接書き込み採用後の固定5問で再比較

2026-11-25に `codex/rocm-rtx-mapped-input` の同じビルド（コードは `c11a0c157`、計測開始時のHEADは `2c2429438`）で、`GGML_SCHED_HIP_SHARED_OVERLAP` だけを0→1→1→0と切り替えた。固定3幅・単一バンク・Expert直接DMA・次層先読み・非同期プリフィルと昇格・HC down Split-Kは共通。コンテキスト2,048、各問の生成上限128、`--cache-ram 0 --ctx-checkpoints 2`。各ペアで同じコンテナ内のサーバーを再起動し、GPUプロファイラーと詳細区間トレースは無効にした。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 生成（tok/s、時系列で各2回） | 48.67 / 48.58 | 49.82 / 50.11 |
| 生成（tok/s、総トークン数÷総生成時間） | 48.62 | 49.96 |
| 本体検証（ms/回、各532回を合算） | 42.77 | 41.50 |
| Shared Expertの先行発行（回/試行） | 0 | 12,105 |
| RTX→MI50の直接書き込み（回/試行） | 12,912 | 807 |
| MI50→RTXの直接書き込み（回/試行） | 12,105 | 12,105 |

ONは生成+2.75%、本体検証−1.27 ms/回。両ペアで同じ方向の差が出た。全4回で5問完走しサーバー終了コード0。各回の640生成ID・本文・MTP採用366/532が一致した。経路の件数はサーバー終了時のカウンターで、ウォームアップを含む。

先行発行したRTXのsplitは `after_shared` を実行する。一方でRTX→MI50の直接書き込みは元の `split->graph` の実行時だけ適用する条件がある。同じ12,105箇所で、先行発行ONによりRTX→MI50の活性値は共有ピン留めRAMへの直接書き込みから通常の読み出し経路に戻った。非同期入力バッチは両条件とも12,912件、MI50→RTXの直接書き込みも維持した。今回の速度差にはこの経路切り替えの影響が含まれる。採用設定の変更は保留。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-shared-expert-overlap-20261125/`。

## CUDAとROCmの両方で登録するホスト領域

`GGML_SCHED_HIP_DUAL_PINNED_HANDOFF=1`。固定3位置の受け渡しで、スケジューラごとに128 KiBの領域をCUDAとROCm双方の書き込み可能なホストメモリとして登録する。両方の登録が通った場合に限り、入力一括転送と反対向きの単独転送で使う。解放前に両方の登録を解除する。Router IDをホスト側で参照する処理を維持する。

比較ではShared Expert先行発行をOFFにし、`GGML_SCHED_HIP_BATCH_DEVICE_INPUTS=1` と `GGML_SCHED_HIP_HANDOFF_TIMING=1` を両条件に設定する。方向別に転送件数、バイト数、ホスト経由で読み書きする時間を比べる。読み書き時間は前段にある明示的なGPU同期待ちを含まない。

以降の実機計測は、ユーザーの指示でONだけを実行し、モデル・8K入力・設定が同じ既存のOFF試行を参照する。

修正後のONは2回とも128 KiBの二重登録が成功し、CUDA→ROCmは14,400件・148,608,000 B、ROCm→CUDAは4,800件・147,456,000 Bの全対象転送でピン留め領域を使った。テキスト・生成ID・MTP採用数は比較した全8応答で一致した。

| 指標 | 過去のOFF | ピン留めON |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s） | 33.50 | 34.38 |
| キャッシュ再実行の生成速度（tok/s） | 41.63 | 42.70 |
| CUDA→ROCmの読み書き合計（ms / 初回と再実行の2応答） | 472.86 | 391.32 |
| ROCm→CUDAの読み書き合計（ms / 初回と再実行の2応答） | 270.87 | 255.88 |

OFFはクラッシュ修正の前後に取得済みの2試行を使った。最初のONは出力一致と転送を確認したが、スケジューラの破棄時に解放済みのバックエンドを参照し終了コード139だった。登録解除がデバイスレジストリのハンドルを使うよう修正した。比較表のONは修正後の2試行で、両コンテナの終了コードは0。最後のOFFを起動しないよう、2件目のON完了後に計測シーケンスの親プロセスを止めたため、2件目の外部ラッパーの終了記録はない。出力・コンテナ終了記録・ログは揃っている。生ログと集計は Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/pinned-handoff/`。

## 固定3位置のSSM畳み込みと履歴の融合

`GGML_CUDA_SSM_CONV_HISTORY_MTP3=1`。CUDAの既存SSM履歴カーネルを3位置まで拡張。SiLUまでの畳み込み出力を作り、ロールバック用の履歴に最新から3時点を書き込む。候補を2位置戻すときは最古の窓、1位置戻すときは中央の窓、両方採用時は最新の窓を選ぶ。

同じ8K入力のONを2回実行し、どちらも `MTP positions=3 rollback_slots=3` の実行ログを確認した。既存OFFも含む全8応答の生成ID・テキストは一致した。各応答で3位置検証50回の内訳は、候補2件棄却8回、第1候補のみ採用8回、両候補採用34回。各試行のコンテナ終了コードは0。既存OFFの取得ビルドは①の同一環境の比較に使ったもの。

| 指標 | 過去のOFF | SSM融合ON |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s） | 33.01 | 33.50 |
| キャッシュ再実行の生成速度（tok/s） | 41.66 | 41.90 |
| 初回のExpert転送完了待ち（ms / 応答、平均） | 399.43 | 409.03 |
| 再実行のExpert転送完了待ち（ms / 応答、平均） | 161.23 | 161.10 |

初回は+1.49%、再実行は+0.59%。生ログは Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/ssm-conv-history/`。

## 固定3位置のdevice pending

`LLAMA_MTP_FIXED3_DEVICE_PENDING=1`。固定3位置の2候補用に、既存の複数ドラフトで使う装置側pending領域を有効にする。自動幅の候補選定と遅延読み出しの条件は維持する。候補を棄却した場合は末尾行を採用位置の行に置き換え、次のドラフトへ渡す。

ONの2試行とも `MTP fixed3 target pending: enabled=1` を確認した。ホスト経由の送受信は2応答の合計でD2H 153→1回、H2D 121→2回に減った。装置内コピー153回、転送失敗によるフォールバック0回、ホストのpending行を直接使ったドラフト0回だった。既存OFFも含む全8応答で生成ID・テキスト・MTP採用数は一致し、3位置検証50回ごとに両候補棄却8回、先頭のみ採用8回、両方採用34回を確認。両コンテナ終了コード0。

| 指標 | 過去のOFF | device pending ON |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s） | 33.01 | 32.87 |
| キャッシュ再実行の生成速度（tok/s） | 41.66 | 41.34 |
| 初回のExpert転送完了待ち（ms / 応答、平均） | 399.43 | 409.85 |
| 再実行のExpert転送完了待ち（ms / 応答、平均） | 161.23 | 159.96 |

ホスト往復削減を確認した。今回の生成速度は初回−0.40%、再実行−0.75%。生ログは Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/fixed3-device-pending/`。

4項目はそれぞれ独立に測定した。①と②は初回・再実行の両方で約2〜3%向上し、③は差が小さく、④はホスト往復を大きく削減したが生成速度の改善は確認できなかった。①と②の併用、および既定設定への採用は別の判断とする。

## ピン留め版のキャッシュ再実行での受け渡し内訳

同一8K入力を2回送る。1回目でキャッシュを用意し、2回目の50回の固定3位置検証を集計する。②と入力の一括転送をONにし、他のデコード試作はOFF。方向別に転送元・転送先の同期待ち、D2H/H2Dのホスト所要時間を測る。ExpertのホストコールバックではRouter ID取得とスロット計画、重みのステージング、H2D発行と完了待ち、昇格・書き戻し、スロット表の反映を分ける。コールバックの合計と、その内訳は重ねて加算しない。

`GGML_SCHED_HIP_HANDOFF_TIMING=1` と `LLAMA_EXPERT_PROFILE_CALLBACK=1` を使う。アプリの同期順序は従来どおり。プロファイラーなしの再実行は8,188トークンを再利用し4トークンを評価、128トークン生成で既存の② ONと生成ID・テキストが一致した。MTPは100提案中76採用。通常時の本体検証のホスト所要時間は52.14 ms/回。

| GPU間のホスト側計測区間（ms / 検証） | CUDA→ROCm | ROCm→CUDA | 合計 |
| --- | ---: | ---: | ---: |
| 転送元待ち | 14.739 | 16.898 | 31.637 |
| 転送先待ち（単独コピーの2回分を含む） | 0.007 | 0.049 | 0.055 |
| D2H発行からAPI復帰 | 0.441 | 1.888 | 2.329 |
| H2D発行からAPI復帰 | 3.402 | 0.510 | 3.912 |
| 合計 | 18.589 | 19.345 | 37.934 |

両方向で2,400回の受け渡し。CUDA→ROCmは3テンソルずつ7,200件・74,304,000 B、ROCm→CUDAは2,400件・73,728,000 Bを転送した。全件でピン留め領域を使用した。D2H/H2Dのホスト所要時間はコピーAPI内部の待ちを含む。

| Expertコールバックの内訳 | ms / 検証 |
| --- | ---: |
| Router ID取得 | 0.002 |
| スロット選定 | 0.048 |
| RAMからステージングへのCPUコピー | 2.274 |
| H2D発行 | 0.215 |
| H2D完了待ち | 3.344 |
| 昇格・書き戻し | 3.700 |
| スロット表反映 | 0.827 |
| その他 | 0.052 |
| 合計 | 10.464 |

Expertコールバックは2,400回。GPU間受け渡しとコールバックのホスト計測区間を外すと、本体検証の残りは3.74 ms/回。約31.64 ms/回の転送元待ちはその層のGPU処理が完了するまでの待ちを含むため、GPUの時刻と照合して解釈する。

### 同条件のGPUトレースでの照合

別の② ONで、キャッシュ再実行だけをNsight Systemsとrocprofv3で記録した。ホストの受け渡し時刻をNVTXとROCTxで両GPUのタイムラインに合わせた。50検証の各方向2,400件が通常実行の集計と一致し、生成ID・テキストとMTP採用数も同じだった。1検証は通常52.14 ms、トレース時60.14 ms。生成速度は42.32 tok/sと36.59 tok/sだった。以下はトレース内で照合した数値で、通常時の削減見込みには換算しない。

| 転送元待ち（ms / 検証） | CUDA→ROCm | ROCm→CUDA | 合計 |
| --- | ---: | ---: | ---: |
| ホストの待ち | 15.36 | 16.82 | 32.18 |
| 転送元の計算カーネルと重複 | 14.89 | 16.10 | 30.99 |
| 転送元で計算・コピーの活動を観測しなかった時間 | 0.39 | 0.72 | 1.11 |

転送元待ちの96.5%で同じGPUの計算またはコピーが動いていた。転送先待ちはトレースでも合計0.23 ms/検証だった。両方向の読み書きはホスト計7.61 ms/検証で、この中の同期API区間のうち対象GPUの活動が観測されなかった時間は4.92 ms/検証。そのうち4.51 msがMI50側の書き込み・読み出しに集中した。転送元・転送先待ちも含めた同じ集計は6.06 ms/検証で、実行中にGPUの活動が記録されなかった区間を示す。ドライバだけの時間や、同期方式変更で回収できる時間はここから特定できない。

次の転送改善は、小さいテンソルのMI50側受け渡しに絞り、入力3本のH2Dと戻りのD2Hで発行から完了までの待ちを減らせるか調べる。両区間はプロファイラーなしでも合計5.29 ms/検証で、読み書き6.24 msの約85%を占めた。ExpertのステージングCPUコピーは2.27 ms/検証。4 msの着手基準を下回り、原本全量を固定した直接DMAの既存試作では再実行が41.46から37.11 tok/sに低下した。MMVQは別の施策として、同一Expertを選んだ3行で重み読み出しと復号が実際に共有されるかを確認する。

非同期化では、既存のバックエンド非同期APIを候補にする。入力H2Dと戻りD2Hで同じピン留め領域を再利用する場合は、上書き前に前のDMA完了を保証する。MI50の計算ストリームにD2Hを連結する場合は、同じ依存に対するMI50の待ちを1回にまとめ、RTXから読み始める前にD2Hを完了させる。発行と待ちを合わせた本体検証時間で判断する。スロット表はコールバックのローカル配列から転送するため、別途ステージングの寿命を確保する。昇格停止を比較する場合は、動的常駐を切ると単一バンクの固定3幅の条件も変わるため、昇格判定だけを止める。書き戻しを遅延させる場合は、完了まで退避元のGPU枠と原本のRAM枠を保護する。

通常実行のサーバーは終了コード0。トレースでは応答と両プロファイラーの出力保存を確認後、終了待ちのコンテナを停止したため終了コード143だった。再エクスポートしたSQLiteの整合性検査はOK。通常集計とトレース照合結果は Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/pinned-handoff-breakdown/`。

### MI50からRTXへのストリーム通知の単体試験

2026-11-25にRTX 4070 TiとMI50、CUDA 12.9・HIP 7.2.53211の既存コンテナで試験した。両ランタイムが登録した同じホスト領域を使い、MI50でD2H後に `hipStreamWriteValue32`（フラグ引数0）を投入し、RTXの `cuStreamWaitValue32`（EQ、FLUSHなし）の後にH2Dした。CPU同期版はMI50のストリームをCPUで待ってからRTXにH2Dを投入する。同じ共有バッファを使い、RTXへのコピーが終わってから次のデータで上書きした。時間はMI50のD2H投入直前からRTXのコピー完了をCPUが確認するまで。RTXからの検証用読み戻しと全バイト照合は時間外に行った。

| ペイロード | CPU同期 p50 / p99 / 最大 | GPU通知 p50 / p99 / 最大 |
| --- | ---: | ---: |
| 30,720 B | 13.876 / 23.745 / 129.264 µs | 35.507 / 38.923 / 337.146 µs |
| 65,536 B | 18.886 / 21.370 / 34.175 µs | 44.083 / 48.883 / 86.583 µs |

両サイズ、両方式ともウォームアップ100回を含む各3,100回で不一致、タイムアウト、APIエラー0。各実行の終了コード0。RTXのFLUSH機能照会は0。GPU通知は動作したが、今回の単発受け渡しでは中央値とP99がいずれも増えた。実モデルの連続グラフ、逆方向、複数枠の並行再利用、HIP/ROCm別版での動作は未検証。コマンド・生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-cross-gpu-handoff-20261125/run-logs/`。

[試験コード](../scripts/mi50-rtx-handoff/)の `cpu` と `gpu` モードで再実行できる。リポジトリのルートから、ビルドと標準出力をGit管理外に保存する。以下はMI50が `/dev/dri/renderD128` で、HIP・CUDAでそれぞれ対象GPUが0番の場合。

```bash
handoff_work=$(mktemp -d)
cp fork-docs/scripts/mi50-rtx-handoff/{build.sh,run.sh,handoff.cpp,hip-source.cpp} "$handoff_work/"
docker run --rm --gpus all \
  --device=/dev/kfd --device=/dev/dri/renderD128 \
  --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ulimit memlock=1048576:1048576 \
  --mount "type=bind,src=$handoff_work,dst=/workspace/handoff" \
  --workdir /workspace/handoff llama-cuda-rocm-dev:latest bash -euc '
    ./build.sh
    for bytes in 30720 65536; do
      for mode in cpu gpu; do
        ./run.sh "$mode" "$bytes" 3000 100 0 0 > "$mode-$bytes.csv"
      done
    done
  '
```

### MI50の小容量転送と昇格の実装順

実装は下表の順に進める。実モデルは全項目をONにして一度に計測し、改善が得られた場合に寄与を個別に切り分ける。比較には既存の② ONの8K再実行を使う。

| 作業単位 | 変更範囲 | 完了条件 |
| --- | --- | --- |
| 入力H2D | 固定3位置のピン留め済み入力3本はMI50の計算ストリームに発行する。入力専用の領域を確保し、再利用・解放の前に転送を完了させる。 | 同じ8K入力の生成IDと候補採用を照合し、発行件数、生成速度、本体検証時間、移動した待ち時間を記録する。 |
| 戻りD2H | MI50の出力を計算の後ろに積み、RTXがRAMを読む直前の待ちにまとめる。既存の同期コピーへ戻れるようにする。 | 入力H2D版との比較で生成IDと候補採用が一致し、戻りの非同期経路の発動と待ちの合計を確認する。 |
| スロット表と昇格 | スロット表のステージング寿命を保証した上で非同期化する。動的常駐と固定3位置を維持し、退避先の所有権を維持する遅延書き戻しを試す。 | スロット表と遅延書き戻しの発動、生成ID、候補採用、ミス率、書き戻し量、本体検証時間を確認する。リクエスト終了と中断後の再利用も確認する。 |

#### 入力H2Dの試作結果

`GGML_SCHED_HIP_ASYNC_INPUT=1` は、両ランタイムで登録した領域のうち入力専用の128 KiBから、固定3位置のバッチ入力をMI50の計算ストリームへ発行する。従来の転送との共有を避け、入力領域の再利用は既存のMI50同期待ちで保護した。共有ピン留めと入力一括転送を併用する。

同じ8K入力の再実行50検証で2,400バッチ、7,200テンソル、74,304,000 Bが新経路を通り、CPU発行は合計11.50 msだった。生成ID・テキストとMTP採用100件中76件は一致した。本体検証は52.135→52.375 ms/回、生成は42.32→42.05 tok/s。H2Dの発行後同期は省けたが、この試行で生成速度の改善は観測されなかった。比較には過去の同期版を使用した。ビルドとコンテナ終了コードは0。実行ログは Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/async-input-stage1/`。

#### 4項目を有効にした実機比較

共有ピン留めと一括入力を有効にした従来設定に、`GGML_SCHED_HIP_ASYNC_INPUT=1`、`GGML_SCHED_HIP_ASYNC_RETURN=1`、`LLAMA_EXPERT_HIP_MTP3_ASYNC_SLOT_MAP=1`、`LLAMA_EXPERT_HIP_MTP3_ASYNC_PROMOTION=1` を追加した。単一バンク・固定3位置、同じ8K入力とモデル。1回の起動で初回とキャッシュ再実行を測定し、同期版には過去の② ONを使用した。今回の計測ではExpertミスの集計も有効にした。

| 指標 | 同期版 | 4項目ON |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s） | 33.50 | 36.42 |
| キャッシュ再実行の生成速度（tok/s） | 42.32 | 44.77 |
| 再実行の本体検証（ms / 回） | 52.135 | 48.670 |
| 再実行のExpertコールバック（ms / 検証） | 10.464 | 7.250 |
| 再実行のスロット表反映（ms / 検証） | 0.827 | 0.057 |
| 再実行のROCm側戻りD2H、転送元待ち込み（ms / 検証） | 18.786 | 18.541 |

再実行では8,188トークンを再利用し4トークンを再評価。初回・再実行とも128生成トークンのIDとテキストが同期版と一致した。各50検証、MTP候補100件中76件採用。再実行のExpertミスは72,000要求中1,792件（2.49%）、ユニークアップロード1,586件、アップロード3,244,083,200 Bで前回と同量。昇格480件、書き戻し983,526,400 B。別計測として同じコンテナでストリーミングを3イベント後に中断し、次の16トークンが基準の先頭16トークンと一致。ビルド・コンテナの終了コードは0。

キャッシュ再実行の入力H2Dは2,400バッチ・7,200テンソルすべて非同期。中断と回復の確認を含むサーバー全体で、戻りD2Hは5,280件中4,950件（93.75%）が非同期、スロット表は5,280件が非同期、昇格は1,709発行をすべて確定して未処理0件だった。この集計では戻りのフォールバックを層別に特定していない。

同期版との比較で最も大きく短縮した計測区間はExpertコールバック（3.21 ms/検証）。特に書き戻しは計算と重ねて発行し、後段で確定するため、発行時間を従来の同期込みの昇格時間と直接比較できない。スロット表のホスト時間も0.77 ms/検証減った。一方、戻りD2Hの独立した待ちは1.89→0.12 ms/検証だが、転送元待ちは16.90→18.42 ms/検証に移った。戻りの転送元待ちとD2Hを合わせた短縮は、別集計の非同期発行時間を加える前で約0.25 ms/検証だった。入力H2D単独試行で生成速度が上がらなかった結果も踏まえ、切り分けの優先は昇格・スロット表とする。単一試行から施策ごとの生成速度への寄与は確定しない。

生ログと再現用の設定は Git 外の `/tmp/llama-rocm-mtp3-decode-pipeline/combined-async-transfers/`。

#### 単一バンク・固定3幅の採用設定

ROCm統合版の通常起動では、非同期プリフィル幅を2,048にする。下記のDockerオプションを使い、サーバーは `-b 2048 -ub 2` で起動する。[採用の根拠と切り替え方法](11-prefill-width.md#通常起動は2048幅)

2026-11-25に移植ブランチを `codex/rocm-integrated-test` に取り込んだ。統合版の固定3幅では、次層Expert先読み・非同期プリフィルと採用済みの移植機能を組み合わせる。MI50からRTXへの戻りの直接書き込みは、既存の `GGML_SCHED_HIP_ASYNC_RETURN=1` と共有ピン留めの設定に統合した。単一バンク・固定3幅のDocker起動オプションに以下を加える。

```bash
  --ulimit memlock=22548578304:22548578304 \
  -e GGML_SCHED_HIP_BATCH_DEVICE_INPUTS=1 \
  -e GGML_SCHED_HIP_DUAL_PINNED_HANDOFF=1 \
  -e GGML_SCHED_HIP_ASYNC_INPUT=1 \
  -e GGML_SCHED_HIP_ASYNC_RETURN=1 \
  -e LLAMA_EXPERT_HIP_MTP3_ASYNC_SLOT_MAP=1 \
  -e LLAMA_EXPERT_HIP_MTP3_ASYNC_PROMOTION=1 \
  -e LLAMA_EXPERT_HIP_TUPLE_DMA=1 \
  -e GGML_CUDA_CONCAT_SMALL=1 \
  -e GGML_CUDA_UNARY_MUL_BCAST=1 \
  -e GGML_CUDA_GDN_GATED_NORM=1 \
  -e GGML_HIP_GFX906_IQ_SIGN_DECODE=1 \
  -e GGML_HIP_GFX906_IQ_MMVQ_D4_ACTIVATION=1 \
  -e GGML_HIP_GFX906_IQ2_S_PAIRED_DOT=1 \
  -e GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE=1 \
  -e GGML_HIP_GFX906_IQ3_XXS_LDS_PREFETCH=1 \
  -e GGML_HIP_GFX906_IQ3_XXS_LDS_ROW_GROUPS=1 \
  -e LLAMA_EXPERT_HIP_PREFILL=1 \
  -e LLAMA_EXPERT_HIP_PREFILL_CAPACITY=2048 \
  -e LLAMA_EXPERT_HIP_NEXT_ROUTER_PREFETCH=1 \
```

2026-11-27に、`codex/rocm-iq3-strata-reuse` で採用したIQ3_XXS・IQ2_SのStrata方式と、次層Router予測IDのピン留め読み戻し＋完了待ちの後回しを統合した。固定3幅の通常起動には[IQ3_XXS](#mi50のiq3_xxsでstrata方式を有効にする)、[IQ2_S](#mi50のiq2_sでstrata方式を有効にする)、[次層Router読み戻し](#次層routerの読み戻しを有効にする)の3モードファイルを追加する。採用判断と見送りの比較は[分岐元の施策一覧](#strata再利用ブランチの採用と計測結果)を参照。

次層先読みを有効にすると、共有8枠、ヒット分のイベント待ち、現在層の投入後の先読み発行、実ミス優先が適用される。通常起動では `LLAMA_EXPERT_HIP_NEXT_ROUTER_HIT_WAIT`、`LLAMA_EXPERT_HIP_NEXT_ROUTER_PREFETCH_AFTER_SUBMIT`、`LLAMA_EXPERT_HIP_NEXT_ROUTER_SCORE_FILTER` を未設定にする。必要転送後のホスト同期省略 `LLAMA_EXPERT_HIP_MTP3_ASYNC_DEMAND` と詳細ログ `LLAMA_EXPERT_HIP_MTP3_DEMAND_TRACE` も未設定にする。[採用設定と比較フラグ](../teams/runtime-flags.md#rocm統合ブランチの固定3幅)

仮置き枠が満杯のときのLRUを、単一バンク・固定3幅・動的常駐・直接tuple DMAの通常起動で有効にする。従来のDocker起動設定で自動適用される。比較時は起動時に `LLAMA_EXPERT_OUTPUT_MODE_FILE` を指定し、待機中にファイルの `SCRATCH_LRU=off` を設定する。 `SCRATCH_LRU=on` または行の省略で既定動作に戻る。[採用の根拠となった固定リプレイ](../research/expert/rocm-mtp3-scratch-lru.md#5問の履歴とmtp候補を固定した比較)

直接DMAは、ROCmの単一バンク・固定3幅と `--load-mode none` で検証した。既存の `LLAMA_EXPERT_HIP_MTP3_DIRECT_RAM` は未設定または `0` にする。連続配置はモデル読み込み時に決まるため、切り替えるときはサーバーを起動し直す。計測用のExpertミス集計と詳細トレースは通常起動に含めない。

RTXのQKV/gate結合 `GGML_CUDA_QKV_GATE_MERGE` とMMVQ詳細計測 `GGML_CUDA_MMVQ_TRACE` は通常起動で未設定にする。

Linuxでは `LLAMA_EXPERT_HIP_TUPLE_DMA=1` で確保したExpertのRAM原本を、読み込み前にOSでもページ固定する。以前の `LLAMA_EXPERT_HIP_TUPLE_MLOCK` は廃止した。Qwen3.8 Flash Nextの検証構成では固定対象が6領域・約19.56 GiBで、Dockerでは上記の21 GiBの `memlock` 上限を使う。`docker_images/rocm_cuda/enter.sh` から入る場合も同じ上限を設定する。上限不足で固定に失敗した場合は、必要バイト数と現在の上限を起動ログに出す。

短い行向けconcatを含むビルドでは `GGML_CUDA_CONCAT_SMALL=1` を通常起動で使う。カーネルは各演算の形状で切り替え、短い非連続concatだけを高速経路に送る。比較時は `0` を指定してサーバーを再起動する。

SSMとGDNの融合を含む統合版では、`GGML_CUDA_UNARY_MUL_BCAST=1` と `GGML_CUDA_GDN_GATED_NORM=1` も通常起動で使う。各融合は `0` で個別に切り替えられる。

RTXのQ8_0 HC down Split-Kは通常起動でOFF。環境変数は未設定または `0` とし、比較時だけ `GGML_CUDA_HC_DOWN_SPLIT_K=1` を指定してサーバーを再起動する。**FP32の加算順の違いによる丸め差で、温度0でも生成文言、出力トークン数、MTP採用数が変わる場合がある。** 厳密な出力照合では、比較元と同じSplit-K設定に揃える。[新しい5問の実測](#新しい独立5問でsplit-kを再比較)

MI50の固定3幅では、符号復号、IQ2_SのQ8_1共有、IQ3_XXSのLDS先読み・出力4行、IQ4_NL downの復号短縮を有効にする。IQ2_SはLDSなし・2行を使う。Expert初期配置の比較では、これらの設定と直接DMAを共通にする。

D4活性量子化は、gfx906でQwen3.8 Flash NextのIQ2_S・IQ3_XXSのgate/upが狭幅プリフィル（1〜2トークン）を通るときに適用する。非同期広幅プリフィルは引き続き有効で、固定3幅の生成・検証経路も従来どおり。整数内積の小数部保持 `GGML_HIP_GFX906_IQ_MMVQ_PRESERVE_FRACTION` は未設定（OFF）。D4だけ比較するときは、サーバー待機中に `LLAMA_GPU_OUTPUT_MODE_FILE` が指すファイルで `GGML_HIP_GFX906_IQ_MMVQ_D4_ACTIVATION=off` を指定できる。[計測と採用判断](../research/benchmark/rocm-live-output-flags-20261127.md#固定5問でのd4速度比較)

2026-11-26にpacked ExpertのCPU並列計算と量子化共有を取り込んだ。固定3幅の通常起動では、ホストでモードファイルを用意する。

```bash
cpu_expert_mode_dir="$PWD/rocm-cpu-expert-mode"
mkdir -p "$cpu_expert_mode_dir"
printf '%s\n' 'SINGLE_MISS_CPU=on' > "$cpu_expert_mode_dir/mode"
```

同じ端末のDocker起動オプションに、ディレクトリのマウントとモードファイルの指定を加える。

```bash
  --mount "type=bind,src=$cpu_expert_mode_dir,dst=/cpu-expert-mode,readonly" \
  -e LLAMA_EXPERT_HIP_MTP3_SINGLE_MISS_CPU_MODE_FILE=/cpu-expert-mode/mode \
```

Linuxで使える物理コア数から2コア分を残し、6コアなら最大2件、8コアなら最大3件の実ミスを同時にCPUで計算する。残りはMI50へ転送する。比較時はホスト側のmodeを `SINGLE_MISS_CPU=off` にしてリクエスト間で切り替える。通常MoEキャッシュの `--moe-cache-cpu-share` は既定の0を使う。[CPU Expert処理の自動配分](09-single-bank-mtp3.md#cpu-expert計算のonoff統合と物理コア数による自動配分)

##### MI50のIQ3_XXSでStrata方式を有効にする

`codex/rocm-integrated-test` の固定3幅の通常起動では、IQ3_XXS gate/up＋SwiGLUで同じExpertを使う位置間の重み再利用を有効にする。ホストでモードファイルを作る。

```bash
iq3_strata_mode_dir="$PWD/rocm-iq3-strata-mode"
mkdir -p "$iq3_strata_mode_dir"
printf '%s\n' 'IQ3_STRATA=on' > "$iq3_strata_mode_dir/mode"
```

同じ端末でDocker起動オプションに追加する。

```bash
  --mount "type=bind,src=$iq3_strata_mode_dir,dst=/iq3-strata-mode,readonly" \
  -e LLAMA_HIP_GFX906_IQ3_STRATA_MODE_FILE=/iq3-strata-mode/mode \
```

CPU Expert自動配分と既存のIQ3_XXS LDS設定を併用する。Strataの対象外の形状と、モードをOFFにしたときは従来の経路を使う。比較時は待機中にモードを `IQ3_STRATA=off` に更新する。環境変数を省略した場合のコード既定はOFF。**実モデルのON/OFF比較では生成ID・回答の文面・MTP採用数に差が出た。** [実モデルの計測](../research/expert/rocm-iq3-strata-reuse-20261126.md#実モデルでの比較)

##### MI50のIQ2_SでStrata方式を有効にする

固定3幅の通常起動では、上記のIQ3_XXSに加えてIQ2_S gate/up＋SwiGLUのStrata方式も有効にする。既存の符号復号と `GGML_HIP_GFX906_IQ2_S_PAIRED_DOT=1` を使い、IQ2_SのLDS先読みと4行はOFFにする。

```bash
iq2_strata_mode_dir="$PWD/rocm-iq2-strata-mode"
mkdir -p "$iq2_strata_mode_dir"
printf '%s\n' 'IQ2_STRATA=on' > "$iq2_strata_mode_dir/mode"
```

同じ端末でDocker起動オプションに追加する。

```bash
  --mount "type=bind,src=$iq2_strata_mode_dir,dst=/iq2-strata-mode,readonly" \
  -e LLAMA_HIP_GFX906_IQ2_STRATA_MODE_FILE=/iq2-strata-mode/mode \
```

IQ2_Sだけ比較するときはサーバー待機中に `IQ2_STRATA=off` に更新する。モードファイル未指定時のコード既定はOFF。観測した3回の合算は、過去のIQ3_XXSのみONの58.91 tok/sに対して59.95 tok/sだった。生成ID・回答文・MTP採用数には差があった。[IQ2_Sの実モデル計測](../research/expert/rocm-iq3-strata-reuse-20261126.md#iq2_sの実モデルでのon計測)

##### MTPのcatch-upと第1候補をまとめる設定

固定3幅・greedyの2候補で使う `llama-server` の通常起動に採用する。ホストでモードファイルを作る。

```bash
mtp_catchup_mode_dir="$PWD/rocm-mtp-catchup-mode"
mkdir -p "$mtp_catchup_mode_dir"
printf '%s\n' 'CATCHUP_FIRST_DRAFT=on' > "$mtp_catchup_mode_dir/mode"
```

固定3幅のDocker起動オプションに加える。

```bash
  --mount "type=bind,src=$mtp_catchup_mode_dir,dst=/mtp-catchup-mode,readonly" \
  -e LLAMA_MTP_FIXED3_DEVICE_PENDING=1 \
  -e LLAMA_MTP_CATCHUP_FIRST_DRAFT_MODE_FILE=/mtp-catchup-mode/mode \
```

比較する場合は、サーバーの待機中にモードファイルを `CATCHUP_FIRST_DRAFT=off` に更新する。起動時にモードファイルを指定しない場合はコード既定のOFF。**ON/OFFを変えると、同じ入力・温度0でも生成トークン、回答の文面や長さ、MTP採用数が変わることがある。** 出力を照合する際は両方の設定を同じにする。[フラグと実測](../teams/runtime-flags.md#固定3幅のmtp-catch-upと第1候補)

##### 次層Routerの読み戻しを有効にする

`codex/rocm-integrated-test` の固定3幅・単一バンク・直接DMAの通常起動では、次層Router予測IDのピン留め読み戻しと完了確認の後回しを有効にする。ホストでモードファイルを用意する。

```bash
next_router_readback_mode_dir="$PWD/rocm-next-router-readback-mode"
mkdir -p "$next_router_readback_mode_dir"
printf '%s\n' 'NEXT_ROUTER_READBACK=on' > "$next_router_readback_mode_dir/mode"
```

同じ端末のDocker起動オプションに追加する。

```bash
  --mount "type=bind,src=$next_router_readback_mode_dir,dst=/next-router-readback-mode,readonly" \
  -e LLAMA_EXPERT_HIP_MTP3_NEXT_ROUTER_READBACK_MODE_FILE=/next-router-readback-mode/mode \
```

比較時はサーバー待機中に `NEXT_ROUTER_READBACK=off` へ更新する。環境変数を省略したときのコード既定はOFF。第4問の説明文の数値誤りは読み戻しON・OFFの両方で再現し、原因の切り分けは別作業にする。[4条件の計測](#順位付きtop-10と完了待ち後回しの試作) · [OFFでの再確認](#読み戻しoffの固定5問を3回)

##### 共有RAM読み込みを含む固定3幅の通常起動

`codex/rocm-integrated-test` では、上記の固定3幅の設定にShared Expert先行発行を追加する。次層Router予測の後段発行は、既存の非同期HIP入力を使う対象の固定3幅で自動適用する。RTXが活性値を共有RAMに直接書き、MI50のカーネルがVRAMに取り込む経路は、既存の非同期入力と共有ピン留めが利用可能な固定3幅で自動適用する。戻りはMI50が共有RAMに書き、RTXの計算ストリームに非同期H2Dを積む。[併用時の計測](#shared-expert先行発行との併用) · [次層Routerの追加計測](#次層routerのon追加計測と採用)

```bash
  -e GGML_SCHED_HIP_SHARED_OVERLAP=1 \
```

読み込みと戻りH2Dの試作専用フラグは廃止した。共有RAMの登録、非同期入力・戻り、一括入力は上記の既存フラグを使う。対象外のデバイスやテンソル、共有RAMをマップできない場合は通常の受け渡しを使う。

##### RTXのHC down Split-Kの採用

Qwen3.8 Flash Nextの固定3位置で、CUDA Adaの `Q8_0` HC down（内積長10,240、出力320）のK方向を4分割し、FP32部分和を固定順で合算する。同じ重み・入力量子化を使う。FP32では加算順が変わると丸め結果がわずかに変わり、上位logitが僅差の箇所で選択トークンが入れ替わり得る。今回のON/OFFは第1問の61番目で出力が分かれた。最初の差分におけるlogitの順位変化は個別に計測していない。同一設定の2回では全出力IDと本文が一致した。

同一ビルド `aebc8fe6d`・固定3幅・生成上限512・コンテキスト4096で、固定5問をON→OFF→ON→OFF。全20問が自然終了し、応答中のスワップアウトは0。Split-K単独を採用した。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 生成 tok/s（各2回） | 46.59 / 46.50 | 48.96 / 48.96 |
| 平均生成 tok/s | 46.54 | 48.96 |
| MTP採用率 | 58.7% | 63.4% |
| 本体検証回数 / 100トークン | 45.86 | 43.90 |
| 5問での生成数 / 生成秒 | 1,147 / 24.64 | 1,237 / 25.26 |

今回の5問は生成速度が+5.2%。ONの回答が90トークン長く、5問の生成は約0.62秒延びた。別のNsight計測ではHC downの対象カーネルは0.99→1.07 ms/検証。生成速度の差には、出力とMTP採用数が変わった影響が含まれる。[検証ブランチの比較記録](https://github.com/kamuiun-source/llama.cpp/blob/25226112d11af69c207b60fa8791e75ce88add74/fork-docs/research/mtp3-efficiency-20261125.md#split-kの生成上限512-onoff交互比較)

###### 新しい独立5問でSplit-Kを再比較

統合版 `a73e9dad0` の同じビルド、固定3幅、コンテキスト4,096、各問の生成上限512、温度0、単一バンク・直接DMA。図書館の運用、家庭の食品管理、Python集計、映画祭の案内、結露の説明の5問を、各問の前にスロットを消去して独立に実行した。Split-KだけをOFF→ON→ON→OFFに切り替え、同じコンテナでサーバーを再起動。通常計測で20件の応答を取得し、サーバーの終了コードは全4回0。ONの2回だけCUDAのSplit-K発動ログを確認した。応答区間のホストのスワップアウトは0。

| 指標 | OFF 2回 | ON 2回 |
| --- | ---: | ---: |
| 生成 tok/s（各試行） | 50.30 / 50.34 | 49.67 / 49.58 |
| 合算の生成 tok/s | 50.32 | 49.62（−1.38%） |
| 最初の350トークンのストリーム速度 | 49.52 | 49.22 |
| MTP採用 / 提案 | 2,308 / 4,086（56.49%） | 2,270 / 4,106（55.28%） |
| 生成トークン / 本体検証 | 2.132 | 2.109（−1.08%） |
| 本体検証 ms/回 | 36.261 | 36.295（+0.03 ms） |
| 生成時間 / 本体検証回数 | 42.370 ms | 42.501 ms |

各設定の2回では全出力IDが一致し、ON/OFF間は全5問で出力が分かれた。共通の出力先頭は23、26、65、9、18トークン。上限512に達したのはOFFが第3問、ONが第1・3問。全問の最初の350トークンを比べてもONの速度改善は見られなかった。通常計測の比較なので、同じ中間活性値を使った対象カーネル単体の計測や、最初に出力が分かれた位置のlogit照合は行っていない。

前回は1検証あたりの生成数が2.181→2.278（+4.47%）となり、生成速度+5.20%の大半を説明できる。今回は採用率差が逆方向で、検証1回の所要時間はほぼ同じ。Split-Kによる一貫した速度改善の根拠は得られなかったため、通常起動をOFFに変更した。設問とログ、集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-hc-split-k-fresh-20261125/`。

##### 統合後の移植版を固定5問で確認

2026-11-25にマージ済みの `41181e379` を再ビルドし、正式採用設定をすべてONにした固定3幅・単一バンク・直接DMAで1セット実行した。統合版 `04cc1c59b` のbatch-21と同じモデル・起動引数・プロンプトを使用。全5問の生成640 ID・本文とMTP採用358/549は一致。ログでIQ3_XXSの3位置・LDS 4行と両量子型の符号復号を確認した。

| 指標 | 統合版 | 移植版 |
| --- | ---: | ---: |
| 生成 | 41.55 tok/s | 45.18 tok/s |
| 第1〜5問（tok/s） | 35.08 / 39.07 / 41.33 / 47.51 / 45.55 | 36.32 / 45.83 / 46.45 / 49.30 / 49.05 |
| 応答中のスワップアウト（ホスト / コンテナ） | 0 / 0 MiB | 0 / 0 MiB |
| 応答中のスワップイン（ホスト / コンテナ） | 34.81 / 13.11 MiB | 19.68 / 15.71 MiB |
| サーバー起動中のスワップアウト（ホスト / コンテナ） | 472.18 / 162.68 MiB | 312.55 / 191.48 MiB |

合算の生成速度は+8.74%。各版1回の比較で、移植機能ごとの寄与は未計測。ビルドとサーバーの終了コードは0。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-expert-hit-wait-20261124/session-batch-22/`。

##### 移植版でのIQ2_S融合とGPU間受け渡しの再計測

正式採用設定・固定3幅・同じ5問を1セット、Nsight Systemsとrocprofv3で同時に記録した。上の通常実行と640トークンのID・本文、MTP採用358/549が一致。モデルと実行ソースは同じで、その後のCLIビルドで更新された `libggml-base` と `libllama-common` を読み込んだ。ウォームアップと実幅2以下を除いた273検証で、1,092個のホスト・NVTX・ROCTx境界を照合した。ホストのマーカー発行区間の外への残差はCUDA 0 ns、ROCm最大175 ns。受け渡しは各方向13,104回、すべてピン留め経路。

| 区間 | 平均 ms / 検証 |
| --- | ---: |
| IQ2_S gate/up＋SwiGLU（7,098回、検証あたり26回） | 4.877 |
| IQ2_S融合のうちCUDA演算やDMAと重ならない部分 | 1.684 |
| 受け渡しのうち両GPUの演算もDMAも観測されない部分 | 4.089 |
| うちホストの同期APIに入っていた部分 | 2.515 |
| 両GPU・DMA非活動の受け渡し内訳（CUDA→ROCm / ROCm→CUDA） | 2.094 / 1.995 |
| 本体検証全体で両GPU・DMAが観測されない部分 | 13.198 |

IQ2_S融合は検証あたり中央値4.801 ms、P95 4.883 ms、受け渡しの両GPU・DMA非活動は中央値3.778 ms、P95 4.815 ms。GPU活動は両GPUの演算、コピーとROCrのコピー用カーネルの和集合で計算した。NsightのエクスポートにCUDAのmemsetテーブルはなかった。記録された受け渡し範囲のみでは、ROCm→CUDAの転送元同期待ちが1.485 ms/検証、CUDA→ROCmの読み出しと書き込みのホスト区間が合計1.565 ms/検証だけ両GPU・DMAの非活動と重なる。戻りD2Hでは、直後に置いたイベントを待つ方式を現行のストリーム同期と比較する。各時間はトレースの計測値で、通常実行における削減可能量とは区別する。

先読み済みのExpertを除き、計算ストリームで実行された1.5〜2.7 MBの通常H2Dは11,057件。中央値143.68 µs、P95 158.72 µsだった。CPUで残りのミスを処理する場合は、CPU計算と結果の合流をGPU演算に重ねられるかを先に測る。現行のpacked配置は `--moe-cache-cpu-share` と併用できない。

トレース時の生成は38.09 tok/s（通常45.18 tok/s）。5問とトレースの保存を確認後、プロファイラーのラッパーに対する停止だけではサーバーが終了しなかったため、対象サーバーへTERMを送り、コンテナを後処理した。全ログ・SQLite・集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-castagna-dual-trace-20261125/`。

##### 全採用設定でのRTXとMI50の受け渡し待ち

2026-11-25、Lunaが移植版の `e3883094f` バイナリでQwen3.8 Flash Nextの固定5問を1セット計測した。IQ4_NL down復号短縮、IQ2_SのQ8_1共有、IQ3_XXSのLDS先読み・4行、次層先読み、非同期プリフィル・昇格を含む採用設定を有効にした。単一バンク・直接DMA・固定3幅、コンテキスト2048、`--cache-ram 0 --ctx-checkpoints 2`。初回は起動チェックが明示したIQ2_SのLDS無効設定を誤って弾いたため、応答開始前に終了した。チェックを修正した再試行のみを集計した。5問完走、通常実行と全640トークンのID・本文、MTP採用358/549が一致。トレース中の生成は37.80 tok/s、直近の通常実行のON合算は45.60 tok/s。計測中のスワップアウトは応答区間で0、ホストのスワップインは約100.7 MiBで、そのうち73.6 MiBは第1問。

Nsight Systemsとrocprofv3を同時収集し、実際に3位置を検証した273回の1,092境界でホスト時刻を照合した。ホストのマーカー発行区間からの最大残差はCUDA 0 ns、ROCm 136 ns。GPU演算、メモリコピー、ROCmのコピー用カーネルの区間を合わせ、そのいずれも観測されない区間と受け渡しログの各段階を突き合わせた。CUDAのmemsetテーブルはエクスポートになかった。

| 受け渡し段階 | RTXからMI50（ms/検証） | MI50からRTX（ms/検証） |
| --- | ---: | ---: |
| 転送元の同期待ち中 | 0.436 | 1.316 |
| 転送先の同期待ち中 | 0.098 | 0.043 |
| 転送元からホストへの読み出し | 0.714 | 0.092 |
| ホストから転送先への書き込み | 0.809 | 0.399 |
| 方向別合計 | 2.057 | 1.850 |

受け渡し中の非活動は合計3.907 ms/検証（中央値3.863、P95 4.775）、うち2.367 msが同期APIの呼び出し中。第1〜5問は3.646、3.889、4.165、3.135、4.591 ms/検証で、RTXからMI50の各問は2.031〜2.103 ms。受け渡しを含む本体検証全体では非活動13.311 ms/検証、受け渡しの計時区間外に9.404 msあり、上表とは別枠。両方向とも13,104件がピン留め経路。RTXからMI50は全件が非同期H2Dで、その書き込み区間の非活動0.809 msのうち0.693 msはホストが `hipMemcpyAsync` を呼んでいる間。RTXのD2H読み出し区間の0.714 msのうち、`cudaMemcpyAsync` 中が0.349 ms、`cudaStreamSynchronize` 中が0.278 ms。

MI50からRTXの戻りは12,285件が非同期D2H、819件が同期経路。非同期分は全件をHIP APIからDMAまで相関IDで対応付けた。同じストリーム上の最後のMI50カーネル終了からD2H開始までの間に、全GPU・DMAが非活動だった時間が1.140 ms/検証。D2H完了から転送元の同期復帰までの非活動は0.141 ms/検証。1件あたりのカーネル終了からD2H開始までの壁時計は中央値47.72 µs、P95 138.34 µs、D2H本体は中央値5.60 µs、P95 6.24 µs。最後のカーネル終了からD2H開始までに実行された別のGPU・DMA処理を除いて、1.140 msを算出した。第1問のスワップインや計測負荷を含む1セットであり、通常実行での短縮幅は未計測。

次に詰める箇所は、すでにMI50計算ストリームに積んでいる戻りD2Hの開始までの隙間。完了通知だけをGPU側に移しても、見えているD2H完了後の非活動は0.141 ms/検証で、[単発のGPU通知試験](#mi50からrtxへのストリーム通知の単体試験)でも通知版の中央値は増えた。戻りD2Hの発行方式と同一ストリームの実行間隔を先に比較する。逆方向は、3本の小さいH2Dを発行するホスト区間が次の対象。ログ、両トレース、解析スクリプトと `handoff-breakdown.json` はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-dual-handoff-adopted-20261125/retry01/`。

##### RTXとMI50の受け渡しの先行研究

2026-11-25に文献と公開実装を確認した。対象は同一LinuxホストのRTX 4070 TiとMI50、PCIe、固定3幅の各層で往復する約30 KiB。前回の30,720 B単発試験では、MI50→RTXのCPU同期が中央値13.876 µs、共有RAM上のGPU通知が35.507 µsで、各3,100回の内容照合は一致した。実モデルのトレースで観測した非活動は、MI50最終カーネル終了から戻りD2H開始まで1.140 ms/検証、D2H完了からホストの同期復帰まで0.141 ms/検証だった。

- **異ベンダー通信の実証。** HetCCLの実測はノード間のAMD↔NVIDIA RDMA。同一ノード内の異ベンダーP2Pと共有RAM経路は論文の今後の課題。ZettabyteのDevice-Direct CommunicationもNVIDIA H200とAMD MI325Xを別ノードに置き、BlueField-3経由で転送した。この2製品だけで同一PC内のVRAM間直接転送が使えるという実証は確認できなかった。KITのMGWS研究は全GPUからマップしたホストメモリを使う方式も扱い、異ベンダー間のP2P DMAは同研究の実機で確立できなかった。[HetCCL §6](https://arxiv.org/html/2601.22585v2#S6)、[Joint Training on AMD and NVIDIA GPUs §3.1](https://arxiv.org/html/2602.18007v1#S3.SS1)、[KIT MGWS修士論文 §2.5・§7](https://os.itec.kit.edu/downloads/2026_MA_Kittner_MultiGPU_Work_Strealing.pdf)
- **最終カーネルから共有RAMへ書く。** FLUXは計算カーネルの末尾に通信を融合して結果を直接書き、MSCCL++も縮約とコピーを融合する。両研究の転送先はピアGPUメモリ。こちらでの適用案は、現行のROCm側 `ffn_moe_out` の最終ADDに、両ランタイムで登録したピン留めRAMのデバイスポインタを出力先として渡すこと。別のHIP D2Hを発行する段階を省ける。まず現在のホスト待ちとRTX側H2Dを維持する。PCIe書き込みで最終カーネルが延びる分、可視化のための同期、CUDA側の読み込み完了までの共有枠の保護を含めて比較する。[FLUX公開設計](https://github.com/bytedance/flux/blob/main/docs/design.md)、[MSCCL++ §4.2・Operation Fusion](https://utadvnetworks.github.io/papers/MSCCL%2B%2B.pdf)、[ROCm 7.2のメモリ可視性](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/how-to/hip_runtime_api/memory_management/coherence_control.html)
- **小さい戻りだけコピー方式を切り替える。** AMDのTransferBenchはGPUカーネルによるコピーとSDMAを分けて測れる。AMDのCG測定には小さいメッセージでシェーダーコピーが僅差で速い例がある一方、転送量の大きい経路ではSDMAが優位。30,720 Bの戻りだけを対象に、現行のSDMAと、同じ計算ストリーム上の小さなコピーカーネルを比較する。HIP GraphにD2Hを組み込む比較も可能だが、現行でも計算投入直後に同じストリームへD2Hを積んでいるため、同じ内部経路なら待ちが残る。Expertの大きなDMAは対照条件として維持する。[AMD TransferBench](https://rocm.docs.amd.com/projects/TransferBench/en/develop/what-is-transferbench.html)、[AMDのSDMA／blit計測](https://github.com/amd/HPCTrainingExamples/blob/main/MPI-examples/cg-solver-example/CG-GPU/STUDY_REPORT.md#52-sdma-vs-blit-kernel-copy-engines)、[HIP Graphs](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/how-to/hip_runtime_api/hipgraph.html)
- **通知の制御経路。** AMD ResearchのKIWIはGPUが小さな要求を共有キューに置き、CPUプロキシが実際の通信を進める。実測はMI300XとRoCEで、実装はROCrの拡張fine-grainedホストメモリを要求する。専用CPUスレッドを使う設計の参考になるが、現時点で主に削れそうなのは通知前の待ち。GPUだけの通知方式を再検討する場合も、前回の単発値に加えて連続したグラフで順序とメモリ可視性を確認する。[KIWI論文](https://arxiv.org/html/2611.23848v1)、[AMD Researchの実装](https://github.com/AMDResearch/kiwi)、[CUDA Stream Memory Operations](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEMOP.html)

次の小規模試験は現行の `最終ADD → SDMA → RTX H2D`、`最終ADD → blit → RTX H2D`、`最終ADDがピン留めRAMへ直接書き込み → RTX H2D` の3条件。同じ3×2,560のFP32入力を使い、MI50の最終ADD開始からRTXの読み込み完了までのp50・p95と全要素のビット一致を確認する。カーネルを連続実行し、大きなExpert H2Dが前後にある条件も再現する。次点はRTX→MI50の約30 KiBを構成する小さい3本のH2Dの発行回数の削減。今回の調査で追加実測は行っていない。

##### 固定3幅の戻り30 KiBを使ったコピー方式の単体比較

2026-11-25、Lunaが `llama-cuda-rocm-dev` コンテナのRTX 4070 TiとMI50（gfx906）で、最終カーネルを模した3×2,560要素のFP32加算とRTXへの30,720 Bの受け渡しを比較した。3方式は同一のMI50加算カーネルと起動形状を使う。SDMAはVRAMに加算結果を書いてHIPのD2Hを実行。blitはVRAMから共有ピン留めRAMへGPUカーネルでコピー。直接書き込みは加算の出力先を共有RAMにする。いずれもMI50側のストリームをホストで同期し、RTXへのH2D完了まで次の上書きを待つ。

時計はMI50の加算投入直前からRTX側のH2D完了をホストが確認するまで。GPU入力の準備とRTXの確認用読み戻しは計測外。2 MiB条件では計測開始直前に同じHIPストリームにピン留めRAMからのH2Dを投入し、計時は残った待ちを含む。条件ごとに実行順を入れ替えて3回、各回ウォームアップ100件と計測3,000件。表はプロファイラーなしで採った9,000件をプールし、p50は中央値、p95はnearest-rankで算出した。

| 戻りの方式 | 先行転送なし p50 / p95（µs） | 先行2 MiB H2Dあり p50 / p95（µs） |
| --- | ---: | ---: |
| 加算 → HIP D2H（SDMA） | 27.55 / 28.94 | 180.68 / 190.33 |
| 加算 → シェーダーコピー | 23.08 / 23.71 | 176.32 / 185.81 |
| 加算から共有ピン留めRAMへ直接書き込み | 20.74 / 21.35 | 171.49 / 181.01 |

直接書き込みはSDMA比でp50が先行転送なしで6.81 µs（24.7%）、2 MiBの先行転送ありで9.19 µs（5.1%）短縮し、各条件の全3回で中央値が最短だった。すべての方式で各回の全7,680要素をビット照合し、18回の計55,800ペイロードが一致。旧CPU同期とGPU通知も短い動作確認で一致した。実モデルの最終カーネル、グラフの再利用、GPU間の共有RAM枠の再利用は単体試験の対象外。実モデルへ適用する際は、RTXが読み込み終わるまでの枠の保護を保ち、最終カーネル終了から個別D2Hを待つ区間が本体検証全体でどれだけ短くなるか測る。

別のrocprofv3実行は先行2 MiBありで各方式105件。SDMA経路では105件の戻りD2H、シェーダー経路では105回のコピー用カーネルが記録され、直接書き込みの戻りでは別コピーを観測しなかった。SDMAでは加算終了からD2H開始までの中央値9.16 µs、D2H本体5.76 µs。加算カーネル単体はSDMA向け2.72 µs、直接書き込み4.64 µsで、共有RAMへのストアによる加算自体の増加も確認した。この補助トレースは表の速度集計に含めていない。

[試験コード](../scripts/mi50-rtx-handoff/)の `run.sh add-all 30720 3000 100 0 0 0` は先行転送なし、最後の引数を `2` にすると先行H2Dを含む。測定順を変える場合は `add-sdma`、`add-blit`、`add-mapped` を指定する。2 MiB条件のDocker `--ulimit memlock` は64 MiBで測定。コマンド、ビルドハッシュ、生CSV、集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-rtx-return-microbench-20261125/`。

##### 実モデルのMI50最終演算から共有RAMへの直接書き込み

試作段階では `GGML_SCHED_HIP_MAPPED_RETURN=1` で比較した。Linuxのgfx906で、`GGML_SCHED_HIP_ASYNC_RETURN=1` と `GGML_SCHED_HIP_DUAL_PINNED_HANDOFF=1` を使う3位置検証のうち、最終出力 `ffn_moe_out` が3×2,560 FP32で次のRTX側にだけ渡る場合を対象にする。MI50の融合済みExpert集約を含む既存カーネルに共有ピン留めRAMのアドレスを渡して、直後のD2Hを省く。HIP Graphは出力先に応じて別の識別子を使う。MI50のストリームのホスト同期と、RTXへの同期H2Dで共有枠の読み出しが終わるまで次の上書きを防ぐ。適用外の層は従来の転送経路を通る。

Lunaが移植版を増分ビルドし、採用済み設定を全てONにした固定3幅・単一バンク・Expert直接DMA・コンテキスト2048で固定5問を1回計測した。対照は直近のIQ4復号短縮ONの通常実行第1回（`e3883094f`）。同じ起動引数・プロンプト・キャッシュ履歴で、生成640 ID・本文・MTP採用358/549が全問一致。両条件276検証。先読み・非同期プリフィル・非同期昇格・IQ2/IQ3/IQ4の採用経路の発動を確認。新方式はウォームアップ込み12,420件（381,542,400 B）に適用され、従来の非同期D2H経路の件数は0。応答中のホストスワップアウトは0。

| 項目 | 過去の通常版 | 直接書き込みON |
| --- | ---: | ---: |
| 5問合算の生成速度（tok/s） | 45.68 | 47.11 |
| 本体検証（ms/検証） | 44.34 | 42.91 |
| MI50からRTXへ渡す転送元の同期区間（ms/検証） | 13.91 | 12.34 |
| RTXからMI50へ渡す転送元の同期区間（ms/検証） | 14.51 | 14.51 |

この通常実行では生成+3.1%。転送元の同期区間には先行GPU処理も含まれる。比較は通常の各1回で、ONの効果のばらつきは未計測。

別の5問をNsight Systemsとrocprofv3で同時記録し、過去の全採用設定トレースと実3位置の273検証を比較した。両GPU・DMAが動いていない受け渡し区間は3.907→2.887 ms/検証。内訳はMI50→RTXが1.850→0.836 ms、RTX→MI50が2.057→2.050 ms。MI50→RTXの転送元同期に含まれる非活動は1.316→0.426 ms。従来の非同期D2H 12,285件がすべて直接書き込みに置き換わり、従来の同期経路819件は同数。MI50のExpert加重集約カーネルは0.274→0.354 ms/検証で、共有RAMへの書き込みで増えた演算側の時間も含めて本体検証は53.751→51.376 ms/検証だった。両GPUのGraph Launchを記録し、トレースでも生成640 ID・本文・MTP採用358/549は一致した。

生ログ、実行設定、ビルドハッシュと比較JSONはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-hip-mapped-return-20261125/`。

###### 同じビルドでOFFとONを各3回比較して採用

`c1d065362` の同じバイナリで、同一コンテナを維持し、`llama-server` だけを起動し直して OFF→ON を3組測った。各回は固定3幅・単一バンク・全採用設定・固定5問で、切り替えた変数は `GGML_SCHED_HIP_MAPPED_RETURN` だけ。6回とも5問完走、サーバー終了コード0。生成640 ID・本文・MTP採用358/549、プロンプトキャッシュの再利用数が全回一致した。応答中のホストスワップアウトは全回0で、集計からの除外は0件。OFFの戻りは既存の非同期D2H、ONは共有RAMへの直接書き込みで、ウォームアップ込みで各回12,420件を対応する経路で確認した。

| 指標 | OFF 1 | ON 1 | OFF 2 | ON 2 | OFF 3 | ON 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 生成速度（tok/s） | 45.35 | 47.14 | 45.64 | 47.48 | 45.49 | 47.52 |
| 本体検証（ms/検証） | 44.64 | 42.77 | 44.39 | 42.50 | 44.56 | 42.42 |
| MI50→RTXの転送元同期区間（ms/検証） | 13.99 | 12.28 | 13.93 | 12.12 | 13.98 | 12.09 |

3回を合算した生成速度はOFF 45.49、ON 47.38 tok/s（+4.14%）。本体検証は44.53→42.56 ms/検証、戻りの転送元同期区間は13.97→12.17 ms/検証。各比較で速度・本体検証・転送元同期が改善したため、専用の `GGML_SCHED_HIP_MAPPED_RETURN` を削除して既存の非同期戻りへ統合した。Linuxのgfx906・3位置・共有RAMと対象グラフの条件を満たす層で自動適用する。適格判定を外れた場合やマップの取得に失敗した場合は従来のD2Hを使う。IQ4_NL復号短縮ONの検証時とも6回分のサーバー環境を照合し、GGML・LLAMAの変数差は比較用の直接書き込みフラグだけだった。

採用版を増分ビルドし、専用フラグがサーバープロセスに存在しない状態で固定5問を再実行した。直接書き込み12,420件、従来の非同期D2Hは0件。640 ID・本文・MTP採用・キャッシュ再利用数は一致し、終了コード0、応答中のホストスワップアウト0。確認の1回は46.82 tok/sで、OFF/ONの比較集計は別の6回による。比較ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-hip-mapped-return-ab-20261125/`。

##### 共有RAMへのRTX側直接書き込み

`codex/rocm-rtx-mapped-input` は統合版 `bf94b09cc` から分岐。単一バンク・固定3幅でRTXからMI50へ渡す3×2,560のFP32活性値を対象とする。RTX内のRouter・次層先読み・Shared Expertが同じ出力を使うため、CUDAのHC preカーネルはVRAMへの出力を維持し、同じ値を共有ピン留めRAMの専用範囲にも書く。その活性値のCUDA D2Hをバッチ読み出しから外し、残る入力の転送とMI50への非同期H2Dを維持する。MI50が専用範囲の読み出しを終えたことを既存の同期で確認できる層を対象とする。CUDAからMI50へのVRAM直結は前提にしない。

試作時は専用の `GGML_SCHED_HIP_MAPPED_INPUT=1` で有効化した。採用済みのMI50→RTXの直接書き込み、非同期入力、固定3幅のHC down Split-Kを有効にして比較した。

共有RAMは両ランタイムに登録する。CUDAの既存ストリーム同期で書き込み完了を確認してからHIP H2Dを発行し、前回の読み出しが終わったと確認できない場合は従来のコピーを使う。キャプチャ済みグラフはミラーの書き込み先を含めて識別する。[CUDAのマップ済みメモリ](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#mapped-memory) · [HIPのホストメモリ登録](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/memory_management.html)

固定5問・生成上限512・コンテキスト4096で、試作ONを2回計測。1回目は `d7a4adaad`、2回目は補助スケジューラの不要な警告だけを抑えた `401155079`。OFFはSplit-K単独採用の比較用バイナリ `aebc8fe6d` の保存済み2回。Split-Kは全条件ON。最初のビルドはキャッシュ内の所有権違いで終了し、同じキャッシュでビルドを再開した。計測ランナーの最初の起動は設定名の登録漏れで推論前に停止し、修正後の完走だけを集計した。

| 指標 | 保存済みOFF | 直接書き込みON |
| --- | ---: | ---: |
| 生成 tok/s（各2回） | 48.96 / 48.96 | 49.20 / 49.18 |
| 本体検証 ms/回（平均） | 40.18 | 40.06 |
| RTX→MI50、CUDA側の読み出し ms/検証 | 0.546 | 0.412 |
| RTX→MI50、CUDA転送元の同期 ms/検証 | 14.73 | 14.76 |
| RTX→MI50、HIP H2D発行 ms/検証 | 0.236 | 0.229 |

各ONで活性値のCUDA D2Hを26,208件・805,109,760 B省略。前回HIP読み出し中に当たった件数は0。既存の戻り直接書き込みは各24,570件で、HIP H2Dも従来と同じ78,624件。全10問が自然終了し、各回1,237生成ID・本文、MTP採用689/1,086、検証543回は保存済みOFFと一致。応答中のスワップアウトは0。CUDA側読み出しのホスト時間は短くなり、生成速度の差は約+0.5%。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-mapped-input-20261125/`。

###### ONを3回追加して自動適用

警告修正済みの `401155079` を使い、同一コンテナ内でサーバーだけ再起動して固定5問を3回追加。各回の1,237生成ID・本文、MTP採用689/1,086、本体検証543回は保存済みOFFと一致した。

| 指標 | 保存済みOFF平均 | 追加ON 1 | 追加ON 2 | 追加ON 3 | 追加ON平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 生成 tok/s | 48.96 | 49.05 | 48.95 | 49.12 | 49.04 |
| CUDA側読み出し ms/検証 | 0.546 | 0.422 | 0.420 | 0.413 | 0.418 |

追加ONの生成速度は平均+0.16%で、1回はOFFと同水準。初回2回と追加3回のON平均は49.10 tok/s。CUDA側読み出しは追加3回すべてで約23%短縮し、D2H省略26,208件、戻り直接書き込み24,570件を各回で確認した。ログは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-mapped-input-20261125/repeat-on/`。

この結果を受けて、`codex/rocm-rtx-mapped-input` では専用フラグを削除し、既存の `GGML_SCHED_HIP_ASYNC_INPUT=1` と共有ピン留め・一括転送の設定に統合した。対応する固定3幅の層で自動適用する。専用領域の登録またはマップに失敗した場合は通常サイズの共有領域で再試行する。統合ブランチへの反映前は試作ブランチのみで有効。

`8cdb14393` を再ビルドし、サーバーの環境から旧フラグを外した固定5問でも26,208件のCUDA D2H省略と戻り24,570件を確認した。出力1,237 ID・本文・MTP採用数は一致し、全問自然終了、応答中スワップアウト0。CUDA側読み出しは0.423 ms/検証、生成速度は48.62 tok/s。この1回は保存済みOFFよりも低速で、全体速度の上昇は小さい。ログは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-mapped-input-20261125/automatic/`。

##### MI50のカーネルで共有RAMから活性値を読む試作

`codex/rocm-mi50-mapped-input-read` の試作時は `GGML_SCHED_HIP_MAPPED_INPUT_READ=1` で有効にした。適格な固定3幅の活性値3×2,560 FP32を、gfx906のコピー用カーネルで共有ピン留めRAMから既存のMI50 VRAM領域へ書き込む。RTX側の直接書き込みと、すでにHIP側にもマップした領域が使える場合に限る。活性値30,720 BのH2D API発行を1回省き、同じストリームにコピー用カーネルを1回発行する。PCIe上を通る活性値のバイト数は同じ。Expert IDとルーター重みは従来の非同期H2Dを使い、後続のExpert演算はVRAMの活性値を読む。形状・アラインメント・マッピングが条件に合わなければ従来のH2Dを使う。

RTXの書き込み完了と、MI50が共有RAMを読み終える前の上書き防止には既存の転送元・転送先待ちを使う。コピー用カーネルを従来のH2Dと同じHIPストリームに投入するため、後続の演算との順序も維持する。試作時は既定OFFで、サーバー終了時の `packed HIP MTP3 mapped input read` に発動件数とバイト数が出た。

2026-11-25、形状判定修正後の `126eb3a05` 相当のビルドで、固定5問をOFF→ON→ON→OFFと実行。固定3幅・単一バンク・Expert直接DMA・両方向の共有RAM直接書き込み・HC down Split-Kを共通にした。Shared Expertの先行発行は両条件でOFF。各ペアは同じコンテナ内でサーバーだけ再起動した。コンテキスト2,048、生成上限128、`--cache-ram 0 --ctx-checkpoints 2`。GPUプロファイラーなし。

| 指標 | 通常H2D | MI50カーネル読み込み |
| --- | ---: | ---: |
| 生成（tok/s、時系列で各2回） | 48.71 / 48.50 | 49.55 / 49.87 |
| 生成（tok/s、総トークン数÷総生成時間） | 48.61 | 49.71 |
| 本体検証（ms/回） | 42.81 | 41.77 |
| RTX→MI50の入力発行にかかったホスト時間（ms/検証） | 0.246 | 0.163 |
| 活性値のH2Dをカーネル読み込みに置き換えた回数（各試行） | 0 | 12,912 |

ONは生成+2.28%、本体検証−1.04 ms。差の方向は両ペアで一致。全4回で各640生成ID・本文・MTP採用366/532が一致し、サーバー終了コード0。ONは各試行の適格12,912件すべてに発動し、読み込み量は396,656,640 B。経路のカウンターはウォームアップ込み。発行時間はホスト側の計時で、SDMAとカーネルのデバイス上の実時間は未比較。初版のONは実際のROCm側のテンソル形状 `[2560,1,3,1]` を許可せず全件フォールバックしたため集計から外した。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-mapped-input-read-20261125/` の `retry02` と `retry03`。

###### Shared Expert先行発行との併用

修正前は `GGML_SCHED_HIP_SHARED_OVERLAP=1` と `GGML_SCHED_HIP_MAPPED_INPUT_READ=1` を指定し、残りの設定を揃えた固定5問を1回実行。生成50.22 tok/s、本体検証41.21 ms/回（266回）。全640生成ID・本文・MTP採用366/532が読み込み単独と一致し、サーバー終了コード0。

Shared Expert先行発行は12,105件、RTXから共有RAMへの直接書き込みは807件で、MI50の読み込みも適格807件すべてに発動した。ウォームアップ込みの実3位置269回では、1検証48層のうち45層が先行発行と通常H2D、3層が直接書き込みとMI50の読み込み。MI50→RTXの直接書き込みは12,105件で維持した。先行発行の層ではRTX側の実行グラフが `after_shared` になり、元の `split->graph` に限定した直接書き込みから外れる。両フラグは同時に起動でき、対象層は分かれる。

先行発行単独の過去2回合算49.96 tok/sと近い。今回の併用は1回なので、速度差の再現性は未確認。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-mapped-input-read-coexist-20261125/`。

`301422f6d` では、活性値を生成するRTXノードが `after_shared` に含まれる場合、専用のCUDA Graph IDで後半を記録し、共有RAMへの直接書き込みを有効にする。既存のバッファ適格条件と読み書きの同期を再利用する。先行発行だけONの場合や任意の部分グラフには、新しい経路を適用しない。

修正後は両方ON・同じ固定5問を同一コンテナ内でサーバーを再起動して2回計測した。各回ともShared Expert先行発行12,105件、先行発行後の直接書き込み12,105件、MI50の読み込み12,912件。ウォームアップ込みの各269検証で48層すべての活性値H2Dを置き換えた。戻り直接書き込み12,105件、640生成ID・本文・MTP採用366/532は従来と一致。ビルド・ランナー・両サーバーの終了コード0。

生成は51.08、50.62 tok/s、合算50.85 tok/s。本体検証は合算40.62 ms/回（532回）。修正前の1回と比べて生成+1.25%、本体検証−0.59 ms/回。両回で修正前を上回ったが、修正前1回との別ビルド比較。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-mapped-input-read-coexist-v2-20261125/`。

###### Routerの先行D2Hと戻り側H2Dの非同期化

固定3幅の通常構成ではMI50の共有RAM読み込みとShared Expert先行発行を使う。試作時は、この構成から次の2つをそれぞれ独立したフラグで比較した。

| 試作 | ON | 動作 |
| --- | --- | --- |
| RTX側のRouter先行D2H | `GGML_SCHED_HIP_MTP3_EARLY_ROUTER_D2H=1` | RTXのグラフ投入直後、同じ計算ストリームにExpert IDとルーター重みのD2Hを積む。活性値は引き続きRTXのカーネルが共有RAMに書く。Routerの転送先は活性値と重ならない共有RAMの範囲。次の受け渡しにある既存のRTX同期でCPUとMI50が読み始める前の完了を保証する。 |
| MI50→RTXの戻りH2D | `GGML_SCHED_HIP_MTP3_ASYNC_RETURN_H2D=1` | MI50の共有RAMへの書き込み完了後、RTX計算ストリームにH2Dを積む。後続のRTX演算はストリーム順序で待つ。次のCUDA同期か、共有RAMを上書きする直前のCUDAイベント待ちで、入力の寿命を守る。 |

試作時は両方とも既定OFF。適用回数はサーバー終了時の `packed HIP MTP3 early router D2H` と `packed HIP MTP3 async return H2D` に記録した。

2026-11-25、同一ビルド `06db10c3d`・固定3幅・単一バンク・Expert直接DMAで固定5問を各条件1回測定した。採用済みのShared Expert先行発行とMI50の共有RAM読み込みは全条件ON。生成上限128、コンテキスト2,048、`--cache-ram 0 --ctx-checkpoints 2`。同じコンテナでサーバーだけ再起動し、GPUプロファイラーは使っていない。

| 起動条件 | 生成 tok/s | 本体検証 ms/回 | RTX→MI50の転送元同期 / D2Hのホスト時間 ms/回 | 戻りH2Dのホスト時間 ms/回 |
| --- | ---: | ---: | ---: | ---: |
| 2試作OFF | 50.81 | 40.45 | 13.418 / 0.468 | 0.548 |
| 両方ON | 51.24 | 40.30 | 13.912 / 0.134 | 0.133 |
| Router先行D2HだけON | 50.76 | 40.63 | 13.692 / 0.135 | 0.529 |
| 戻りH2DだけON | 51.29 | 40.22 | 13.659 / 0.463 | 0.133 |

全4回とも完走し、640生成ID・本文・MTP採用366/532、本体検証266回が一致した。Shared Expert先行発行12,105件とMI50の共有RAM読み込み12,912件を維持。先行D2Hは各ONで12,912件（3,098,880 B）が発行・利用され、戻りH2Dは各ONで12,105件に適用された。追加の戻り領域再利用待ちと、対象経路内のフォールバックは0。件数はウォームアップ込み。

先行D2H単独ではD2Hのホスト時間が0.333 ms/回短くなり、直後の転送元同期が0.274 ms/回増え、生成速度はほぼ同じだった。戻りH2D単独は今回の4条件中で最速だが、基準との差は約0.94%。ホスト時間は同期完了または非同期の発行までを測るため、GPU上のコピー所要時間は未比較。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-mtp3-handoff-abcd-20261125/`。

戻りH2Dだけを採用し、共有RAMを使う既存の固定3幅の非同期戻りに組み込んだ。Router先行D2Hの実装と専用フラグを削除した。採用済みのMI50読み込みと戻りH2Dの試作フラグも廃止し、試作時のフラグ名と結果は上に残した。

`0ba97262c` の増分ビルドで、旧試作フラグ3つを環境から除いて固定5問を1回実行。全問完走し、生成は51.51 tok/s、本体検証40.02 ms/回。戻りH2D試作単独の回と640生成ID・本文・MTP採用366/532が一致した。Shared Expert先行発行12,105件、MI50の読み込み12,912件（うち先行発行後12,105件）、戻りH2D12,105件。戻りの追加待ちとフォールバックは0。ビルドとサーバー終了コードは0。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-mi50-mapped-input-read-adopted-20261125/`。

##### 直接書き込み採用後のデコード時間の内訳

RTX→MI50の逆方向の試作は [共有RAMへのRTX側直接書き込み](#共有ramへのrtx側直接書き込み) を参照。

専用フラグ削除後の通常実行は固定5問で、APIのプロンプト処理が計3.766秒、生成が13.670秒。サーバー内の計時では本体検証11.883秒（276回、43.056 ms/検証）、プリフィル3.335秒、ドラフト1.161秒、catch-up 0.569秒、単位置デコード0.040秒。APIのタイマーとサーバーフェーズの開始・終了時刻は計測位置が異なる。

フラグ削除前でも同じ直接書き込み経路が動いたNsightとrocprofの同時トレースを使用し、実3位置273回をホスト時刻でそろえて計算した。GPU演算を両GPUで区間化し、どちらも演算していないコピー区間と、演算もコピーもない区間を分離した。表の行は重複しない。GPU演算の同時実行は計測区間内では観測されなかった。コピーにはROCmのコピー用カーネルも含む。

| 実3位置の本体検証の内訳（ms/検証） | 従来トレース | 直接書き込み |
| --- | ---: | ---: |
| RTX演算 | 15.840 | 15.766 |
| MI50演算 | 12.414 | 12.410 |
| 両GPUの演算と重ならないコピー | 12.187 | 11.146 |
| 両GPU・DMA非活動のうちGPU間受け渡し内 | 3.907 | 2.887 |
| 両GPU・DMA非活動のうち受け渡し計時外 | 9.404 | 9.167 |
| 本体検証の壁時計 | 53.751 | 51.376 |

RTXの最長カーネル群は量子化行列ベクトル積 `mul_mat_vec_q`（9.330 ms/検証）、次いで `mul_mat_vec_f`（2.569 ms）。同じカーネル名を使うRTX内の投影を含み、どのテンソル・モデル演算の寄与が大きいかはこの集計では未区分。MI50の上位はIQ2_S gate/up＋SwiGLU 4.386 ms、IQ4_NL down 3.762 ms、IQ3_XXS gate/up＋SwiGLU 2.745 ms。

Expert tupleの4種の実サイズをrocprofのコピー記録から照合した。GPU計算と重ならないExpert H2Dは9.106 ms/検証、両方向のExpert tupleコピーの和集合は9.433 ms/検証。通常実行のExpert H2D完了待ちは第1〜5問で8.89、4.24、3.56、16.15、2.82 ms/検証。第4問のExpert直接転送量は約193 MiB/検証、第5問は約35 MiB/検証。第4問の待ちは6回のOFF/ON比較でも14.85〜15.73 ms/検証で、直接書き込みの両条件で再現した。ホスト待ちはコピーや非活動区間と重なるため、表に加算しない。

全体の平均を詰める観点では、RTXの量子化行列ベクトル積をモデルの投影・量子型別に照合するのが次の切り分けになる。第4問の遅れを詰める場合はExpert H2Dの転送量・上位層を追う。GPU間の受け渡し計時外の非活動9.167 msのうち3.415 msはホストの同期APIに含まれ、残りの内訳は今回の区間情報では特定していない。解析スクリプトとJSONはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-hip-mapped-return-ab-20261125/adopted/`。

##### 受け渡し計時外の9.167 msを再集計

上と同じ273回の本体検証で、両GPUのカーネル、DMA、コピー用GPUカーネルの和集合を引き、GPU間受け渡し計時内も除いた区間を使用。CUDA/HIPのAPIと重なる時間を下表の順で割り当て、入れ子のAPIの重複を除いた。APIの時間は各呼び出し全体ではなく、該当の空白と重なった部分。

| 区分 | ms/実3位置検証 |
| --- | ---: |
| 同期API（うち `hipStreamSynchronize` 3.340） | 3.415 |
| 起動・Graph実行管理API（うち `cudaGraphLaunch` 2.567） | 2.858 |
| 転送・memsetのAPI | 0.400 |
| イベント・デバイス切り替えとその他API | 0.150 |
| CUDA/HIP API外 | 2.343 |
| 合計 | 9.167 |

元の計測はMI50→RTXの直接書き込みを有効にした時点。RTX→MI50直接書き込みとSplit-Kの採用後は、下記のホスト処理区間を追加して計測した。解析スクリプトとJSONはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-verify-idle-20261125/`。

###### 現行版でホスト処理区間も計測

2026-11-25に `c11a0c157` で固定5問を1回計測。正式採用設定、固定3幅、単一バンク、直接DMA、両方向の直接書き込み、HC down Split-Kを有効にした。5問とも完走し、全640生成ID・本文・MTP採用366/532は同じ128トークン上限のSplit-K通常実行と一致。ウォームアップを除く実3位置266回で、本体検証は51.660 ms/回、両GPU・DMAの非活動時間は12.238 ms/回（受け渡し内2.856、外9.382）。受け渡し計時外の中央値は7.812、p95は19.768 ms/回。

| 受け渡し計時外の非活動が重なったホスト処理 | ms/実3位置検証 | 内訳 |
| --- | ---: | --- |
| RTXグラフ投入 | 3.070 | 主に `cudaGraphLaunch` 2.640 |
| MI50 Expert重みの準備（`host_weight_copy`） | 4.141 | 同期API 3.317、転送API 0.351、CUDA/HIP API外 0.466 |
| CPUバックエンドのグラフ実行呼び出し | 0.963 | CUDA/HIP API外 |
| MI50グラフ投入 | 0.320 | うち起動・Graph管理API 0.188 |
| グラフ入力の設定・確保・構築 | 0.342 | ホスト側の `graph_inputs` 0.203、`graph_allocate` 0.101、`graph_build` 0.038 |
| 重み以外のコピー準備 | 0.372 | 両GPU向けの `nonweight_copy` |
| その他の記録済み区間 | 0.153 | デコード準備、コールバックなど |
| ホスト区間マーカー外 | 0.020 | うちCUDA/HIP API外 0.010 |
| 合計 | 9.382 | 丸めにより行の合計は一致しない場合がある |

APIで再集計すると同期3.398 ms（うち `hipStreamSynchronize` 3.322）、起動・Graph管理2.961 ms、転送・memset 0.410 ms、イベント・その他0.205 ms、CUDA/HIP API外2.408 ms。MI50の重み準備にある同期が最大で、RTXのGraph投入が次に大きい。CUDA/HIP API外は、主にCPUバックエンドの実行呼び出し0.963 msと、MI50の重み準備0.466 msに重なる。これらは両GPUとDMAが非活動だった区間との交差であり、API呼び出し全体の時間やCPUが実際に走った時間、削減可能な時間までは示さない。CPUバックエンド内の演算別内訳や、Expert重み準備内で同期を呼ぶ箇所ごとの内訳も未計測。

採取時は `GGML_SCHED_HIP_VERIFY_STAGE_TRACE=/results/verify-host.csv` を指定する。計測後に `/results/verify-host.csv.flush` を作り、未キャッシュの短い追加リクエストを発行してからプロファイラーを停止する。この追加リクエストは集計範囲外。CSVはウォームアップを含む269グラフ・100,116行で、欠落報告は0。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-verify-idle-attribution-20261125/retry02/capture-01/`、集計は上記解析ディレクトリの `current-outside-stages.json`。

###### Expertコピーコールバック直前のMI50同期

`ggml_backend_sched_compute_splits()` は活性値とルーター入力をMI50側に発行した後、ホスト常駐重みの処理を `ggml_backend_sched_copy_input()` に渡す。共通処理は入力領域の上書き保護のため宛先バックエンドを待ってから `sched_copy_experts` を呼ぶ。固定3幅の単一コピーでスケジューラのイベントがない場合、その待ちはMI50の計算ストリームの `hipStreamSynchronize` になる。直前に発行した現層の入力コピーもここで完了する。コールバック内のExpert転送完了待ちや、次のRTXスプリットがExpert演算結果を待つ同期は別箇所。

上と同じ実3位置266検証について、ROCmの `host_weight_copy` 12,768区間の先頭5 µs以内に始まり、その区間内で終了した最初の `hipStreamSynchronize` を抽出した。12,180件で、API呼び出し全体は3.212 ms/検証。そのうち0.481 msはMI50のH2Dまたはコピー用カーネルと重なり、2.730 msは受け渡し計時外かつ両GPU・DMAが非活動の区間にあった。前節の重み準備内の同期API全体3.317 msのうち約82%。呼び出し位置はコード順と時刻で推定した。コールスタックは未取得で、古いビルドの時間を現行版の値に外挿しない。集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-verify-idle-20261125/pre-callback-sync.json`。

現行の正式採用設定の固定5問では、ルーターIDのホストコピー13,344件、MI50からのフォールバック読み戻し0。コールバックのCPU側でIDを読み、転送対象を選ぶ処理にはMI50の入力完了を待つ依存がない。入力領域やスロット表用のピン留め領域を再利用する前の保護と、別ストリームで投入するExpert転送の依存は残る。改修を試すなら、固定3幅の該当コールバックでホスト側のID取得・選定を先に行い、GPU側の依存は入力・領域再利用・別ストリーム間に分けて待ちを置く。後段への待ち移動も含め、現在の全採用設定で必要な完了待ちと生成速度を比較する。

###### Expert選定をMI50同期より前に行う試作

試作ブランチ `codex/rocm-expert-callback-wait` では `GGML_SCHED_HIP_MTP3_DEFER_EXPERT_CALLBACK_WAIT=1` を使った。固定3幅、単一バンク、Expert直接DMAでホストにRouter IDのコピーがある場合に、MI50のストリーム待ちをコールバックの内側に移す。前の昇格の確定が残っていなければCPU側のExpert枠選定後、確定が必要な場合はRouter IDの取得後かつ昇格の確定前に待つ。GPUへのExpert重み・スロット表の書き込み前には待ちを終える。対象外やRouter読み戻しへのフォールバックでは従来の順序を使う。

終了時の `packed HIP MTP3 Expert callback wait` は、コールバック前・後の待ち、選定後まで移せた回数、待ちの前に実行したホスト側の時間を記録する。OFF条件でも `LLAMA_EXPERT_PROFILE_CALLBACK=1` で同じ集計を出せる。待ちを移した後も同期APIの呼び出しそのものは残る。

2026-11-25に同じビルド `17f7487dc` でOFF→ON→ON→OFFを実行した。固定3幅・コンテキスト2,048・固定5問・生成上限128、単一バンク・直接DMA・Shared Expert先行発行・採用済みの共有RAM受け渡しを揃えた。同じコンテナを維持してサーバーだけ再起動。GPUプロファイラーは使わず、コールバック計時は両条件ON。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 生成 tok/s（各2回） | 50.55 / 51.14 | 51.49 / 51.64 |
| 生成 tok/s（トークン数÷総生成時間） | 50.84 | 51.57 |
| 本体検証 ms/回（各532回） | 40.58 | 40.04 |
| 対象のMI50同期 µs/呼び出し | 39.17 | 31.70 |
| コールバック内へ待ちを移した回数（各試行） | 0 | 12,912 |
| うちExpert選定後まで移した回数 | 0 | 7,540 |

ONで生成+1.43%、本体検証−0.55 ms/回。ONの残り5,372件は昇格の確定を先に行う条件で、Router IDの取得後に待った。対象外のフォールバックは0。同期の集計はウォームアップを含み、各試行の269回×48層で等しく比較した。同期呼び出しのホスト経過時間は48層あたり1.88→1.52 ms。ONで同期前に実行できたホスト処理は平均1.14 µs/層で、同期区間の減少全体をCPU処理との重なりには帰属できない。デバイス内の待ち内訳はこのA/Bでは採っていない。

全4回の640生成ID・本文・MTP採用366/532が一致し、Shared Expert先行発行と共有RAM受け渡しも従来どおり発動した。生ログと集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-expert-callback-wait-abcd-20261125/`。

同じバイナリのハッシュを照合し、同じ5問をON→OFFでさらに3組実行した。各回で出力640 ID・本文・MTP採用366/532が初回と一致。ONは毎回12,912件で待ちを移し、7,540件はExpert枠の選定後、フォールバック0。測定済みの5組中4組でONの生成が速く、追加3組の差は小さい。条件を揃えた測定で小幅な改善の傾向を確認したため採用する。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 追加3回の生成 tok/s | 51.38 / 51.31 / 51.54 | 51.46 / 51.72 / 51.25 |
| 追加3回合算の生成 tok/s | 51.41 | 51.48 |
| 追加3回合算の本体検証 ms/回 | 40.13 | 40.09 |
| 全5回合算の生成 tok/s | 51.18 | 51.51 |
| 全5回合算の本体検証 ms/回 | 40.31 | 40.07 |
| 全5回の対象MI50同期 µs/呼び出し | 35.37 | 32.08 |

生成速度の差は追加3回で+0.13%、全5回で+0.65%。追加試行のログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-expert-callback-wait-repeat-20261125/`。採用版は試作専用フラグを廃止し、既存の `GGML_SCHED_HIP_ASYNC_INPUT=1` を使う適格な固定3幅で自動適用する。

`458d50f26` の増分ビルドで試作フラグを環境から除き、固定5問を再実行した。待ちの移動12,912件（選定後7,540件）、フォールバック0。出力とMTP採用366/532が比較時と一致し、生成51.46 tok/s、本体検証39.93 ms/回。ビルドとサーバーは終了コード0。ログは追加試行ディレクトリの `adopted/`。この変更を `codex/rocm-integrated-test` に統合する。

###### 次層Router予測を待ってからMI50へ渡している

Qwen4expの固定3幅では、現層のFFN入力に次層Routerの重みを掛け、SoftmaxとTop-Kで先読み候補を作る。この分岐を現層FFNより先に `ggml_build_forward_expand()` で展開しており、現層の活性値と正規RouterをMI50へ渡すCUDAスプリットに予測演算も入る。入力バッチはRTXの計算ストリーム全体を同期するため、予測の完了も待つ。一方、通常設定では現在層のMI50グラフを投入した後のコールバックで初めて予測IDを読み戻し、次層用のExpert先読みを発行する。投入前に必要なRouter IDは現層の正規Routerが出したID。

既存の両GPUトレースの実3位置266検証を再集計。RTX→MI50の転送元完了までを層ごとに区切ると、最終層以外の12,502区間は512出力・256スレッドのF32行列ベクトル積が予測→正規の順に2回、最終層266区間は1回。うち12,495区間で1回目と2回目の間に同じCUDAストリーム上のSoftmaxとTop-Kも照合した。照合できた予測カーネルは平均0.727 ms/検証（行列積）、0.069 ms（Softmax）、0.477 ms（Top-K）で、計1.272 ms。そのほぼ全量がRTX→MI50の転送元待ちと重なった。名前を埋め込んだ専用トレースは未取得で、グラフ順と起動形状・ストリームで識別した。古い採用構成の再集計であり、現行版で削減を実測した時間ではない。集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-verify-idle-20261125/next-router-path.json`。

試作する場合は、今層の正規Routerと活性値を先に渡し、現在層のMI50計算の投入直後にRTXで予測グラフを発行する。遅延した予測が読むRTX活性値を上書きから保護し、現層のCUDA Graphと予測グラフのキャプチャ識別を分ける。評価対象は検証時間、MI50の開始時刻、予測カーネルとMI50計算の重なり、次層までに間に合った先読みと出力。Softmax省略を試す場合はスコアを使わない設定だけを対象にし、丸めで同順位になる可能性があるのでTop-K IDを照合する。

確認用ブランチは `codex/rocm-defer-next-router`。試作時は `GGML_SCHED_HIP_MTP3_DEFER_NEXT_ROUTER=1` で有効にした。既存の非同期HIP入力を使う固定3幅で、現層から参照されない次層予測の5ノードをRTXスプリット末尾へ移し、現層MI50のExpertグラフ投入後に別のCUDA Graphとして発行する。アロケーターにだけ依存を追加し、予測の入力と中間領域をその時点まで保持する。通常のShared Expert先行発行、マップ済み受け渡し、予測の計算式を維持。早期の予測読み戻しが必要な経路は、未投入の予測を先に発行できる。

2026-11-25、ビルド `ed617e912` でOFF→ON→ON→OFFを実行。固定3幅・コンテキスト2,048・固定5問・各128トークン、単一バンク・直接DMA、共有RAM受け渡し、Shared Expert先行発行、Expertコールバック待ちの移動は共通。GPUプロファイラーなし、同じコンテナを維持してサーバーだけ再起動した。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| 生成 tok/s（各2回） | 51.58 / 50.92 | 52.73 / 52.74 |
| 生成 tok/s（全トークン÷全生成時間） | 51.25 | 52.74 |
| 本体検証 ms/回 | 40.28 | 38.87 |
| RTX→MI50の転送元待ち ms/検証 | 13.64 | 12.33 |
| 次層先読みヒット（各試行の平均） | 5,845.5 | 5,762.5 |
| Expertの通常H2D（各試行の平均） | 12,013.5 | 12,096.5 |

生成+2.90%。全4回で5問完走、640生成ID・本文・MTP採用366/532が一致した。ONは各12,643件（47層×ウォームアップ込み269検証）の予測を現層MI50への投入後に発行し、早期に発行するフォールバックは0。Shared Expert先行発行12,105件、MI50共有RAM読み込み12,912件、RTXへの非同期戻り12,105件は維持。通常H2Dが平均83件増え、先読みヒットは平均83件減った。転送元待ちの数値はホスト計時。投入順は発動カウンターで確認し、両GPUが実際に同時実行した時間の新規トレースは採っていない。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-defer-next-router-ab-20261125/`。

先読みヒットの減少は、予測の正解数より、需要転送優先のキューが締め切りまでに発行できた数で説明できる。先読みを開始した層数は全回9,701で、最初の発行後にキューへ残した件数も全回11,887。最初のバッチでは最大2件を先行投入し、後続を発行するのは直前の転送が完了した場合だけ。次層で正規Router IDを得た時点で未発行の候補をキャンセルする。ONでは予測の計算と読み戻しが現層Expert投入後に移り、後続を発行できた件数は各試行平均921→594.5。キャンセルされた候補のうち実際に必要だった件数は平均2,663.5→2,746.5（+83）。「先読みヒット＋必要だった未発行候補」は4回とも8,509件。個々の予測IDを全件照合した値ではないが、集計上はヒット減83件が必要だった未発行候補の増加83件と対応する。先読みを発行済みのヒットでも完了イベントを待つ経路があるため、ここでの差は転送完了済みかどうかではなく、需要処理時点までに先読みを発行できたかどうか。

##### 次層RouterのON追加計測と採用

2026-11-25に同じビルドと固定3幅の固定5問でONを2回追加した。今回のONは合算し、OFFには同一ビルドの保存済み2回を使った。

| 指標 | 保存済みOFF 2回 | 追加ON 2回 |
| --- | ---: | ---: |
| 生成速度 (tok/s) | 51.25 | 53.13 (+3.67%) |
| 本体検証 (ms/検証) | 40.28 | 38.58 |
| RTXからMI50への転送元待ち (ms/検証) | 13.64 | 12.31 |
| 先読みヒット (件/試行) | 5,845.5 | 5,756.0 |
| 需要H2D (件/試行) | 12,013.5 | 12,103.0 |

追加2回の生成速度は53.07、53.20 tok/s。両方とも5問を完走し、640生成ID・本文・MTP採用366/532がOFFと一致した。各回とも12,643件を現層MI50投入後に発行し、早期フォールバックは0。先読みヒットが減っても本体検証と生成速度の改善が再現したため、対象構成での標準動作として採用し、試作フラグは廃止した。ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-defer-next-router-on-repeat-20261125/`。

##### Strata再利用ブランチの採用と計測結果

試作ブランチは `codex/rocm-iq3-strata-reuse`（`1811c5559`）、分岐元は `codex/rocm-integrated-test` の `302422e6c`。RTX 4070 Ti＋MI50のQwen3.8 Flash Next UD-IQ3_XXS、固定3幅・単一バンク・直接tuple DMAを対象にした。各行の速度はその施策の対照との比較。実モデルの固定5問は会話KVを再利用し、主にコンテキスト4,096・生成上限512で試験した。

| 施策 | 試験または通常起動のフラグ | 実測と判断 |
| --- | --- | --- |
| IQ3_XXS Strata | `LLAMA_HIP_GFX906_IQ3_STRATA_MODE_FILE` / `IQ3_STRATA=on` | 採用。単体130.58→105.96 µsでビット一致。実モデルのgate/upは2.809→2.545 ms/検証、生成57.36→59.91 tok/s。別の実行間で生成IDとMTP採用が変動。 |
| IQ2_S Strata | `LLAMA_HIP_GFX906_IQ2_STRATA_MODE_FILE` / `IQ2_STRATA=on` | 採用。Q8_1入力共有を維持した単体163.15→122.16 µsでビット一致。過去のIQ3_XXSのみONの3回合算58.91に対し両型ONは59.95 tok/s。別ビルド・別セッション。 |
| 次層Router予測IDのピン留め読み戻しと完了待ちの後回し | `LLAMA_EXPERT_HIP_MTP3_NEXT_ROUTER_READBACK_MODE_FILE` / `NEXT_ROUTER_READBACK=on` | 採用。ピン留め読み戻し単体は1.919→1.877 ms/検証。後回し比較は本体31.881→31.587 ms/検証、生成60.17→61.36 tok/s。 |
| 順位付きTop-10 | `LLAMA_CUDA_NEXT_ROUTER_TOP10_MODE_FILE` / `NEXT_ROUTER_TOP10=on` | 見送り。RTX単体11.12→8.30 µs、本体31.733→31.733 ms/検証。 |
| Expertスロット表の圧縮 | `LLAMA_EXPERT_HIP_MTP3_COMPACT_SLOT_MAP_MODE_FILE` / `COMPACT_SLOT_MAP=on` | 見送り。表の転送量は約89%減ったが、生成61.86→62.00 tok/s。 |
| 先読みヒット時のD2D省略 | `LLAMA_EXPERT_HIP_MTP3_PREFETCH_IN_PLACE_MODE_FILE` / `PREFETCH_IN_PLACE=on` | 見送り。13,859件・26.29 GiBのGPU内コピーを省いた。生成61.38→61.70 tok/s、追加VRAM 188.93 MiB。 |
| CPU担当Expertのゼロ枠内積省略 | `GGML_HIP_MTP3_SKIP_CPU_ZERO_MODE_FILE` / `SKIP_CPU_ZERO=on` | 見送り。生成61.97→61.99 tok/s、トレースではGPUカーネル合計10.309→10.436 ms/検証、CPU合流待ち0.133→0.171 ms/検証。 |

表の「見送り」のフラグは試作ブランチの再現用。完了待ち後回しの4条件比較に使った `LLAMA_EXPERT_HIP_MTP3_NEXT_ROUTER_DEFER_MODE_FILE`（`NEXT_ROUTER_DEFER=on/off`）は採用時に `NEXT_ROUTER_READBACK` へまとめた。下の各節は試作時の経路と計測を記録する。IQ3_XXS・IQ2_Sの単体条件と実モデルの出力・速度は[Strata比較メモ](../research/expert/rocm-iq3-strata-reuse-20261126.md)を参照。

統合版 `c3c0f3c7f` のCUDA/HIP増分ビルドと、採用3項目をONにした第1問の動作確認は終了コード0。固定3幅の実モデルで生成上限の64トークンまで実行し、IQ2_SとIQ3_XXSのStrataカーネル両方を確認した。次層Routerの読み戻しはウォームアップ込み1,504件が後回し経路で完了し、期限切れとフォールバックは0。これは適用経路の確認で、固定5問の速度と品質評価には上記の元ブランチの比較を使う。[統合版の動作ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-integrated-adopted-only-smoke-20261127/session-batch-01)

##### 次層Router予測IDのピン留め読み戻し

予測計算を現層Expertの投入後に発行する既存の順序を維持する。試作対象は固定3幅の通常Top-10予測ID（30個のI32、120 B）。RTX側のピン留め受信枠へD2Hを発行し、同じストリームに記録した完了イベントをホストで待ってから候補選定に渡す。読み戻しの対象外では既存経路を使う。受信枠の再利用はコピー完了後とし、モードは同じサーバーのリクエスト間に切り替える。

比較は `codex/rocm-iq3-strata-reuse` の同じビルドで、固定3幅・単一バンク・直接DMA・次層先読み・CPU Expert自動配分・IQ2_SとIQ3_XXSのStrataなど採用設定を共通にする。独立した固定5問の会話で、D2H発行時間と完了待ちの合計、本体検証時間、先読みヒットの件数と検証あたりの値を比較する。CPUがイベントを待つ時間には、先行するRTX処理の残りとD2Hが含まれ得る。

`LLAMA_EXPERT_HIP_MTP3_NEXT_ROUTER_READBACK_MODE_FILE` に `NEXT_ROUTER_READBACK=on` または `NEXT_ROUTER_READBACK=off` を記載する。未指定時はOFF。`LLAMA_EXPERT_HIP_NEXT_ROUTER_PROFILE=1` で `packed expert HIP next Router readback` のモード別集計を終了時に出す。ONの発行時間にはイベント記録、待ち時間にはイベント待ちと120 Bのホストコピーが含まれる。`demand_tuples` は先読みヒットを含むGPU側の補充対象、`hit_tuples` はそのうち先読みから補充した件数。会話スロットの消去はトークンキャッシュを消し、Expertの昇格状態は持ち越すため、比較順を逆にした新規サーバーでも測る。

Lunaが同じ増分ビルドで、各順序につき同一サーバー内のOFF→ONとON→OFFを比較した。Qwen3.8 Flash Next UD-IQ3_XXS、4K、各回答上限512、固定5問、会話KV再利用、IQ2_SとIQ3_XXSのStrata、CPU Expert自動配分、次層先読み、catch-up統合を維持。各モードで計測前に8トークンを生成して会話スロットを消去した。本体検証と生成は5問のみ、読み戻しとヒットは各モードの短いウォームアップ（3検証）を含む。全20回答がEOSで完走し、応答中のスワップアウト0。両サーバーとビルドの終了コード0。生成IDと本文は対の全問で異なった。

| 順序・モード | 発行 ms/検証 | 完了待ち ms/検証 | 読み戻し計 ms/検証 | 本体 ms/検証 | 先読みヒット / 補充対象 | 生成 tok/s | MTP採用 / 提案 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF→ONのOFF | 1.908 | 0.023 | 1.931 | 32.909 | 8,894 / 15,069 | 58.17 | 677 / 1,082 |
| OFF→ONのON | 0.105 | 1.765 | 1.870 | 31.852 | 4,774 / 7,713 | 60.67 | 690 / 1,090 |
| ON→OFFのON | 0.113 | 1.771 | 1.884 | 32.859 | 9,284 / 15,942 | 59.85 | 715 / 1,094 |
| ON→OFFのOFF | 1.885 | 0.021 | 1.906 | 31.913 | 4,624 / 7,520 | 61.02 | 661 / 1,038 |
| OFF 2回合算 | 1.897 | 0.022 | 1.919 | 32.422 | 13,518 / 22,589 | 59.54 | 1,338 / 2,120 |
| ON 2回合算 | 0.109 | 1.768 | 1.877 | 32.356 | 14,058 / 23,655 | 60.26 | 1,405 / 2,184 |

ONの対象51,606回はすべてイベント経路で完了し、フォールバック0。読み戻しのCPU時間は合算で0.042 ms/検証短縮。大部分はAPI内の待ちからイベント待ちへ移った。2回目の会話は両順序でGPU側の補充数が減り、生成が速かった。先読みヒットは合算12.68→12.80件/検証、GPU側の補充対象に対する割合は59.84→59.43%。本体検証の差は0.065 ms/回で、速度差とヒット数の差を試作単独に帰属できない。通常起動は既定OFFを維持する。[OFF→ONの記録](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-readback-ab-20261126/session-batch-01) · [ON→OFFの記録](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-readback-reverse-ab-20261126/session-batch-01)

###### 公開実装を参考にした次の候補

- 最初に測るのは、予測IDの生成そのもの。固定3幅の通常予測は3行×512 logitsをSoftmaxに通し、`ggml_argsort_top_k` で512件を全ソートしてTop-10を切り出す。この形状では既存CUDA `ggml_top_k` も、確認した実装の条件ではbitonic全ソートとD2Dを使う。vLLMのwarp内Top-Kのように、必要な10件だけを順位付きで生成する候補を現行の同一logitsで比較する。まずSoftmaxを維持し、通常のscore mode 0でTop-10のIDと順位を照合する。Softmax省略は独立した比較とし、丸めで同点になる場合も確認する。現行の後段発行は5ノードの形を識別条件にしているため、短縮版でもMI50投入後に発行されることを確認する。旧266検証で予測の行列積0.727、Softmax 0.069、Top-K 0.477 ms/検証。後段発行後の別トレースで予測グラフ全体は1.35 ms/検証。現在の本体検証から削減できる時間は、MI50との重なりや先読みの締め切りに依存する。[vLLMのルーティングカーネル](https://github.com/vllm-project/vllm/blob/main/csrc/moe/topk_softmax_kernels.cu) · [旧トレース](#次層router予測を待ってからmi50へ渡している)
- 次に、D2Hの発行とIDの消費を分ける。公開版ProMoEの一経路ではピン留めCPUバッファへコピーしてイベントを記録し、別の予測ワーカーが完了を待って転送の優先度付きキューへつなぐ。現行のホストは発行直後に待つので、ワーカーを導入する前に、既存スケジューラの進行点でイベント完了を照会する範囲を測る。最初の先読み1〜2件の発行が遅れるとヒット数が落ち得る。予測完了、D2H完了、先読み初回発行、次層の需要コピーの時刻を比較し、同じGPUタイムラインで本体に露出する待ちを分ける。8枠の上限、実ミス優先、原本と受信枠の再利用条件を維持する。試作と再計測は未実施。[ProMoEのコピーとイベント](https://github.com/promoe-opensource/promoe/blob/022f8b22dc11c5fdfbbcee831f6628c14bccf6dd/src/cpp_worker/predictor.cpp#L469-L471) · [ProMoEのワーカー](https://github.com/promoe-opensource/promoe/blob/022f8b22dc11c5fdfbbcee831f6628c14bccf6dd/src/cpp_worker/worker.cpp#L6-L22) · [CUDAイベントAPI](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

###### 順位付きTop-10と完了待ち後回しの試作

固定3幅、通常の予測score mode 0、次層Routerの後段発行を対象にする。二つの試作を別々のライブフラグで切り替える。

- **順位付きTop-10。** Softmaxの結果から各位置の10件だけを取り出す。現行の予測IDと順位、同点時の順序を維持する。正規Routerとスコアを読む予測モードは従来経路。CUDA Graph再利用時もON/OFFが正しく反映され、予測の後段発行が維持されることを確認する。単体では同じ入力を使い、出力とカーネル時間を比較する。
- **読み戻し完了待ちの後回し。** 現層投入後に既存のピン留め読み戻しを発行し、既存のホスト進行点で完了を確認して次層の先読みを発行する。実ミスが優先される順序、8枠の上限、GPU・ホスト受信枠を再利用する条件を維持する。予測が締め切りに間に合わない場合も需要コピーで計算を続ける。適用・完了・遅延の件数と、読み戻しCPU時間を確認する。

実モデルは採用設定とピン留め読み戻しを共通にし、固定5問で両方OFF、Top-10のみ、完了待ち後回しのみ、両方ONを比較する。Expert昇格状態の持ち越しを考慮して、別の新規サーバーで順序を反転させる。本体検証、生成速度、MTP採用、先読みヒットと期限切れを記録する。改善を確認した経路は既存の読み戻しフラグに統合する。

RTX 4070 Tiの単体試験では、通常入力、同点、非有限値の3ケースそれぞれで従来のbitonic全ソートと30個の順位付きIDが一致した。通常入力は従来のソートのみ11.12 µsに対して8.30 µs。従来の `CONT`、Softmax、D2Hはこの時間に含めない。[単体試験](https://github.com/kamuiun-source/llama.cpp/blob/1811c5559/fork-docs/scripts/check-cuda-next-router-top10.cu) · [生ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-two-flags-ab-20261126/top10-fixture.log)

同じ増分ビルドの固定3幅で、両試作OFF→Top-10→完了待ち後回し→両ONと、その逆順を別の新規サーバーで実行した。固定5問、4K、生成上限512、会話内KV再利用、既存のピン留め読み戻しと両型Strataなどの採用設定は共通。全40応答完走、スワップアウト0。両サーバーは終了コード0。順方向のランナーはTop-10適用ログがサーバーにつき1回だけ出る設計を各条件で検査して誤って終了コード1になったが、全20応答と集計ログは保存済み。逆順では検査を修正した。

| 試作条件 | 本体 ms/検証 | 生成 tok/s | MTP採用 / 提案 | 先読みヒット / 補充対象 | 読み戻しCPU ms/検証 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 両方OFF | 32.184 | 59.30 | 1,330 / 2,156 | 12,987 / 21,555 | 1.860 |
| Top-10のみ | 31.590 | 61.02 | 1,410 / 2,244 | 9,503 / 15,102 | 1.804 |
| 完了待ち後回しのみ | 31.299 | 61.48 | 1,409 / 2,236 | 9,626 / 15,593 | 0.133 |
| 両方ON | 31.876 | 61.23 | 1,438 / 2,226 | 13,641 / 22,541 | 0.145 |

本体と生成は各5問の合算。読み戻しCPU時間はD2H／イベントの投入、即時待ち、後続の照会と終了時の待ちを合算し、先読み候補の処理は含めない。この時間とヒットのカウンターは各条件の8トークンのウォームアップも含む。条件によってExpertの暖まり方、生成ID、採用数が異なるため、Top-10の効果は他方のフラグをまたいで比較する。4つの順番にON/OFFを同数含めた集計では、Top-10のOFF→ONで本体31.733→31.733 ms/検証、完了待ち後回しのOFF→ONで31.881→31.587 ms/検証、生成60.17→61.36 tok/s。後回しは全105,421読み戻しが先読み締め切り前に完了し、遅延・フォールバック0。後回しのみを既存の読み戻しフラグへ統合する。Top-10は単体の短縮を確認し、実モデルでの本体差が再現しなかったため試作の既定OFFを維持する。[順方向のログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-two-flags-ab-20261126/off-top10-defer-both/session-batch-01) · [逆方向のログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-two-flags-ab-20261126/both-defer-top10-off-retry/session-batch-01)

統合版は元の `LLAMA_EXPERT_HIP_MTP3_NEXT_ROUTER_READBACK_MODE_FILE` だけで後回しを選ぶ。`NEXT_ROUTER_READBACK=on` は適格な固定3幅でイベントの照会を後続進行点に回し、対象外でピン留め受信が利用できる場合は即時イベント待ちへ戻る。`NEXT_ROUTER_READBACK=off` と未指定は従来の読み戻し。後回し専用の実験フラグは廃止した。RTXのTop-10は独立した試作フラグで、通常の起動はOFFのまま。

統合後にLunaが増分ビルドし、元のモードファイルだけを渡して、同一サーバーでON→OFFを切り替えた。固定3幅・最初の2問ずつがEOSで完走し、ONは11,233件すべて完了待ち後回し、期限切れ・フォールバック0。OFFは11,609件を従来方式で読み戻し、ピン留め・後回し0。本試験はライブ切り替えの確認で、採用評価には上の逆順比較を使う。[統合後の動作ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-two-flags-ab-20261126/consolidated-readback-smoke/session-batch-01)

出力本文では、4条件×両順序の40応答と統合確認の4応答に文字化け・途中打ち切りは見つからなかった。第4問のPythonコードは8回答で同一で、与えられたデータの平均60 ms・27 ms、改善率55%を計算する。待ち後回しのみの2回答は説明文で「約50 ms短縮、約47%」「52 ms、27 ms、48.08%」と誤った。第5問は各条件で要約の4項目を維持した。一対の比較で生成IDと会話履歴が変わったため、説明文の誤りを読み戻しの変更に帰属できない。

###### Astraの実装レビュー

`7e2c6d835` の静的レビューでは、予測IDの取り違えやD2H完了前の受信枠再利用につながる不具合は通常経路で見つからなかった。D2Hとイベントは同じCUDAストリーム、締め切りでは未処理予測を破棄、グラフ終了時は未完了コピーを待つ。先読み転送を利用する場合も、実需の層とExpert IDで照合する。

- `cudaEventQuery` の成功以外を一律に未完了とするため、CUDAエラーと通常の未完了をログ上区別できない。`cudaErrorNotReady` だけを未完了とし、その他のエラーを報告する余地がある。実測で該当エラーは確認していない。
- `applied` は後回しした読み戻しを発行した件数で、先読み計画に間に合った件数は `ready - deadline_ready`。期限切れがある比較では別々に扱う。
- 先読み済みのExpertはCPUへの割り当て候補から除外されるため、転送の発行時刻によってCPUとMI50の演算分担が変わり得る。Strataはその確定済みスロット表を使う。第4問が分岐した地点で演算分担やlogitsが変わった証拠は得られていない。Top-10の実験ファイルを渡すとOFFでも切り替えに備えた割り当て依存が入り、ファイル未指定とメモリ配置が異なる可能性がある。今回の4K確認はTop-10のファイルを渡していない。

###### 4K入力での日本語出力確認

2026-11-27、統合後のビルドで固定3幅、読み戻しON、Top-10ファイル未指定、両型StrataとCPU Expert自動配分ON。実入力4,049トークン、コンテキスト上限8,192、生成上限1,024。普段の対話テンプレートで `enable_thinking=false` を渡した。487トークンでEOS、プリフィル238.12 tok/s、生成52.57 tok/s、MTP採用265/442。読み戻しの後回しはウォームアップ込みで10,528/10,528件、期限切れ・フォールバック・応答中スワップアウト0。

日本語の要約本文は改行込み663字。Wi-Fi相談の状況、疑う原因、確認手順、改善の判断方法を含み、作業は未実施として記述し、計算例を実測から区別した。文章の崩れや途中打ち切りはなかった。計算例の追記では「52.0 ms、27.0 ms、約48.1%」と答え、前平均と改善率を誤った。正解は60 ms、27 ms、55%。この試行はONのみで、数値誤りの原因は切り分けていない。生トークン列で行った先行試行は `<think>` が本文に現れ、上限512で止まったため、日本語評価には対話テンプレートを通した再実行を使った。再実行ランナーは終了時カウンターをサーバー停止前に検査して終了コード1。その後のサーバー停止ログでONと実適用件数を確認した。[再実行の本文と計時](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-japanese-4k-20261126/chat-template/measured-response.json) · [サーバーログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-next-router-japanese-4k-20261126/chat-template/server.log)

###### 読み戻しOFFの固定5問を3回

2026-11-27、同じ統合済みバイナリ、`NEXT_ROUTER_READBACK=off`、Top-10未指定、固定3幅、コンテキスト上限4,096、温度0、生成上限512。1台のサーバーで各回の前に8トークンのウォームアップと会話スロット消去を行い、会話内のKVは再利用。修正後のランナーとサーバーは正常終了し、15応答すべてEOS、応答中スワップアウト0。初回のランナーは簡易確認の2問制限が残っていたため、この集計には含めない。

第4問のPythonコードは3回とも同一で、正しい60 ms、27 ms、55%を計算する。説明文の数値は1回目が「52.00 ms、27.00 ms、48.08%」、2回目は数値の記載なし、3回目が「約50 ms短縮、約47%改善」。前回の後回しONのみの2試行と同じ誤りがOFFでも出た。固定5問で同じ誤りが発生するため、読み戻しONを必要条件とする説明は成り立たない。今回の3回と4,049トークン入力の1回は入力条件が異なり、長文でのON/OFFの誤答率は比較していない。生成は順に59.23、62.35、61.77 tok/s。[OFFの3回分の回答とログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-readback-off-five-question-3x-20261127/retry/session-batch-01)

###### 固定3幅のExpertスロット表を圧縮する試作

単一バンク・直接tuple DMAで、正規Routerの30ルートに対応する物理スロットを、昇格とCPU Expertの確定後に既存コールバックで並べる。従来は512要素のマップを転送し、MI50の `GET_ROWS` で30ルートを引く。試作は30要素と、必要なら既存のStrata用30要素を送る。非同期入力のスプリット判定、CPU行きのゼロ枠、IQ2_SとIQ3_XXSのStrata、次層先読みと非同期昇格を維持する。対象外とOFFでは従来の表を使う。モード切り替え後にも古いグラフや別形式の表を読まないことを確認する。

同じ固定3幅の採用設定で、同一ビルド・同一サーバーの固定5問をON/OFF比較する。スロット順序、経路発動件数、転送バイト、非同期入力とStrataの維持、生成と本体検証、MTP採用、完走を確認する。

`LLAMA_EXPERT_HIP_MTP3_COMPACT_SLOT_MAP_MODE_FILE` に `COMPACT_SLOT_MAP=on` または `COMPACT_SLOT_MAP=off` を記載する。未指定時は既定OFF。GPUグラフの `GET_ROWS` とスケジューラ依存は維持し、対象ノードをON時だけHIPの連続コピーカーネルに切り替える。Strataの対応表はON時に先頭30要素の直後へ置く。ホスト上の3ケース（別Expert・重複・CPUゼロ枠）で従来の引き直し結果とStrata対応表が一致した。既存の表の割り当てサイズは維持する。

2026-11-27にLunaが同じ増分ビルドでOFF→ON、別の新規サーバーでON→OFFを計測した。各条件は同一の固定5問、4K・上限512、固定3幅、CPU Expert自動配分、IQ2_S・IQ3_XXSのStrata、次層Router読み戻しなど採用設定を共通にした。両順序ともサーバーとランナー終了コード0、全20応答がEOS、応答中スワップアウト0。最初のビルドは既存CMakeキャッシュと異なるDockerパスを指定して失敗し、通常のマウントに戻した増分ビルドで成功した。

| 順序 | OFF生成 tok/s | ON生成 tok/s | OFF本体 ms/検証 | ON本体 ms/検証 |
| --- | ---: | ---: | ---: | ---: |
| OFF→ON | 60.35 | 62.89 | 32.464 | 31.343 |
| ON→OFF | 63.33 | 61.07 | 31.184 | 32.199 |
| 両順序合算 | 61.86 | 62.00 | 31.802 | 31.757 |

同じ実行位置同士でOFFとONを組み合わせると全5問の生成ID・本文が一致した。各モードの合算生成は2,522トークン、MTP採用1,427/2,182で同じ。第4問のPythonコードは4試行とも同一。第2会話の説明文に出た誤値（52 ms、27 ms、48.08%）も、同じ実行位置のONとOFFで一致した。2回目の会話はいずれの順序でも速く、合算での本体差0.046 ms/検証、生成差0.14 tok/sは小さいため、試作は既定OFFを維持する。

両ON合算で全48層、52,656件をすべて非同期で発行し、同期経路・フォールバック0。従来形式で同じ件数を送ると114,026,568 Bのところ、圧縮後は12,505,800 B（約89.0%減）。スロット表の転送バイトは終了時集計で、HIPカーネル起動回数は各層1回のまま。スロット表のGPU上のコピー実時間だけを分離した計測は行っていない。[OFF→ON](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-compact-slot-map-ab-20261127/session-batch-01) · [ON→OFF](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-compact-slot-map-ab-20261127/mirror/session-batch-01)

###### スロット表の詳細トレース

同一バイナリ・設定で固定5問を同一サーバーでOFF→ON。`LLAMA_EXPERT_PROFILE_CALLBACK=1` のCPU計時、rocprofv3のHIP API・GPUカーネル・メモリコピー・ROCTxを記録した。実3位置の527／564検証をリクエスト時刻に照合し、4,364境界の時計照合でホスト区間外への最大残差196 ns。スロット表を送る48個のピン留め送信元をOFFの2,048／2,168 B H2Dから特定し、ONの120／240 Bは同じ送信元に絞った。コピーをHIP APIの相関IDで対応付けると、計時できた全件がHIPランタイムのコピー用GPUカーネルだった。一般の120 B Router入力は対象外。

| 区間 | OFF | ON | 集計対象 |
| --- | ---: | ---: | --- |
| ホストの表作成＋コピー発行 | 0.235 ms/検証 | 0.223 ms/検証 | 5問、527／564検証 |
| 表のHIP API | 3.05 µs/層 | 2.86 µs/層 | 第1〜3問、353／368検証 |
| 表のGPU転送 | 5.79 µs/層 | 4.76 µs/層 | 第1〜3問、353／368検証 |
| 表を消費するGPUカーネル | 4.30 µs/層 | 3.25 µs/層 | 第1〜3問、353／368検証 |
| GPU転送＋表消費の実行時間 | 0.484 ms/検証 | 0.384 ms/検証 | 第1〜3問、各検証48層 |
| Strata gate/up＋SwiGLU | 6.280 ms/検証 | 6.299 ms/検証 | 5問、各検証47層 |
| 需要Expert H2Dのホスト完了待ち | 2.389 ms/検証 | 1.131 ms/検証 | 5問、527／564検証 |

第1〜3問の表のGPUコピー・消費はいずれも全48件/検証を照合した。表の転送量は約89%減ったが、同じ層あたり1回の転送と1回のルックアップ／連続コピー起動が残る。削減はそれぞれ約1 µs/層で、合わせて0.100 ms/検証。CPUの計時はGPUの実行と重なるため足さない。後続のStrataカーネル時間はほぼ同じ。トレース時の本体34.999→32.987 ms/検証では、先に走ったOFFのほうが需要Expert転送待ちが長かった。速度評価は逆順を含む非プロファイル計測31.802→31.757 ms/検証を使う。試作は既定OFF。

全10応答はEOS。先行のトレースはON側のウォームアップでStrataの初回ログを再要求して停止したため除外。再計測は全応答後にrocprofの終了出力が30秒の待機上限を超え、ラッパー終了137。CSVは出力済み、復旧したSQLiteのHIP API引数がON末尾で欠けたため、GPU転送の比較は両条件の第1〜3問に限定した。ホストとGPUカーネルは全5問を計時した。[層別タイミングCSV](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-compact-slot-map-profile-20261127/retry/slot-map-layer-timing.csv) · [集計JSON](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-compact-slot-map-profile-20261127/retry/slot-map-timing-summary.json) · [ホスト計時](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-compact-slot-map-profile-20261127/retry/slot-map-host-timing.jsonl)

##### 先読み済みのExpert枠を直接使う試作

固定3幅・単一バンク・直接DMAで、次層先読みのヒットにかかるMI50内コピーを対象とする。従来の経路はRAMからMI50の共有先読みバンクへ転送し、ヒット時にその層の重みバンクの仮置き枠へコピーする。スロット表の圧縮はOFF、次層Routerの読み戻し、CPU Expert自動配分、StrataのIQ2_SとIQ3_XXSは有効にして比較する。

生成トレースでは13,488層のうち13,337層で既存の仮置き30枠が埋まっていた。各層に直接参照用の物理枠を2つ追加し、全体の先読み上限は8件に維持する。直接参照枠でヒットした場合は、従来の仮置き枠選定を使い、選んだ枠と先読み済みの物理枠を交換する。gate/up/downは交換後の同じ物理番号を使う。残りの先読みヒットは従来のD2Dで補充する。比較用にモードファイルを指定した場合は、両条件で同じメモリ配置を使う。

転送完了まで計算を順序付け、仮置きから外れた物理枠は先行の読み取りや書き戻しが済んでから再利用する。通常の5問で生成速度、本体検証時間、MTP採用数、出力、先読みヒットのうち省けたD2D件数・バイト数を確認する。

試作は `LLAMA_EXPERT_HIP_MTP3_PREFETCH_IN_PLACE_MODE_FILE` に `PREFETCH_IN_PLACE=on` または `off` を書いてリクエスト間で切り替える。未指定時は枠を追加しない。試作時の追加は48層合計198,109,440 B（188.93 MiB）で、計測ログのMI50空きは560 MiBだった。再利用イベントが未完了の枠には書き込まず、従来の共有先読み枠へ送る。消費側は従来どおり必要な先読みの完了イベントを待つ。ホストの物理枠割当3ケースと、CUDA/HIPの増分ビルドを通した。

計測は `adb0c2042` 相当の同一バイナリで、Qwen3.8 Flash Next UD-IQ3_XXSとQ8_0のMTPドラフト、単一バンク、固定3幅、コンテキスト4,096、生成上限512。各条件で8トークンのウォームアップを行い、スロットを消去してから固定5問を会話KV再利用ありで実行した。各ペア内ではサーバーを再起動せず、ペア間だけ起動し直した。プロファイラーによるGPUコピー時間の計測は含まない。

| 実行順 | モード | 生成 tok/s | 本体検証 ms/回 | MTP採用 | 直接参照 | D2D件数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OFF→ON・1回目 | OFF | 60.22 | 32.569 | 686/1,054 | 0 | 8,792 |
| OFF→ON・2回目 | ON | 62.99 | 31.324 | 741/1,128 | 5,067 | 0 |
| ON→OFF・1回目 | ON | 60.36 | 32.402 | 686/1,054 | 8,792 | 0 |
| ON→OFF・2回目 | OFF | 62.50 | 31.493 | 741/1,128 | 0 | 5,067 |
| 2回合算 | OFF | 61.38 | 32.013 | 1,427/2,182 | 0 | 13,859 |
| 2回合算 | ON | 61.70 | 31.844 | 1,427/2,182 | 13,859 | 0 |

両順序で同じ実行位置の5問すべての出力本文・トークンIDが一致した。20応答すべてEOS。既存のスワップ使用がある状態で、計測中のスワップアウトは0。両ペアの先読みH2D総量は同一で、ONの先読みヒットが省いたD2Dは合計28,223,625,600 B（26.29 GiB）。枠再利用イベントが未完了で従来バンクへ回った件数は0。終了時カウンターには各条件のウォームアップも含む。全体の差は生成+0.52%、本体検証−0.168 ms/回。追加VRAMと速度差を踏まえ、試作は既定OFFのまま。[OFF→ONログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-prefetch-in-place-ab-20261127/session-batch-01) · [ON→OFFログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-prefetch-in-place-ab-20261127/reverse/session-batch-01)

###### 先読みD2DのGPU実時間と同期待ち

同じバイナリ・固定3幅・スロット表圧縮OFFの固定5問を、同一サーバーでOFF→ONの順にrocprofv3で計測した。実3位置の本体検証は527／564回。HIP APIの転送方向・バイト数・共有先読みバンクの送信元アドレスからD2Dを抽出し、相関IDでMI50のGPUコピー用カーネルに対応付けた。OFFの8,644件は全件照合でき、ONは0件。ROCTxの4,364境界とホスト時計の照合で、最大残差は176 ns。

| 区間 | OFF（ms/検証） | ON（ms/検証） |
| --- | ---: | ---: |
| 先読みヒットD2DのGPU実行 | 0.117 | 0.000 |
| うちMI50の計算カーネルと重ならない時間 | 0.117 | 0.000 |
| うちホストのストリーム同期内にあった時間 | 0.116 | 0.000 |
| D2DのHIP API発行 | 0.047 | 0.000 |
| D2DのGPU実行とAPI発行の時間区間の和集合 | 0.163 | 0.000 |
| 先読みヒット層のホスト転送完了待ち全体 | 1.395 | 0.565 |
| うちホスト同期開始後に先読みH2Dの完了が残っていた時間 | 0.147 | 0.171 |

D2DはMI50のExpert計算と同じストリームで、GPU上の合計61.577 ms、中央値6.72 µs/件。うち61.336 msがホストのストリーム同期中だった。表の「うち」の行はD2D実行時間と重複する。APIとGPUの和集合は観測したD2D関連活動の長さであり、GPU重複を含むシステム全体の短縮時間は通常実行の比較を参照する。RTXの同時活動は今回のトレースに含まない。

ONもRAMからの先読みを待つイベントを維持する。ヒット層のストリーム同期全体には需要H2Dとランタイムの待ちも含まれ、ヒット層数は6,875→4,270に変わった。OFF→ONの同一プロセス内比較では後半にExpertキャッシュが温まる。加えてプロファイラー計測のON第2〜5問でホスト全体のスワップアウトが7,488ページ（29.25 MiB）発生したため、この待ち全体の差はD2D単独に帰属しない。

通常計測の両順序で本体検証は32.013→31.844 ms/回（差0.168 ms）。約26 GiBは各2回を合算した累計で、削ったのは帯域の高いMI50のVRAM内コピー。D2Dと発行の実効規模が1検証あたり約0.16 msだったことは、通常実行の生成差約0.5%と整合する。[集計JSON](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-prefetch-in-place-profile-20261127/expert-d2d-summary.json) · [検証別の対応ログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-prefetch-in-place-profile-20261127/expert-d2d-per-verify.jsonl)

10応答はすべてEOS。rocprofはCSVとSQLiteの出力を完了したが、終了処理でサーバーが残ったためコンテナを停止した（サーバーの終了コード137）。この計測の件数は終了時集計に依存せず、応答中に確保できたトレースから算出した。

##### CPU担当ExpertのMI50ゼロ枠内積を省く試作

固定3幅・単一バンク・直接DMAでCPUへ割り当てたExpertは、MI50のスロット表からゼロ重みの枠を参照する。MI50ではゼロ枠についてもgate/up・SwiGLUとdownを実行する。試作ではCPU担当と判定できたルートにゼロを書き、重みの読み出しと内積を省く。CPU側の計算、合流、通常Expertの計算順序は維持する。スロット表圧縮と先読みヒットのD2D省略をOFF、次層先読みとCPU Expert自動配分をONにした固定5問で比較する。

対象はIQ2_S／IQ3_XXSのStrata gate/up、IQ4_XSのgate/up、IQ4_NLの短縮復号down、Q2_0のdown。対象の固定3幅スロット表にゼロ枠の物理番号を明示する。ON時に該当する出力行をすべてゼロで更新して、後段の加算に渡す。有限値の入力を前提とし、ゼロ重みとの積でNaNが出る入力では旧経路と挙動が変わり得る。`GGML_HIP_MTP3_SKIP_CPU_ZERO_MODE_FILE` の `SKIP_CPU_ZERO=off/on` をリクエスト間で読み、切り替えた場合は対象のHIP Graphだけを再構築する。未指定時は既定OFF。

`be9e108a9` をCUDA/HIPで増分ビルドし、Qwen3.8 Flash Next UD-IQ3_XXS、固定3幅、コンテキスト4,096、生成上限512、会話KV再利用ありの固定5問を両順序で計測した。各ペア内は同一サーバーで、条件を切り替えた後に同じ8トークンをウォームアップし、スロットを消去して計測した。ほかの採用設定を揃え、GPUプロファイラーは使っていない。

| 実行順 | モード | 生成 tok/s | 本体検証 ms/回 | MTP採用 |
| --- | --- | ---: | ---: | ---: |
| OFF→ON・1回目 | OFF | 60.47 | 32.584 | 686/1,054 |
| OFF→ON・2回目 | ON | 63.02 | 31.373 | 741/1,128 |
| ON→OFF・1回目 | ON | 60.93 | 32.283 | 686/1,054 |
| ON→OFF・2回目 | OFF | 63.43 | 31.120 | 741/1,128 |
| 2回合算 | OFF | 61.97 | 31.827 | 1,427/2,182 |
| 2回合算 | ON | 61.99 | 31.812 | 1,427/2,182 |

同じ実行位置同士で、全5問の本文・トークンIDが一致した。全20応答はEOSで、スワップアウトは0。ONで対象5経路の起動をログに確認した。各モードとも52,656層のスロット表でCPUゼロ枠は26,679ルート（約1.69%、ウォームアップ込み）。このカウンターはホストで選んだルート数。個別GPUカーネル時間は未計測。合算の生成差は+0.04%、本体検証差は−0.015 ms/回で、試作は既定OFFのまま。[OFF→ONログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-skip-cpu-zero-ab-20261127/session-batch-01) · [ON→OFFログ](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-skip-cpu-zero-ab-20261127-mirror/session-batch-01)

###### ゼロ枠省略の量子型別GPU時間とCPU合流待ち

固定3幅・同じ採用設定・通常の固定5問を、`750d981d1` のrocprofv3カーネルトレースと応答別CPU Expert統計で計測した。先読みD2D省略とスロット表圧縮は両方OFF。最初と2番目の会話ではExpertキャッシュと出力が異なるため、OFF→ONとON→OFFの同じ実行位置を組み合わせた。前半527・後半564回の実幅3の本体検証で、各検証のgate/up＋SwiGLUとdownを全48層照合した。両モードとも計1,091回、同じ実行位置の本文・生成IDは一致し、MTP採用も1,427/2,182で一致した。

| GPUカーネル | 1検証あたりの起動 | OFF ms/検証 | ON ms/検証 | ON−OFF ms/検証 |
| --- | ---: | ---: | ---: | ---: |
| gate/up＋SwiGLU IQ2_S | 26 | 3.690 | 3.809 | +0.118 |
| gate/up＋SwiGLU IQ3_XXS | 21 | 2.543 | 2.502 | −0.041 |
| gate/up＋SwiGLU IQ4_XS | 1 | 0.114 | 0.115 | +0.001 |
| down IQ4_NL | 45 | 3.574 | 3.618 | +0.044 |
| down Q2_0 | 3 | 0.387 | 0.392 | +0.005 |
| 合計 | 96 | 10.309 | 10.436 | +0.127 |

IQ2_Sのゲート側は前半3.649→3.724、後半3.729→3.887 ms/検証。IQ3_XXSは前半2.513→2.472、後半2.571→2.529 ms/検証。IQ2_SのカーネルはAPIの起動形状、VGPR 232、LDS 5,120 Bが同じで、rocprofのScratchは0→24 B。Scratch利用増加は遅くなった候補で、個々の命令の寄与は今回の計測範囲外。IQ3_XXSのVGPR、LDS、Scratchは同一。ゼロ枠省略は起動数を減らさない。

| CPU Expertの指標 | OFF | ON |
| --- | ---: | ---: |
| 合流対象 | 17,992件 | 17,992件 |
| 合流時に待ちが発生 | 1,502件 | 1,928件 |
| 実際の合流待ち | 0.133 ms/検証 | 0.171 ms/検証 |
| うち2 Expert並列の実際の合流待ち | 0.104 ms/検証 | 0.137 ms/検証 |
| MI50の戻り完了をホストが観測した後に残ったCPU計算 | 0.128 ms/検証 | 0.164 ms/検証 |

CPU待ちはウォームアップを除いた応答ごとのワーカー統計の差分。実際の合流待ちとMI50完了後のCPU計算時間には重複がある。待った1件あたりの合流待ちは96.86→96.62 µsでほぼ同じだが、待ちが生じた回数が増えた。プロファイル中の本体検証は33.080→33.200 ms/回。今回の計測で見えた範囲ではGPUカーネル合計とCPU合流待ちの両方が増えた。試作は既定OFF。

全20応答完走、応答中スワップアウト0。両計測のROCTxとホスト時計を各4,364境界で照合し、最大残差は216／330 ns。両ペアでrocprofのCSVを出力した後にコンテナを停止したため、サーバーワーカーの終了コードは137。応答中の型別GPU記録とCPU統計は両方取得できた。[量子型別集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-cpu-zero-quant-profile-20261127/cpu-zero-quant-summary.json) · [CPU合流集計](/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-27/rocm-mtp3-cpu-zero-quant-profile-20261127/cpu-zero-join-summary.json)

##### 統合後の固定3幅の速度とボトルネック

2026-11-25に統合版 `e0daf2012` で、当時の採用設定をすべて有効にした固定3幅・単一バンク・直接DMAを再計測した。次層Router予測の後段発行、Shared Expert先行発行、HC down Split-Kも有効。通常計測には直前の追加計測とハッシュが同じバイナリを使い、Qwen3.8 Flash Next、同じ固定5問、コンテキスト2,048、各問128トークン上限を維持した。

通常計測は5問完走。生成は合算52.91 tok/s（第1〜5問は44.07、52.76、55.78、54.82、57.38）、APIのプロンプト処理は合算121.18 tok/s（新規444トークン÷3.664秒）。生成640 ID・本文・MTP採用366/532がマージ前と一致し、次層Router予測は12,643件を後段発行、早期フォールバック0。

| 通常計測のサーバーフェーズ | 5問合計 | 1本体検証あたり換算 |
| --- | ---: | ---: |
| 本体検証（266回） | 10,336.54 ms | 38.86 ms |
| ドラフト（266回） | 1,118.57 ms | 4.21 ms |
| catch-up（284回） | 555.07 ms | 2.09 ms |
| 単位置デコード（3回） | 108.93 ms | 0.41 ms |

通常ログのExpert H2D完了待ちは7.58 ms/検証。第4問が16.38 ms、第5問が3.23 msで、設問ごとのばらつきが残る。第4問の生成は54.82 tok/sで、採用84/84によって長い検証時間を補っている。H2D完了待ちはホストの経過時間であり、転送の実時間はGPUトレースで比較する。APIの生成タイマーとサーバーフェーズは計時境界が異なる。

同じビルド・採用設定をNsight Systemsとrocprofv3で同時採取した。別試行のトレースも640生成ID・本文・MTP採用が一致し、順序変更済みのRouter投入をホストマーカーで12,643件確認した。以下はウォームアップを除いた実3位置266検証。同一時刻軸で区間を結合し、各行は重複しない。トレース時は生成44.98 tok/sなので、通常速度には上記の52.91 tok/sを使う。

| 本体検証内の活動 | ms/検証 |
| --- | ---: |
| RTXカーネルのみ（MI50と同時実行していない区間） | 13.24 |
| MI50カーネルのみ（RTXと同時実行していない区間） | 10.20 |
| 両GPUでカーネルを同時実行 | 2.60 |
| どちらのGPUカーネルとも重ならないコピー | 10.76 |
| 両GPUのカーネル・コピーともに非活動 | 8.71 |
| 本体検証の壁時計 | 45.51 |

カーネル区間にはDMAが同時に走る場合がある。MI50の共有RAM活性値読み込みはカーネルに含めた（0.49 ms/検証）。両GPUの同時実行時間はShared Expert先行発行と次層Router予測後段発行を個別には帰属していない。

| 個別の計測箇所 | ms/検証 | 判断 |
| --- | ---: | --- |
| RTXの量子化行列ベクトル積 `mul_mat_vec_q` | 9.32 | 最大のカーネル群。投影別の優先順位には下のQ6_K・Q8_0の集計を参照。 |
| Expert tuple H2Dのうち両GPUカーネルと重ならない区間 | 9.21 | 転送サイズで照合。第4問18.75、第5問4.83。ミス数・転送量を減らせる層が次の調査候補。 |
| MI50のIQ2_S gate/up＋SwiGLU | 4.38 | MI50最大のカーネル群。 |
| MI50のIQ4_NL down | 3.72 | MI50の次点。IQ3_XXS gate/up＋SwiGLUは2.74。 |
| 非活動と重なったMI50のExpert重み準備 | 2.70 | うち同期API 1.76。残存するホスト側の最大区間。 |
| 非活動と重なったRTXグラフ投入 | 1.92 | うち起動・Graph管理API 1.70。 |
| 非活動と重なった重み以外のコピー処理 | 2.46 | MI50側1.86、RTX側0.60。活性値などの処理を含む。 |

固定5問全体ではExpertのミス転送量・待ちを優先する。GPU演算側を詰める場合はRTXの量子化投影、MI50ではIQ2_Sが最大。受け渡し関連の分析は、今回はスケジューラの処理区間と実アクティビティの交差に基づく。前回の方向別詳細ログを無効にして採取したため、受け渡し計時内・外の値とは直接比較できない。生ログと集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-integrated-bottlenecks-20261125/`。

##### CPU Expert統合後の固定3幅の速度とボトルネック

2026-11-26に統合版 `c5e6ac912` で、Qwen3.8 Flash Nextの固定5問を計測した。単一バンク・直接DMA・固定3幅で、採用設定と `SINGLE_MISS_CPU=on` を有効にし、HC down Split-KはOFF。実行コードは試作の最終計測版 `141ea4e05` と一致し、検証済みバイナリをハッシュ照合して再利用した。

通常計測は5問完走。生成640トークンで **53.54 tok/s**、新規プロンプト444トークンで **118.43 tok/s**。MTP採用は352/560、スワップアウトは0。通常ログの平均は本体検証35.82 ms（282回）、ドラフト4.24 ms、catch-up 2.10 ms、Expert H2D完了待ち3.07 ms/検証。CPU Expertの合流待ちはウォームアップを含む285検証で平均0.24 ms。

別実行でNsight Systemsとrocprofv3を時刻同期した。ウォームアップと集計ログ排出用リクエストを除いた実3位置274検証の内訳を示す。生成速度はトレースありで44.83 tok/s、MTP採用357/550。後日の環境照合で、このトレースには通常計測で有効だった次層先読み、非同期昇格、非同期プリフィルの3設定が抜けていたことを確認した。

| 本体検証中の活動（重複なし） | ms/検証 |
| --- | ---: |
| RTXカーネルのみ | 13.35 |
| MI50カーネルのみ | 11.48 |
| 両GPUのカーネルが同時実行 | 1.34 |
| コピーのみ | 6.72 |
| 両GPUのカーネル・コピーともに非活動 | 11.03 |
| 合計 | 43.93 |

カーネル群の最大はRTXの量子化行列ベクトル積（9.51 ms/検証）。MI50ではIQ2_Sのgate/up＋SwiGLU（4.41）、IQ4_NL down（3.81）、IQ3_XXSのgate/up＋SwiGLU（2.77）の順。どちらのGPU計算とも重ならないExpert tupleのDMAはH2Dが3.63、D2Hが1.80 ms/検証。H2Dは第4問で9.75 ms/検証に伸びた。

両GPUとコピーが非活動の時間のうち、ホスト側の区間で重なった時間はグラフ投入4.48、重み以外のコピー処理3.67、Expert重み準備2.39 ms/検証。各区間にはCPU側の処理と完了待ちが含まれる。全5問でまず切り分ける対象はグラフ投入と重み以外の受け渡し。GPU演算単体ではRTXの量子化行列ベクトル積が最大。通常ログのH2D待ちとトレース上のDMA実時間は計測境界が異なる。生ログと再集計用スクリプトはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-bottlenecks-20261126/`。

###### グラフ投入と重み以外の受け渡しの内訳

上の固定3幅・固定5問の同じ274検証を再集計した。ホスト区間、CUDA/HIP API、GPUカーネルとコピーを同一時刻軸で照合した。表は両GPUのカーネルもコピーも動いていない区間だけの平均。重複するAPI区間は集約し、同期APIを優先して分類した。

| 区間 | 合計 | 明示的な同期API | 起動API | コピーAPI | その他のAPI | CUDA/HIP API外 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| グラフ投入 | 4.483 | 0.0004 | 3.569 | 0.003 | 0.113 | 0.797 |
| 重み以外の受け渡し | 3.674 | 1.551 | 0.192 | 0.788 | 0.028 | 1.114 |

単位はms/検証。今回のNsightはCPUサンプリングとコンテキストスイッチ記録を無効にした。同期以外のAPI内およびAPI外はホスト側の経過時間であり、CPUコアが実際に実行していた時間やドライバ内部のブロックとは分離できない。同期API全体の時間にはGPUの先行計算と重なる時間も含まれるため、表には非活動と重なった分だけを載せた。

- グラフ投入の4.483 msはRTX 3.506、MI50 0.446、CPUバックエンド0.531。RTXのうち `cudaGraphLaunch` が3.167 ms。RTXの `graph_submit` に重なる呼び出しは13,134回で、1検証あたり約48回。呼び出し全体の中央値は62.51 µs。再生成系は `cudaGraphInstantiate` 0.096、`cudaGraphExecDestroy` 0.032 ms/検証。優先して確認するのは、ノード単位のトレースを外しても残るリプレイ投入コストと回数。グラフ再生成を減らす優先度は低い。
- RTX行きの受け渡し区間は1.918 ms。同期は0.971 msで、主にMI50側の `hipStreamSynchronize` 0.860 ms。RTX側の `cudaStreamSynchronize` は0.111 ms。MI50の共有RAMへの直接書き込み後も、CPUがExpert補正を加える経路を含め、RTXへ送る前にMI50の出力完了を保証する必要がある。最初の改善候補は、その戻り出力の生成直後に完了イベントを置き、次の利用時に戻り出力だけを待つ方式。HIPストリーム全体の待ちと比較し、直後に待ちが移るだけかどうかを確認する。RAMへの書き込みの可視性、CPU補正、CUDA H2D完了までの枠保護は維持する。このトレースだけでは0.860 msを個々の呼び出し箇所に帰属できない。
- MI50行きの受け渡し区間は1.756 ms。同期は0.581 msで、主にRTX側の `cudaStreamSynchronize` 0.563 ms。RTXとHIPを合わせたコピーAPIは0.520 ms、起動APIは0.192 ms。活性値の共有RAMへの直接書き込みとMI50側の読み出しは既に採用済み。Router IDと重みの先行D2Hも以前に試し、通常経路には採用していない。

再集計スクリプトとJSONはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-integrated-bottlenecks-20261126/` の `analyze-submit-handoff.py` と `submit-handoff-breakdown.json`。

###### CUDA Graph投入の公開事例と候補

直前のトレースを再分類すると、274検証のRTX本体投入で `cudaGraphLaunch` 13,134回（47.93回/検証）、該当する本体スプリットはすべて1回ずつだった。別にRTXのスプリット準備区間で12,052回（43.99回/検証）、中央値19.28 µsを記録した。Shared Expert先行発行がこの区間にある。次層Routerの個別投入回数はこのトレースからは確定していない。GPUのカーネル数とホストからのグラフ起動回数は区別する。

1. **計測負荷を分離する。** CUDA Graphsを有効にしたままNsightを `--cuda-graph-trace=graph` に変え、同じ5問で本体・Shared Expert・次層Routerの起動を区分する。通常実行でも短いホスト計時を集計し、起動APIの分布、本体検証時間、生成速度を確認する。公開例ではCUDA 12.6のAmpereで直列のカーネル専用グラフの再起動は約2.5 µs。今回の62.51 µsの比較対象としては計測条件とグラフ形状が異なる。[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [NVIDIAのCUDA Graph計測](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)
2. **同じRTX側で起動をまとめる。** vLLMの固定形状のFull Decode Graphと部分キャプチャの使い分けを参考にする。この構成では層ごとに実Router IDをCPUが使ってMI50のExpertを準備し、MI50の結果とCPU側で処理したExpertの補正を次のRTX計算に渡す。まず同じMI50計算区間に投入できることを確認したRTX側の補助処理を候補とする。たとえば次層Router予測とShared Expertの入力・出力の寿命が両立する層で1グラフを試し、Shared Expertの先行時間・予測ヒット・本体検証時間を比較する。既存の `GGML_CUDA_GRAPH_CHUNK_SIZE=0` はスプリット内の追加分割を外せるが、今回のRTX本体はすでに1スプリット1起動なので、この変更だけで約48回を減らす見込みは薄い。[vLLMのCUDA Graph設計](https://docs.vllm.ai/en/stable/design/cuda_graphs/) · [NVIDIAの小規模グラフ分割の解説](https://docs.nvidia.com/dl-cuda-graph/latest/troubleshooting/performance-issues.html#too-many-small-cuda-graphs)
3. **リプレイ自体が重ければグラフ形状を確認する。** RTX本体のノード種類、ルート数、ストリーム間イベント、分岐の数をキャプチャ時に数え、不要な依存や別ストリームへの分岐を候補にする。直列化でGPU側の並行性が落ちる場合があるため、ホスト起動時間と本体検証時間を両方測る。 `cudaGraphUpload` は初回を分ける用途を優先する。デバイス起動付きCUDA Graphは単一デバイスで、MI50側のHIP処理とCPU側のルーティングは引き続き別スケジューリングが必要。[CUDA 12.9プログラミングガイド](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#device-graph-launch)

優先は軽い再計測で、投入コストが残った場合に限定してRTX側の補助グラフの統合を試す。GPU間をまとめるための通知方式は、既存の30,720 B単体試験でCPU同期13.88 µs、GPU通知35.51 µsだった。固定3幅でShared Expert先行発行、次層Router後段発行、CPU Expert補正を維持する。

###### グラフ単位トレースの再計測

2026-11-26、固定3幅・単一バンク・直接DMA・CPU Expert自動配分ONの通常設定で固定5問を完走した。採用済みの次層先読み、非同期昇格、非同期プリフィル、Shared Expert先行発行を有効にした。Nsightの `--cuda-graph-trace=graph` とrocprofv3を併用し、ウォームアップとログ排出用の要求を除いた実3位置275検証を集計した。生成640トークン、合算50.21 tok/s、MTP採用354/553、応答中のホストスワップアウト0。通常実行の参考53.54 tok/sとは生成IDとMTP採用数が異なる。

| RTX側の区間 | CUDA Graph起動回数（5問合計 / 1検証） | 起動API中央値（µs/回） | 起動API合計（ms/検証） | 両GPU・DMA非活動との重なり（ms/検証） | GPU上の実行区間（ms/検証） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本体 | 13,177 / 47.92 | 13.17 | 0.669 | 0.268 | 12.75 |
| Shared Expert先行発行 | 12,105 / 44.02 | 6.31 | 0.290 | 0.00034 | 1.19 |
| 次層Router後段発行 | 12,649 / 46.00 | 9.15 | 0.421 | 0.00283 | 1.35 |

起動回数は `cudaGraphLaunch`。再キャプチャ内などの個々のカーネル起動は除く。本体のRTXスプリット投入は49回/検証、次層Routerの個別グラフ投入は47回/検証で、その中のCUDA Graph起動回数を表に示した。Shared Expertと次層Routerは終端ノード名を記録する計測用ラッパーで確認し、そのCSVの最後の検証の一部がバッファに残ったため、全体をカバーするスケジューラの対応区間をCUDA APIと照合した。GPU上の実行区間はグラフ全体の経過時間で、1件を除き起動APIとGPU実行を照合した。補助起動2種類は露出している時間が合計約0.003 ms/検証なので、現状の直列待ち削減を目的とした統合の優先度は低い。

前回のノード単位トレースと同じ旧設定でも、グラフ単位で対照計測した。全5問の640生成ID、テキスト、MTP採用357/550、274検証と本体の13,134起動が一致した。RTXの起動APIは中央値62.51→12.73 µs、合計3.284→0.650 ms/検証。対照のROCmエクスポートは終了処理で途中までとなったため、両GPU・DMA非活動との重なりは算出していない。CUDA側の非活動区間だけを残した値は0.547 ms/検証で、起動API全体の0.650 ms/検証も露出時間の上限になる。旧トレースをグラフ単位の開始〜完了時刻で集計し直しても、前回の3.167 ms/検証は0.000006 msしか変わらなかった。トレース粒度によるGPU活動区間の見え方より、ノード単位トレースによる起動APIの計測負荷が主要因と判断する。

採用設定のグラフ単位測定で残った0.268 ms/検証は前回の3.167 ms/検証の約8.5%。次層RouterとShared Expertの先行実行を維持し、グラフ統合より受け渡し待ちやGPU演算を優先する。生ログ、採用設定の役割別計測、旧設定の対照、再集計スクリプトはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-26/rocm-graph-granularity-20261126/` に保存した。

#### RTXの量子化投影を集計する

LinuxのAda向けビルドで `GGML_CUDA_MMVQ_TRACE=1` を指定すると、RTXのdense MMVQのNVTXに重み名・出力名・量子型・テンソル形状・起動形状が出る。Nsight Systemsは `--trace=cuda,nvtx --cuda-graph-trace=node` で起動時から採取し、SQLiteへエクスポートする。CUDA Graphは再生を継続する。再キャプチャ時だけ実行グラフを作り直し、古いノードIDへの誤対応を防ぐ。通常の速度比較ではこのフラグを外す。

```bash
python3 fork-docs/scripts/report-rtx-mmvq.py "$run_dir/cuda.sqlite" "$run_dir/host-marks.csv" "$run_dir/session.json"
```

3位置の本体検証区間を応答時刻と位相マーカーで照合し、CUDA GraphのノードIDを元のノードまでたどる。直接起動はCUDA APIのcorrelation IDを使う。カーネルの形状もNVTXと照合し、対応付けられない分は別計上する。結果には投影・量子型・形状ごとの回数、1検証あたりの合計、1起動の中央値を出す。

2026-11-25にRTX 4070 TiとMI50で、全採用設定ON・固定3幅・単一バンク・直接DMAの固定5問を同一ビルドで2回実行した。両回とも5問完走、640生成ID・本文・MTP採用358/549は通常版と一致。各273回の実3位置検証で、対象135,681カーネルすべてを照合した（Graph 133,185、直接起動2,496）。トレース時の生成は42.26、42.14 tok/sで、通常版の46.82 tok/sとは計測条件が異なる。 応答中のホスト・コンテナのスワップアウトは両回とも0。コンテナのスワップインは4,317ページ、3,117ページ。

| RTXの対象（ms/検証） | 重みの形状 K × 出力行数 | 1回目 | 2回目 |
| --- | --- | ---: | ---: |
| MMVQ合計 | | 9.326 | 9.321 |
| Q6_K合計 | | 6.696 | 6.694 |
| Q8_0合計 | | 2.630 | 2.627 |
| Q6_K `attn_qkv.weight`（35回/検証） | 2560 × 10240 | 1.754 | 1.753 |
| Q6_K `output.weight`（1回/検証） | 2560 × 248320 | 1.120 | 1.120 |
| Q6_K `attn_gate.weight`（35回/検証） | 2560 × 6144 | 1.044 | 1.044 |
| Q6_K `ssm_out.weight`（36回/検証） | 6144 × 2560 | 1.031 | 1.031 |
| Q6_K `attn_q.weight`（12回/検証） | 2560 × 12288 | 0.695 | 0.695 |
| Q8_0のHC up/down 4投影合計 | 320 × 10240、10240 × 320 | 2.088 | 2.085 |

Q6_KがMMVQの約72%。全対象が3列で、ブロックは32 × 4 × 1。Q6_Kの語彙出力は重み521.47 MBを1回約1.12 msで処理し、重みサイズを時間で割ると約466 GB/s。Q6_KのQKVとgateは約434 GB/s。RTX 4070 Tiの公称504 GB/sに近いが、これは論理量からの換算でDRAMカウンタの測定値ではない。[PNYの製品仕様](https://www.pny.com/file%20library/company/support/product%20brochures/geforce%20graphics/english/consumer-geforce-linecard-03-25-24.pdf)

- **Q6_KのQKV・gateを優先。** 実モデルでは同じ入力から別々に投影し、合計約2.80 ms/検証。既存の結合重み経路があるため、同一量子型の層で重み行を結合してQ8_1入力量子化と起動を共通化する案を確認できる。重みの読み出し量は同じなので、削減対象は入力変換と起動。読み出しと復号の内訳は、QKV・語彙出力の実形状でDRAM/L2カウンタ、発行可能ワープ数、SASSを確認する。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- **Q6_K復号の再移植は不要。** upstream #30517は取り込み済み（`2744e48d1`）。RTX 4090のQ6_Kは公開表の1・2・4・8列でほぼ同速。3列で新しく試すなら、現行のオフセット補正用DP4Aを符号付き8ビットへの展開に置き換え、整数の結果とFP32の加算順を保ってSASSと実時間を比較する。とくに語彙出力で実DRAM帯域が上限に近ければ、復号短縮だけでの改善幅は小さい。[upstream #30517の実装と測定](https://github.com/ggml-org/llama.cpp/pull/30517)
- **Q8_0はHCのupとdownを個別に試す。** 同じQwen3.8向けの公開CUDA実装には、Q8_0の重みとスケールを分離してロードを整列させ、少数トークンの長いKにsplit-Kを使う経路がある。公開測定は別GPU・別形状。今回ならK=10240で出力320、グリッド160のHC downが比較対象。K=320のHC upは別の起動形状で測る。[170hx-qwen-flashの最適化記録](https://github.com/douyamv/170hx-qwen-flash/blob/main/next/docs/OPTIMIZATIONS.md)

両回のNsightレポート、SQLite、位相マーカー、サーバーログと集計JSONはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-mmvq-20261125/retry01/`。

##### Q6_KのQKVとgateをまとめる試作

`GGML_CUDA_QKV_GATE_MERGE=1` でCUDA AdaのQ6_K、K=2560、QKV=10240行、gate=6144行を対象にする。2つのGGUF重みを結合バッファのそれぞれのビューへ直接ロードし、元の重み名と型を保持する。3位置・単一系列で同じF32入力を使うときは既存の結合投影を使い、Q8_1入力変換とMMVQを各1回にする。対応外の型や幅、LoRA、個別の重みスケール・精度指定がある場合は従来の投影を使う。

2026-11-25に全採用設定・固定3幅で同一ビルドのONを2回逐次測定した。両回とも35層の準備と3位置の結合投影選択をサーバーログで確認。対象モデルのRTX重みバッファは両回とも3,816.16 MiBで前回と同じ。5問ずつ完走し、各640生成ID・本文・MTP採用358/549・キャッシュ再利用数は前回と一致した。

| 条件 | 生成 tok/s | 本体検証 ms/回 |
| --- | ---: | ---: |
| 過去のOFF 1回（MI50戻り直接書き込みの採用後） | 46.82 | 43.06 |
| 過去のOFF 3回合算（MI50戻り直接書き込みの採用前、同じ戻り経路で計測） | 47.38 | 42.56 |
| 今回のON 1回目 | 47.60 | 42.30 |
| 今回のON 2回目 | 47.41 | 42.50 |
| 今回のON 2回合算 | 47.50 | 42.40 |

過去3回の生成は47.14〜47.52 tok/s。今回の合算は過去3回の合算比で約+0.3%で、既定OFFを維持する。比較には過去の別ビルドの計測を使用。プロンプト・起動引数・既存設定は採用後のOFFと一致し、今回追加した設定は結合フラグだけ。試行はすべてNsight・rocprofなし。応答中のホスト・コンテナのスワップアウトは両回とも0。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-qkv-gate-20261125/`。

###### 結合ON/OFFの処理別内訳

過去のOFFトレース2回と、同じ固定3幅・固定5問のONトレース1回をNsight Systemsで比較した。プロンプト・起動引数・既存設定を照合し、計測フラグ以外で追加した設定は結合フラグだけ。各回で実3位置273検証を抽出した。ONでは対象MMVQの126,126起動をすべて対応付け、生成640 ID・本文・MTP採用358/549もOFFと一致した。

| CUDAのGPU時間 | OFFの2回平均 (ms/検証) | ON (ms/検証) | ON−OFF |
| --- | ---: | ---: | ---: |
| Q6_KのQKVとgate MMVQ | 2.798 | 3.013 | +0.215 |
| 同じ起動形状 (grid 10 × 3 × 1) のQ8_1入力量子化 | 0.209 | 0.175 | −0.034 |
| 上記2行の合計 | 3.006 | 3.187 | +0.181 |
| GDN gated norm | 0.0394 | 0.0389 | −0.0005 |

対象MMVQは70→35起動/検証。Q8_1量子化の該当形状は207→172起動/検証。結合版では出力2行/ブロックを維持し、グリッド5120 + 3072の2起動が8192の1起動になった。GPU上では入力量子化の削減よりも結合MMVQの延長が大きかった。今回のトレースはDRAM/L2カウンタを採取していないため、結合MMVQが延びた要因は未確定。

通常ログではOFFを過去の同じMI50戻り経路3回、ONを今回の2回とし、各条件で5問の計時を本体検証の合計回数で割った。GPU間の転送元待ちには先行計算が含まれ、下表の待ちは本体検証時間と重なる。

| 通常ログ (ms/検証) | OFF | ON | ON−OFF |
| --- | ---: | ---: | ---: |
| 本体検証 | 42.562 | 42.402 | −0.160 |
| ドラフト | 4.193 | 4.200 | +0.007 |
| Catch-up | 2.043 | 2.053 | +0.010 |
| Expert H2D完了待ち | 6.652 | 6.631 | −0.021 |
| RTX→MI50の転送元待ち | 14.465 | 14.435 | −0.030 |
| MI50→RTXの転送元待ち | 12.165 | 12.071 | −0.094 |

ONの生トレースはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-qkv-gate-trace-20261125/`、通常ログの集計JSONは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-rtx-qkv-gate-20261125/parent-granular-timings.json`。

#### MI50のカーネル時間を集計する

既存のROCTx計測を使い、`host-marks.csv` とrocprofv3のマーカー、カーネル、メモリコピーのCSVを同じ計測ディレクトリに保存する。`verify_submit_3` の開始と `verify_sync_3` の終了の間を本体検証として集計する。プロンプトのプリフィル、RTXのカーネル、MTPドラフトを含めない。

```bash
python3 fork-docs/scripts/report-rocm-verify-kernels.py "$run_dir" --width 3 --json "$run_dir/mi50-kernel-report.json"
```

カーネル別の回数、合計、検証1回あたりの時間、p50、p95、最大値を表示し、JSONに生の名前と起動形状を残す。`copyBuffer` とGPUメモリコピーは演算から分ける。重なったGPU処理を区間の和集合でも表示する。MI50でカーネルやコピーが観測されない区間には、RTXの演算、CPU処理、同期などが含まれる。

2026-11-24に統合版 `85e2ae78a` を再ビルドし、RTX 4070 TiとMI50で固定3幅・単一バンク・直接DMAの固定5問を実行した。5問完走、生成640 IDとMTP採用349/566は保存済み結果と一致。ROCTxの全1,124境界を照合し、実際に3位置を検証した281回を集計した。rocprof有効時の生成は35.14 tok/s。

| MI50の演算 | 主な量子型 | 合計 ms | 1検証あたり ms | 演算時間の割合 |
| --- | --- | ---: | ---: | ---: |
| gate/up＋SwiGLU | IQ2_S、IQ3_XXS、IQ4_XS | 3,337.91 | 11.88 | 69.38% |
| down | IQ4_NL、Q2_0 | 1,204.81 | 4.29 | 25.04% |
| Q8_1入力量子化 | Q8_1 | 146.23 | 0.52 | 3.04% |
| その他 | Expert重み付き加算、行参照 | 122.40 | 0.44 | 2.54% |

個別ではIQ2_Sのgate/up＋SwiGLUが7.03 ms/検証、IQ3_XXSが4.72 ms/検証、IQ4_NLのdownが3.91 ms/検証。IQ2_Sの融合は第1問で150.0 msと123.3 msの長い2件があった（通常の中央値0.232 ms）。この2件を除いてもgate/up＋SwiGLUが演算時間の67.5%で最上位。1検証の壁時計57.36 msのうち、MI50演算区間の和集合17.07 ms、コピー区間の和集合13.77 ms。両者を合わせた区間は28.57 msで、残り28.79 msはMI50で観測された演算またはコピーの外側にあった。

収集に使ったランナー、ROCTxの計測shim、報告JSONと生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-mtp3-integrated-trace-20261124/`。

## Expert原本の連続配置と直接DMAの調査

単一バンクの現行レイアウトは、RAMとVRAMともに各層のdown、gate、upごとに別の量子化テンソルを持つ。RAMは各プレーン212 Expert、MI50は各プレーン300常駐＋30仮置き。各Expertのアドレスは `plane_base + slot * plane.nb[2]`。昇格後は退避した物理スロットを仮置きに回すので、論理的に近いExpertや仮置き枠が物理的にも連続する保証はない。現行のステージングは選ばれたExpertの3面を連続に詰めた後、宛先が異なるため3本のH2Dを同一ストリームへ発行して最後に1回待つ。既存の原本直接転送フラグはステージングのCPUコピーを省くが、3本の発行を維持する。

### 連続コピーにできる範囲

| 配置 | H2DまたはD2Hの発行数と制約 |
| --- | --- |
| 現行の3面、またはRAM側だけExpert単位 | 1 Expertあたり3本。RAMをピン留めすればCPUステージングコピーは省ける。現行の3面は等幅・等ピッチの矩形ではなく、1回の `hipMemcpy2DAsync` で表せない。 |
| RAMとMI50を同じExpert単位に配置 | 1 Expertあたり連続コピー1本。別Expertも、RAMとMI50で同じ順に連続するときに限り1本に結合できる。 |
| MI50の既存プレーン配置を維持して着地用バッファを追加 | PCIe上は1 Expertあたり1本にできるが、MI50内部のscatterで既存の3面へ移す必要がある。同期点と追加メモリトラフィックを含めて比較する。 |

既存8Kキャッシュ再実行のRouter記録では、50検証で1,586 Expert・3,244,083,200 Bをアップロードした。平均1.95 MiB/Expert、61.88 MiB/検証。現行の4,758本を共通配置では1,586本にできる。GPU側の書き込み先だけで連続区間を数えても1,579区間で、プレーンごとの結合では最大21本しか減らない。直接転送で複数Expertをまとめるには、RAMスロットの連続性も必要。

同じ物理スロット内に3面を並べ、各面を独立した量子化テンソルとして同じバッファの異なるオフセットから参照することは、ggmlのバイトストライド表現で可能。MMVQとMMQは `nb[2] / ggml_type_size(type)` をExpertストライドとして渡すため、`nb[2]` は各面の量子化ブロックのバイト数で割り切れる共通値にする。単なる3面サイズの合計を使うと一部の層で切り捨てが起きる。128 B境界も維持する案では、現モデル48層でRAM 167 MiB、MI50 260 MiBの追加パディングと見積もった。実測のVRAM残1,130 MiBを基に収まる可能性はあるが、配置変更後の実機容量は未確認。

最小の設計変更は、生のExpertスロット配列を管理する領域と各プレーンの量子化テンソルの参照を分けること。ローダーはGGUFのプレーン順に読んで、宛先のExpertスロットと面オフセットへ分配する。プレーンの実データ長は別項目に持たせる。現行のロード、compact prefill、退避、書き戻しは `nb[2]` をプレーンの転送バイト数にも使うため、共通ストライドを指定するだけでは隣の面までコピーする。ゼロ初期化と量子化末尾のパディングも共通バッファの所有者が管理し、decode・prefill双方のバックエンド経路で出力を確認する。

### ピン留めと直接書き戻し

ROCm 7.2.1の同じDockerイメージ、通常UID、memlock上限8 MiBで小規模な確認を実施した。匿名mmapの2 MiB・512 MiBと、posix_memalignの64 MiBが `hipHostRegister(..., hipHostRegisterPortable)` に成功し、両端の2 MiBでH2DとD2Hの往復が一致した。比較用の `hipHostMalloc` 64 MiBも成功。過去の実モデルではネイティブの `hipHostMalloc` で20,824,166,400 B（19.39 GiB）を2回確保できた。21 GiB級の `hipHostRegister` は未試行。8 MiBのmemlock値だけで可否は判断しない。前回の全量ピン留めによる直接DMAではCPUコピーがなくなったが、再実行の速度は落ち、完了待ちにばらつきがあった。

直接D2Hで昇格元のRAM枠を再利用するには、その枠を読むH2Dが完了していることを保証する。現在の非同期昇格は退避データを別のピン留め領域に受け、完了後のコピーと所有権更新で整合性を保つ。原本へ直接書く場合も、全データの完了後に所有権を更新する。途中失敗まで吸収するなら、連続のピン留め予備1枠に受けて確定時に枠を交換する方式を候補にする。同期済みの従来配置でも3本の直接D2Hは可能で、双方を共通配置にしたときは1本に減らせる。

全ONのキャッシュ再実行でExpertアップロードのステージングCPUコピーは2.08 ms/検証、H2D発行後の完了待ちは3.76 ms/検証。完了待ちにはストリームの待ちが含まれるので、純粋なDMA時間や削減量として扱わない。共通配置で発行回数は減っても総バイト数はほぼ同じ。設計検証の順序は、実際の量子化と共通ストライドを使う小規模なロード・H2D・推論・D2Hの照合、その後に実モデルで転送量・API発行数・完了待ち・生成速度を確認する。

ピン留め確認、配置長と連続区間の集計はGit外の `/tmp/llama-rocm-expert-tuple-dma-study/`。

### 連続配置の1層試作

`codex/rocm-integrated-test` の `aaeb4676d` から `codex/rocm-expert-tuple-dma` を分けた。統合ブランチには単一バンク固定3幅、非同期化4項目、個別にON/OFFできる試作を含む。

| 作業単位 | 変更範囲 | 確認条件 |
| --- | --- | --- |
| 共通ストライドの実機確認 | 1層のIQ3_XXS gate/upとIQ4_NL down、固定3位置・top-10の小規模な試作。従来のプレーン別領域とExpert単位の領域を同じ重み・入力で照合する。 | MI50の既存演算で結果が一致し、1 Expert分のH2DとD2Hが各1発行で往復する。 |
| 実モデルの起動フラグと転送経路 | 1層で確認した後、ローダー・キャッシュの処理で面の実バイト数とExpertストライドを分け、直接転送を選べるようにする。 | 同じ8K入力で生成、MTP採用、転送量と発行回数、完了待ち、終了時の所有権を比較する。 |

[1層の検証プログラム](../scripts/check-hip-expert-tuple.cpp) は、実モデルと同じ行列形状と量子化型で合成した16 Expertを使う。固定3位置・top-10のMI50実機で、既存プレーン配置と共通ストライド配置のSwiGLU 19,200要素・down 76,800要素がすべてビット一致した。Expertストライドは2,201,472 B、gate/up/downのオフセットは0 / 627,200 / 1,254,400 B。H2D発行は従来48回・34,816,000 Bから連続配置16回・35,223,552 Bとなり、D2H 16回の全データもパディングを含めて一致した。

既存の開発イメージと `build-cuda-hip/bin` のライブラリでコンパイルし、起動時の作業ディレクトリはバックエンドプラグインがある `build-cuda-hip/bin` を指定する。最初にリポジトリルートから起動した試行はプラグインを見つけられず、作業ディレクトリ修正後の終了コードは0。ログと終了コードはGit外の `/tmp/llama-rocm-expert-tuple-dma/`。試作はモデルローダーから独立しており、実モデルでの初期ロード・配置切り替え・動的昇格・速度は次の段階で確認する。

### 実モデルの検証条件

`LLAMA_EXPERT_HIP_TUPLE_DMA=1` を起動時の試作フラグとする。採用済みの非同期化4項目と `LLAMA_EXPERT_HIP_PREFILL=serial` を揃え、以前の4項目ONの8K試行と比較する。生成IDとMTP採用数、物理・論理バイト数、H2D/D2H発行数、初回とキャッシュ再実行の速度を確認する。同じ生成と配置で128 B整列のパディングのみを加えた場合、キャッシュ再実行の検証50回はH2D 1,586本・物理3,271,378,176 Bになる見込み。中断確認は同じサーバーの計測後に行う。

初回の実モデルON試行では原本20,999,600,640 Bのピン留めが成功したが、初回と再実行で生成IDがすべて0になり、MTP採用は0だった。起動だけの検査では全144プレーンのRAM・MI50各3スロットがGGUFの対応バイトと一致。幅512のcompact prefill相当のテストでは、IQ4_NL・Q2_0 down行列の直後に非有限値を表すバイトを置くと、SwiGLUは一致する一方でdown出力が非有限値になった。既存の量子化カーネルはKの末尾を丸めた範囲を参照するため、実モデルでdownの直後に置かれた別プレーンのバイトを読んでいた。

物理配置をgate/upの後にdownが来る順へ統一し、各プレーン末尾にバックエンドの確保サイズから算出したゼロ領域を設けた。初期ロードはペイロードだけを書き、実行時のExpert単位コピーはゼロ領域を含める。修正後は幅512のIQ4_NL・Q2_0でSwiGLUとdown出力が両方ビット一致した。失敗した8Kのログ、小規模な再現とゼロ領域付きの比較はGit外の `/tmp/llama-rocm-mtp3-decode-pipeline/tuple-dma/`。

修正後の8K実モデル試行では、採用済みの非同期化4項目と `LLAMA_EXPERT_HIP_PREFILL=serial` の上に `LLAMA_EXPERT_HIP_TUPLE_DMA=1` を加えた。ピン留め20,999,600,640 B、フォールバック0 B。初回とキャッシュ再実行の各128生成トークンのID・テキストが保存済み基準と一致した。いずれも固定3位置の50検証、MTP提案100件中76件採用。キャッシュ再実行では8,188トークンを再利用し4トークンを評価した。ストリーミングを中断した後も、同じプロセスの回復応答16トークンが基準の先頭16トークンと一致した。

| 指標 | 現行の非同期化4項目ON | 連続配置・直接DMAを追加 |
| --- | ---: | ---: |
| 8K初回の生成速度（tok/s） | 36.42 | 39.97 |
| キャッシュ再実行の生成速度（tok/s） | 44.77 | 47.34 |
| キャッシュ再実行の本体検証（ms / 回） | 48.67 | 46.03 |
| キャッシュ再実行のExpertコールバック（ms / 検証） | 7.25 | 5.01 |
| キャッシュ再実行のステージングCPUコピー（ms / 検証） | 2.08 | 0.00 |
| キャッシュ再実行のH2D発行後待ち（ms / 検証） | 3.76 | 4.83 |

キャッシュ再実行では論理アップロード3,244,083,200 Bと1,586件のExpertミスが一致。H2D発行を3面別々の4,758本から1,586本へ減らし、物理転送量はパディング込みで3,271,378,176 Bだった。昇格480件は各Expertを1本のD2Hで書き戻した。中断と回復を含む全実行でH2D 97,627本、うちcompact prefill 91,400本、D2H 1,721本。非同期昇格が1,709件発行・確定、未処理0件。MI50の空きは1,130→870 MiB。転送の完了待ちは増えたが、CPUコピーを省いたコールバック全体と本体検証の時間は減った。修正後のONを1回計測し、ビルド・コンテナ・停止の終了コードは0。結果はGit外の `/tmp/llama-rocm-mtp3-decode-pipeline/tuple-dma/validation-on2.json`。通常運用では起動設定で直接DMAを有効にする。

### 採用後の固定5問

`codex/rocm-integrated-test` の `00255f3ef` で、[固定5問](../research/dialogue-benchmark-prompts.md) を一つの会話の履歴を保って順に実行した。コンテキスト2,048、生成上限128/問、greedy、シード1234、Q8_0ドラフトの固定3幅、非同期化4項目と直接DMAをON。全5問を実行し終了コード0。入力履歴の切り詰めは0件、各回答は128トークンの上限に達した。第4問は改善率の計算式まで出力し、表示文の途中で止まった。

| 問 | 生成（tok/s） | 生成所要時間（秒） | MTP採用／提案 |
| --- | ---: | ---: | ---: |
| 説明 | 33.40 | 3.80 | 65 / 123 |
| 切り分け | 40.08 | 3.17 | 66 / 121 |
| 計画 | 1.54 | 82.71 | 61 / 131 |
| コード | 41.60 | 3.05 | 84 / 85 |
| 要約 | 47.26 | 2.69 | 73 / 106 |

640トークンを95.42秒で生成し、全5問の合算は6.71 tok/s。MTPは566提案中349採用。第3問以外の4問を参考に合算すると40.28 tok/s。セッションの本体検証で計上されたROCm→CUDAの転送元待ちは83.92秒だった。この指標はMI50の先行計算と同じストリームの戻りD2Hを待つ時間を含む。応答別の測定と発生中のホスト／GPUトレースがなく、第3問の停止原因は特定していない。起動設定には直接DMAを含むが、ログレベル3では個別のExpert転送集計が出なかった。回答とログはGit外の `/tmp/llama-rocm-tuple-dialogue-20261122/`。

### 固定3幅の第1候補棄却

同じビルド・同じ5問で `LLAMA_MTP_LOGIT_TRACE=1` を追加して再実行した。全640生成IDと各ターンのMTP採用数は前回と一致し、終了コードは0。2候補を出した281回のうち、第1候補を採ったのは205回、第1候補を棄却したのは76回。第1候補を棄却した全回で、本体は生logitの1位を選んだ。

| 問 | 第1候補棄却 | ドラフトが本体の2位 | 本体の上位2候補のlogit差が0.5未満 |
| --- | ---: | ---: | ---: |
| 説明 | 19 | 10 | 6 |
| 切り分け | 21 | 6 | 8 |
| 計画 | 25 | 8 | 5 |
| コード | 0 | 0 | 0 |
| 要約 | 11 | 5 | 5 |
| 合計 | 76 | 29 | 24 |

右2列が重なるのは13回。上位2候補のlogit差の中央値は棄却0.99、採用3.27。ドラフトが本体2位以外のとき、この差はドラフトと本体1位の直接の差ではない。助詞、改行、同じ文字列を異なる長さで切る候補、内容語の相違が混在した。詳細はGit外の `/tmp/llama-rocm-mtp3-short-trace-20261122/first-rejections.tsv` と `server.log`。

既存の `--spec-draft-p-min` は低確信の提案を打ち切るため、残った候補の受理率と生成速度は別に評価する。`LLAMA_MTP_VERIFY_THREE=auto` は確信度と実測時間を使って第2候補を出すか決める。`--no-spec-draft-backend-sampling` はドラフトの順位がバックエンド実装に依存するかを調べる比較に使える。確率的ドラフトは本体温度が正の設定で比較し、greedyの照合とは条件を分ける。次はドラフト側でも本体採用IDの順位と上位候補の差を採り、誤順位の多いケースから見る。

上流は `b12626`（`b05204927`）まで確認。確率的ドラフト、MTP隠れ状態の保存・復元、デバイス上の隠れ状態参照は統合版に取り込み済み。比較した上流差分に、この単一スロットのgreedy短文で第1候補の一致率を直接直す変更は確認できなかった。上流のビルドによる同条件の実測は未実施。

### ドラフト内順位とバックエンドサンプリング

同じビルド設定と固定5問で、単一バンク・固定3幅のgreedyを比較した。差分は `--spec-draft-backend-sampling` と `--no-spec-draft-backend-sampling`。一時診断でドラフト第1候補の全語彙logitを別途読み、本体が採用したIDの順位とドラフト1位からのlogit差を求めた。有効側では検証285回すべてでバックエンドの10候補を使用し、無効側ではすべてCPUで候補を選んだ。

両条件で全640生成IDと、MTP採用349/566（61.7%）が一致。2候補を出した281回のうち第1候補採用205回、両方採用140回も一致した。第1候補棄却76回のドラフト内順位は2位36件、3〜5位24件、6〜10位5件、11位以下11件。1位からのlogit差は中央値1.96、0.5未満7件、2以上36件。76件とも両条件で順位と記録されたlogit差が一致した。この入力でバックエンドサンプリングを無効化しても受理率は変化しなかった。

無効側の初回は第1問の生成前にMI50への入力一括コピー内で停止し、同じ設定で再試行すると完走した。停止原因は未特定。診断では通常運用の速度を比較していない。照合表、診断パッチ、両条件のログはGit外の `/tmp/llama-rocm-mtp3-draft-rank-20261122/` に保存した。

### ROCm単一バンクの自動幅の起動確認

`00255f3ef` で固定5問の通常設定から `LLAMA_MTP_VERIFY_THREE=auto` に変えた。Expert直接DMA有効時はモデルの読み込みで固定3幅の条件により終了した。試行側だけ `LLAMA_EXPERT_HIP_TUPLE_DMA=0` にした再試行では、サーバー初期化時に3幅対応のExpert配置検査で終了した。両方とも終了コード1、完了した応答0。速度・受理率・幅の選択回数は取得できなかった。

自動幅の候補選択はサーバーにある。ROCmの単一バンクで3幅用のExpert配置を初期化する条件は `LLAMA_MTP_VERIFY_THREE=1` に限られており、`auto` を比較する前に、同じ配置で2・3幅を切り替えられることを検証する必要がある。ログはGit外の `/tmp/llama-rocm-mtp3-auto-dialogue-20261122/` と `/tmp/llama-rocm-mtp3-auto-no-tuple-20261122/` に保存。

### ROCm単一バンク・直接DMAでの自動幅

`00255f3ef` から `codex/rocm-auto-mtp` を作成。ROCmの単一バンク・動的常駐・Expert直接DMAでも `LLAMA_MTP_VERIFY_THREE=auto` で3幅用の配置を初期化できるようにした。Expert枠は3幅分を確保し、既存のサーバー側の候補選択、実幅に応じたグラフとリカレント状態の巻き戻しを使う。

直接DMAと非同期4項目をONのまま、コンテキスト2,048、各128生成トークン、シード1234、greedy、同じQ8_0ドラフトと固定5問で試行。既存の固定3幅の計測と比較した。ビルド、実行、コンテナの終了コードは0。

| 問 | 固定3幅（tok/s） | auto（tok/s） | 固定の採用／提案 | autoの採用／提案 | autoが選択した2幅／3幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 説明 | 33.40 | 32.81 | 65 / 123 | 65 / 118 | 5 / 56 |
| 切り分け | 40.08 | 39.76 | 66 / 121 | 68 / 113 | 5 / 54 |
| 計画 | 1.54 | 39.80 | 61 / 131 | 64 / 121 | 5 / 58 |
| コード | 41.60 | 41.79 | 84 / 85 | 83 / 83 | 5 / 39 |
| 要約 | 47.26 | 46.84 | 73 / 106 | 73 / 101 | 5 / 48 |
| 合計 | 6.71 | 39.99 | 349 / 566 | 353 / 536 | 25 / 255 |

autoの実際の検証回数は2幅26回、3幅255回。2幅のうち1回は生成上限による1候補で、自動選択は25回。固定3幅の計画ターンでは生成に82.71秒かかった。同じ第3問を両条件から外すと40.28対39.95 tok/s。全5問では受理率61.7%対65.9%だが、autoは提案数を30件減らし、採用数は4件増えた。出力IDはコードの回答で完全一致し、他の4問で異なった。それぞれ前の回答を履歴に含むため、応答が分岐した後は本体入力も一部異なる。autoの性能結果は1セッション分。生ログと比較結果はGit外の `/tmp/llama-rocm-mtp3-auto-tuple-20261122/` に保存。

### ROCm単一バンク・直接DMAでの固定4幅

自動幅の実装を `a845b01d9` に保存し、同じブランチで固定4幅を試作する。1確定トークンと3候補を本体に一度に渡す。Expert用の入れ替え枠とリカレントの巻き戻し用状態を4幅に合わせ、生成上限付近の2・3幅にも対応する。固定3幅と既存の自動幅は従来の設定で使用する。

同じ固定5問、コンテキスト2,048、各128生成トークン、greedy、Q8_0のドラフトで、生成速度、本体検証時間、第3候補の提案と採用を比較する。

固定4幅の起動は `LLAMA_MTP_VERIFY_FOUR=1` と `--spec-draft-n-max 3`。固定3幅・自動幅のフラグは外す。単一バンク、300常駐、Expert直接DMAを維持し、入れ替え枠を40、巻き戻し用リカレント状態を3にした。幅4の本体グラフは共通カーネルを使い、3幅専用の転送・融合経路は実際の幅が3のときに使う。

以前の固定5問ログには本体検証単独の所要時間がなかったため、固定3幅・固定4幅とも `LLAMA_DECODE_TELEMETRY=1` と `LLAMA_DECODE_TELEMETRY_PER_RESPONSE=1` で計測した。本体検証時間は、本体に候補を渡して出力を同期するまでのホスト計測で、ドラフト生成・catchupを含まない。固定3幅は `a845b01d9` の固定3幅経路、固定4幅は試作ビルド。両試行のコンテナ終了コードは0。

| 問 | 固定3幅 tok/s | 固定4幅 tok/s | 固定3幅 ms/検証 | 固定4幅 ms/検証 | 第3候補の採用／提案 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 説明 | 28.48 | 25.32 | 65.71 | 84.88 | 13 / 52 |
| 切り分け | 30.84 | 33.46 | 61.20 | 60.60 | 10 / 52 |
| 計画 | 38.06 | 33.42 | 44.47 | 59.18 | 9 / 53 |
| コード | 42.23 | 31.58 | 63.75 | 115.76 | 31 / 32 |
| 要約 | 46.72 | 39.69 | 44.40 | 53.74 | 14 / 50 |
| 全5問 | 36.28 | 32.27 | 55.57 | 71.31 | 77 / 239 |

固定3幅は285検証（2幅4・3幅281）、固定4幅は245検証（2幅3・3幅3・4幅239）。両方とも検証回数と本体グラフ実行数が一致した。第3候補の採用率は全提案に対して32.2%、第2候補まで通った129回に対して59.7%。固定4幅の60回は第1候補から外れ、3候補分の巻き戻しを通った。MTP全体は349/566から388/726。生成IDの完全一致はコードの1問で、他の4問は異なる。生ログと集計はGit外の `/tmp/llama-rocm-mtp4-dialogue-20261122/` に保存。

固定4幅を追加したビルドで、既存の2・3幅autoも同じ計測設定で5問を完走した。選択は2幅78回、3幅215回。生成上限による2幅1回を含め、全294検証で平均59.89 ms。生成32.93 tok/s、MTP採用339/509。第5問の入力処理で114.04秒かかり、その時間は生成速度の集計に含まれない。上記は各設定1セッションの比較で、autoの速度や幅の選択は実行時の時間に応じて変わる。

### 固定3・4幅のGPU間受け渡しとMI50カーネル時間

固定4幅を `638106008` にコミット。同コミットを基に、単一バンク・直接DMA・通常のCUDA Graphsのまま固定5問を各1セッション実行した。Nsight Systemsとrocprofv3をNVTX、ROCTx、ホストの単調時計で照合した。受け渡しはCUDA↔ROCmの読出し・書込み・同期待ちを記録し、どちらかのGPUで計算カーネルが動作した区間を除いた値も集計した。デバイス転送はコピーAPIとの相関で抽出し、ROCrのcopyBufferカーネルも含めた。集計対象は実際に3・4幅で本体検証した281回・239回。生成上限付近の短い幅とprefillを除いた。

| 指標（ms / 本体検証） | 固定3幅 | 固定4幅 | 差 |
| --- | ---: | ---: | ---: |
| GPU間受け渡しのホスト時間のうち計算と重ならない分 | 6.14 | 11.02 | +4.88 |
| GPU間の読み書きAPIのホスト時間 | 3.21 | 9.83 | +6.63 |
| うちRTXからMI50への書込み | 0.97 | 4.67 | +3.70 |
| うちMI50からRTXへの受け渡しの読出し | 0.49 | 2.75 | +2.26 |
| GPU間受け渡しのデバイス上のコピー | 1.42 | 1.45 | +0.03 |
| MI50 Expert側のGPU計算 | 16.17 | 21.31 | +5.14 |
| うちExpert行列積・SwiGLU | 15.25 | 20.43 | +5.19 |

行列積は両方とも `mul_mat_vec_q_moe` が検証1回96起動。1位置あたりの行列積時間は5.08対5.11 msで、検証幅の増加にほぼ比例していた。3幅ではRTXからMI50への13,488組すべてがピン留め・非同期入力で、戻り12,645 / 13,488組が先行発行だった。4幅の両方向各11,472組は共通のホスト受け渡しを使った。まず4幅でもピン留め入力H2DをMI50の計算ストリームに積む経路、次にMI50計算末尾へ戻りD2Hを連結する経路を試す。表の増加分は重複を含むため合算して削減幅にはしない。

両条件ともプロファイラーなしの対応する5問と生成640 ID・採用数が一致した。4幅の初回トレースは第4問でMI50の同期に止まり、同じ設定の再試行で完走した。3幅側では500 msを超える検証が2回あり、本体検証時間は平均68.81対73.15 ms、中央値54.41対67.46 ms。トレース時の値であり、通常速度の比較には前節の計測を用いる。2試行とも5問とプロファイルの保存を確認した後、残っていたラッパーを停止した（コンテナ終了143、収集スクリプトとSQLiteエクスポートは0）。一時的な計測コードは撤去し、通常版を再ビルドした。結果はGit外の `/tmp/llama-rocm-mtp34-handoff-20261122/`。

### 固定4幅のRTXからMI50への非同期入力

単一バンク・Expert直接DMAを使用する固定4幅のRTX→MI50入力に、既存のピン留め済み領域とMI50計算ストリームへの非同期H2Dを適用する。領域の再利用前には既存の転送先待ちを通す。MI50→RTXの戻り、Expertの転送・昇格、固定3幅の動作は従来の経路を使う。

固定5問でONを計測し、前回の固定4幅を比較元にする。通常時の生成速度・本体検証時間と、GPUトレース上の受け渡し待ちは対応する計測同士を比較する。

`GGML_SCHED_HIP_MTP4_ASYNC_INPUT=1` を指定。単一バンク・直接DMAで本体が実際に4幅を検証するときに有効にする。ホスト領域はCUDAとROCmの両方に登録し、登録や非同期発行の条件を満たさなければ既存の同期経路に戻る。

| 指標 | 前回の固定4幅 | 非同期入力ON |
| --- | ---: | ---: |
| 通常時の生成速度（tok/s） | 32.27 | 31.35 |
| 通常時の平均本体検証（ms / 回） | 71.31 | 74.08 |
| トレースでGPU計算に隠れなかった受け渡し（ms / 回） | 11.02 | 6.71 |
| トレースでのRTX→MI50の読出し＋書込み・発行（ms / 回） | 6.24 | 1.95 |
| うちMI50への書込み・発行（ms / 回） | 4.67 | 0.99 |
| トレースでのMI50→RTXの読出し＋書込み（ms / 回） | 3.59 | 3.60 |

通常の5問は両条件で生成640 ID、検証245回、MTP採用388/726が一致。トレースは実4幅239回のみを集計し、入力11,472組すべてでピン留め・非同期経路を確認した。戻りは両条件とも共通経路。トレース時の本体検証中央値は67.46対66.10 ms。ONのコード生成で843 msと995 msの検証が2回あり、トレース全体の平均は73.15対78.72 msだった。通常計測・トレースともONのみを各1回実行し、前回のOFFを使用した。

通常計測は終了コード0。トレースは5問とファイル保存後にラッパーを停止し、コンテナ終了143、収集とSQLiteエクスポートは0だった。一時的な詳細トレース用差分を外した状態でビルド済み。結果はGit外の `/tmp/llama-rocm-mtp4-async-input-20261122/`。

通常時に増えた本体検証0.678秒の内訳は、設問2が+0.670秒、設問3が+1.117秒、設問1が−0.469秒、設問4が−0.647秒、設問5が+0.005秒。通常計測には検証ごとのGPU内訳がなく、設問2・3の増分の原因は未特定。別のトレースでは、ONの500 ms超の2検証を除くと平均検証はOFF 73.15 ms、ON 71.63 ms、MI50計算区間は21.31対21.34 ms。転送先待ちも平均0.305対0.298 msで、H2Dで省いた待ちが転送先待ちに同じ量だけ移った形跡はなかった。

### 同じビルドでの固定3幅と固定4幅H2D ONの比較

固定5問を固定3幅、固定4幅H2D ONの順で実行。単一バンク、Expert直接DMA、コンテキスト2,048、各128生成トークン、Q8_0ドラフト、greedyを共通にした。サーバーと使用ライブラリのハッシュは両実行で一致し、終了コードは両方0。各幅の生成640 IDは同じ幅の過去の試行と一致した。

| 問 | 固定3幅 tok/s | 固定4幅H2D ON tok/s | 固定3幅 ms/検証 | 固定4幅H2D ON ms/検証 |
| --- | ---: | ---: | ---: | ---: |
| 説明 | 32.82 | 32.83 | 55.88 | 64.34 |
| 切り分け | 38.35 | 35.23 | 47.57 | 57.64 |
| 計画 | 38.05 | 35.86 | 44.23 | 55.05 |
| コード | 42.08 | 41.51 | 63.84 | 86.60 |
| 要約 | 46.83 | 39.34 | 44.18 | 54.66 |
| 全5問 | 39.39 | 36.99 | 50.43 | 61.67 |

検証回数は285対245、MTP採用は349/566（61.7%）対388/726（53.4%）。4幅の第3候補は77/239採用。今回の全5問で4幅は検証を40回減らしたが、本体検証の合計は14.37対15.11秒だった。集計と実行ログはGit外の `/tmp/llama-rocm-mtp34-same-build-20261122/`。

### 固定4幅の戻りD2HとExpert更新の非同期化

1. MI50の固定4幅の計算を投入したあと、同じストリームにRTXへの戻りD2Hを先行発行する。RTXが読み始める前の完了保証と、専用のピン留め領域の再利用条件を維持する。
2. 実際の4幅検証でExpertスロット表をピン留め領域から非同期転送し、昇格に伴う書き戻しを既存の非同期経路に載せる。入れ替え先を公開する前と、原本または枠を再利用する前に完了を確認する。

単一バンク・直接DMAと4幅の非同期入力を維持し、固定5問の出力ID、MTP採用数、両追加経路の発動を確認する。

単一バンク・直接DMAの実4幅で独立して有効化できる。戻りは `GGML_SCHED_HIP_MTP4_ASYNC_RETURN=1`、スロット表は `LLAMA_EXPERT_HIP_MTP4_ASYNC_SLOT_MAP=1`、昇格は `LLAMA_EXPERT_HIP_MTP4_ASYNC_PROMOTION=1`。条件を満たさない受け渡しは既存経路を使う。

4幅入力の非同期H2Dに上の3項目を追加して固定5問を1回実行した。ビルドとコンテナ終了コードは0。追加前の固定4幅と生成640 ID、MTP採用388/726が一致した。4幅239検証のうち60回で第1候補から棄却した。

| 経路 | 実4幅の発動 |
| --- | ---: |
| MI50→RTX戻りD2Hの先行発行 | 10,755 / 11,472回 |
| Expertスロット表の非同期転送 | 11,472回 |
| 昇格書き戻しの非同期実行 | 発行5,120回、確定5,120回、終了時未完了0 |

発動ログを出すためログレベル4を指定した。今回は動作確認として扱う。ログと検証結果はGit外の `/tmp/llama-rocm-mtp4-async-return-experts-20261122/`。

通常のログレベル3で固定4幅の全ONだけを計測。初回は5問を完走し終了コード0。生成は合算14.45 tok/s、本体検証は245回・平均171.31 ms。設問5の本体検証にはROCmからCUDAへ渡す直前の転送元待ちが合計26.04秒含まれた。設問1〜4の合算は33.70 tok/s（保存済みH2Dのみは同じ4問で36.38 tok/s）。生成640 IDとMTP採用388/726は従来の4幅と一致した。

Lunaが同じバイナリ・設定で4幅のみ再計測した。設問2まで完了した後、設問3で2分超進まなかったため停止。両試行で長い待ちを観測したが、今回の3項目のどれに起因するかは未特定。生ログはGit外の `/tmp/llama-rocm-mtp4-async-return-experts-speed-20261122/` と `/tmp/llama-rocm-mtp4-async-return-experts-speed-retry-20261122/`。

### 現行ビルドでの固定3幅の再確認

Lunaが直前の4幅計測と同じバイナリで、単一バンク・直接DMA・固定3幅の5問を1回実行した。コンテナと実行スクリプトは終了コード0。過去の固定3幅と生成640 IDおよびMTP採用349/566が一致した。

生成は合算24.21 tok/s（保存済み固定3幅は39.39）、設問順に26.00、10.11、38.37、42.14、47.47 tok/s。本体は285検証で平均86.31 ms（保存済みは50.43 ms）。第2問ではROCmからCUDAへ渡す前の転送元待ちが合計9.72秒に達した。長い転送元待ちは3幅でも再現し、待ちが延びた原因は未特定。生ログと照合結果はGit外の `/tmp/llama-rocm-fixed3-stability-20261122/`。

### 固定4幅に残る実装

単一バンク、Expert直接DMA、固定4幅、非同期転送4経路ONを比較元とする。各変更は個別に有効化できるようにし、ユーザーの指定で実機確認は全ONの固定5問を一度実行する。幅の違いは既存の共通経路で扱い、カーネルの起動形状や状態の保持数など、幅に依存する部分を拡張する。

| 順番 | 変更範囲 | 確認すること |
| --- | --- | --- |
| 1 | 幅4の入力と、非同期化されない戻りを応答単位のGPU間転送集計に含める。 | 両方向の記録と、既存の発行経路・出力の保持。 |
| 2 | `GGML_SCHED_HIP_MTP4_SHARED_OVERLAP=1` でShared Expert先行実行の計画を実4幅へ拡張する。 | 先行発行、戻りD2Hとの順序・領域再利用、出力と速度。 |
| 3 | `GGML_CUDA_SSM_CONV_HISTORY_MTP4=1` でCUDAのSSM畳み込みと履歴書き込みの融合を4位置へ拡張する。 | 4幅での発動、棄却時と次回検証の履歴、出力と速度。 |
| 4 | `LLAMA_MTP_FIXED4_DEVICE_PENDING=1` で本体の採用行をGPU上で引き継ぐ処理を3候補へ拡張する。 | 採用数に応じた次の入力行の選択、巻き戻し後の出力、コピー回数と速度。 |
| 5 | `GGML_HIP_GFX906_MOE_SWIGLU_MTP4_ROWS=1` でgfx906のIQ3_XXS融合を実4幅で1 workgroupあたり1行にする。 | 現行の2行設定との出力一致と速度。 |

Lunaが増分ビルドし、ログレベル4で全ONの5問を完走した。保存済みの固定4幅と生成640 ID・本文・MTP採用388/726が一致。第3候補は77/239採用。GPU間転送は5問すべてで両方向を記録し、4幅入力は11,472組が非同期。Shared Expert先行発行10,755回、SSM履歴4枠とgfx906の1行設定の発動を確認した。`device_pending` はD2D 428回、D2H 5回、H2D 1回、フォールバック0回。

生成は33.81 tok/s、本体検証は245回で平均66.73 ms。保存済みのログレベル3の参照は37.27 tok/s、60.03 ms。ログレベルと有効化した経路が同時に変わったため、差の帰属はできない。温度の最大値は5問の実行中にRTX 47°C、MI50はエッジ34°C、ホットスポット43°C、メモリ35°C。生ログと比較はGit外の `/tmp/llama-rocm-fixed4-followup-20261122/`。

## Castagna Veloceの移植試作

### 移植ブランチの計測索引

2026-11-24に `codex/rocm-castagna-port` へ戻った時点の記録。実行時に使う設定は[固定3幅の起動フラグ一覧](#固定3幅の起動フラグ一覧)。各計測は幅、会話履歴、プロファイラー、プロンプトのキャッシュ設定が異なるため、生成速度は各節の対照と比較する。

| 測定 | 結果と参照先 |
| --- | --- |
| 採用設定と全移植ON | 通常起動34.54、全項目ON 32.48 tok/s。全項目ONはドラフトを短縮し、MTP採用と出力が一部変化。[固定3幅の起動フラグと全ON試験](#固定3幅の起動フラグ一覧) |
| 符号復号とIQ3_XXS LDS先読み | 合成入力の幅2・3で出力一致。[実幅2の単体確認](#実幅2での適用範囲)、[固定2幅・固定3幅・4K・8K](#固定2幅の実モデル比較)、[通常5問・各5回](#いつもの5問での詳細計測各5回)、[第4問の層別トレース](#第4問の層別トレース)、[別の5問](#別の5問での追加計測) |
| IQ3_XXSの2行・4行 | 4行は単体で約9〜10%短縮。実モデルの8Kキャッシュ再実行は試行間で逆転し、4行の通常5問20回は合算39.44 tok/s。[単体・8K初回・キャッシュ再実行・20回の内訳](#固定3幅のldsを出力行グループ間で再利用) |
| IQ2_Sの横展開とスワップ | スワップ再現時はヒープの退避増加を確認。固定Expert原本は退避0。LDSなし・あり2行・あり4行の合成入力は出力一致。LDSなしの従来2行と試作4行、LDSありの両行数、占有率とLDS使用量の比較を記録。[IQ2_Sの実モデル・単体・スワップ調査](#固定3幅のiq2_sへの横展開) |
| 量子型別rocprof | 対象型の融合カーネル中央値は2行→4行でIQ2_S **5.727→4.895 ms**、IQ3_XXS **3.059→2.766 ms**。実モデル全体の速度は同じ順にならない回もある。[型別の内訳](#rocprofでiq3_xxsとiq2_sを量子型別に計測)、[各型の4条件比較](#iq2_sまたはiq3_xxsだけ先読みを有効にした4条件比較) |
| RAMキャッシュ無効・LDSのライブ切り替え | `--cache-ram 0` の対照、同一PIDでの固定モード再試行、ウォームアップ後の4条件×2巡を記録。2行／4行の生成合算はIQ2_S 43.26／43.60、IQ3_XXS 47.83／45.54 tok/s。[RAMキャッシュ比較](#--cache-ram-0-で固定5問を再計測)、[ライブ切り替えの条件と対照](#サーバー起動中のlds切り替え)、[2巡の各処理時間](#ウォームアップを揃えた2巡のライブ切り替え計測) |
| IQ2_SとIQ3_XXSの両方でLDS先読み・2行 | 固定5問を3回完走。生成合算42.53 tok/s、本体検証48.10 ms/回、応答中のスワップアウト0。[試行別結果](#iq2_sとiq3_xxsの両方でlds先読み2行) |
| ドラフトと各GPUへの移植 | [ドラフトグラフ再利用](#mtpドラフトのグラフ再利用)、[語彙制限と固定履歴の追加測定](#ドラフト語彙の先頭範囲)、[MI50 HIP Graphs](#gfx906のhip-graphsを個別に切り替える)、[RTX concat](#短い行の非連続concat)、[SSM softplus](#ssmゲートのsoftplusと係数乗算の融合)、[GDN](#gdn出力のrms正規化とsigmoidゲートの融合) |
| スワップを照合した9項目の再測定 | 同一ビルドで21回・105応答を完走。基準の揺れ、concat・SSM・GDNの再試行、ドラフトの採用数、各試行の処理時間とcgroupのスワップを保存。[全条件と再試行](#castagna移植のスワップ再検証) |

実行ファイルとログの照合先。生ログ・応答別データはGit外に保存する。

| 記録 | 保存先 |
| --- | --- |
| LDSライブ切り替え2巡、各条件の段階別時間 | `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-live-lds-warmup-ab-20261124/warmup-stage-breakdown.json`。同ディレクトリの `session-batch-01/` に全応答とテレメトリ。 |
| 移植9項目の初回・再試行 | `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-transplant-swap-audit-20261124/` の `session-batch-01/stage-comparison.json` と `clean-swap-retry/session-batch-01/stage-comparison.json`。同じ場所に出力ID、MTP、RAM、スワップ、I/Oのログ。 |
| Expert並行転送のABBA再計測 | 別ブランチ `codex/rocm-expert-single-kernel-overlap`。生成OFF **40.77**、ON **40.14 tok/s**、本体検証 **50.42→51.36 ms/回**。全4試行でMTP 358/549と出力一致、スワップアウト・500 ms以上の出力停止・DMAタイムアウトは0。最適化は保留、通常設定はOFF。[別ブランチの記録](https://github.com/kamuiun-source/llama.cpp/blob/a958b3f661ec052e1f6ed68e3c185bff05aa4684/fork-docs/rocm/09-single-bank-mtp3.md)。生ログと集計は `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-expert-single-kernel-overlap-abba-20261124/session-batch-01/`。 |
| 移植ブランチに戻した後のビルド | `8ce1b6932` をDockerで増分ビルド。サーバーは `0.9.0-dev (build 12407, commit 8ce1b6932)`。CLIでRTX 4070 Ti（CUDA0）とMI50（ROCm0）を確認。ログは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-castagna-rebuild-20261124/` の `postcommit-*`。 |


### 固定3幅の起動フラグ一覧

`codex/rocm-integrated-test` のDocker起動時に `-e 変数名=値` で渡す。値を変えるときは新しい環境変数で `llama-server` を再起動する。Expert直接DMAなどの共通設定は、上の「単一バンク・固定3幅の採用設定」を使う。LinuxではExpert直接DMA時にRAM原本を自動でページ固定する。Dockerを直接起動するときは `--ulimit memlock=22548578304:22548578304` を加える。

| 項目 | 環境変数 | 通常起動 | 全項目試験 | 個別OFF |
| --- | --- | ---: | ---: | ---: |
| 短い非連続行のconcat | `GGML_CUDA_CONCAT_SMALL` | `1` | `1` | `0` |
| SSMのsoftplusと係数乗算の融合 | `GGML_CUDA_UNARY_MUL_BCAST` | `1` | `1` | `0` |
| GDNのRMS正規化とsigmoidゲートの融合 | `GGML_CUDA_GDN_GATED_NORM` | `1` | `1` | `0` |
| RTXのQ8_0 HC down Split-K | `GGML_CUDA_HC_DOWN_SPLIT_K` | 未設定（OFF） | `1` | `0` |
| MI50のIQ2_S・IQ3_XXS符号復号 | `GGML_HIP_GFX906_IQ_SIGN_DECODE` | `1` | `1` | `0` |
| MI50のIQ2_S・IQ3_XXS狭幅プリフィルのD4活性量子化 | `GGML_HIP_GFX906_IQ_MMVQ_D4_ACTIVATION` | `1` | `1` | `0` |
| MI50のIQ2_S Q8_1入力共有 | `GGML_HIP_GFX906_IQ2_S_PAIRED_DOT` | `1` | `1`（LDS・4行がOFFのとき発動） | `0` |
| MI50のIQ4_NL down復号短縮 | `GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE` | `1` | `1` | `0` |
| MI50のIQ3_XXS LDS先読み | `GGML_HIP_GFX906_IQ3_XXS_LDS_PREFETCH` | `1` | `1` | `0` |
| MI50のIQ3_XXS LDS出力4行 | `GGML_HIP_GFX906_IQ3_XXS_LDS_ROW_GROUPS` | `1` | `1` | `0` |
| MI50のIQ2_S LDS先読み | `GGML_HIP_GFX906_IQ2_S_LDS_PREFETCH` | `0` | `1` | `0` |
| MI50のIQ2_S LDS出力4行 | `GGML_HIP_GFX906_IQ2_S_LDS_ROW_GROUPS` | `0` | `1` | `0` |
| MTPドラフトのグラフ再利用 | `LLAMA_MTP_DRAFT_GRAPH_CACHE2` | `0` | `1` | `0` |
| MTPドラフトの語彙プレフィックス | `LLAMA_MTP_DRAFT_VOCAB_PREFIX` | `0`（全語彙） | `196608` | `0` |
| MI50のHIP Graphs無効化 | `GGML_HIP_GFX906_DISABLE_GRAPHS` | `0`（Graphs有効） | `1`（Graphs無効） | `0` |

環境変数を省略した場合は各項目とも個別OFFと同じ。語彙プレフィックスを使うときは、ファイルで語彙を指定する `LLAMA_MTP_DRAFT_VOCAB` を未設定にする。全項目試験でもRTXのCUDA Graphsは有効にする。

モードファイルで実行中に切り替える項目は、[CPU Expert](#単一バンク固定3幅の採用設定)、[MTP catch-upと第1候補](#mtpのcatch-upと第1候補をまとめる設定)、[IQ3_XXS Strata](#mi50のiq3_xxsでstrata方式を有効にする)、[IQ2_S Strata](#mi50のiq2_sでstrata方式を有効にする)、[次層Router読み戻し](#次層routerの読み戻しを有効にする)を参照する。

LDS先読みと出力4行は量子型ごとに独立して切り替える。`IQ2_S` のLDS先読みと出力4行は実3位置が対象。どちらの型も符号復号を有効にし、出力4行には同じ型のLDS先読みも有効にする。`IQ2_S` だけで先読みを試す場合は `GGML_HIP_GFX906_IQ2_S_LDS_PREFETCH=1` にし、IQ3_XXSのLDSフラグ2つは `0` にする。

MI50の合成入力では、IQ2_SのみONとIQ3_XXSのみONで、設定した型の先読みと4行だけが発動した。両方ONでIQ2_SのLDSなし4行を明示した場合は、IQ2_Sだけ先読みがOFFになった。各型の19,200個の出力は設定間でビット一致した。生ログはGit外の `/tmp/llama-rocm-iq-lds-split-check.v8GwlQ/`。

`afba748dc` の同じバイナリで、通常起動4回と全項目試験3回を比較した。すべて固定3幅・同じ5問・ログレベル4。全項目試験は34.06、38.37、27.08 tok/sで完走し、生成の合算は通常起動34.54に対して32.48 tok/sだった。ドラフト時間の平均は1.206→1.053秒/5問、本体検証は285→295回、MTP採用は349/566→338/586。全項目試験3回の生成ID・本文は一致し、通常起動とは第2・3・5問で差が出た。生ログはGit外の `/tmp/llama-rocm-castagna-rebaseline-20261123/` と `/tmp/llama-rocm-castagna-all-on-20261123/`。

### MI50の符号復号とLDS先読み

別ブランチの `5cce8d9fa` と `c1dab0591` から、gfx906のIQ2_S／IQ3_XXSの符号復号と、IQ3_XXS gate/up＋SwiGLUで使うLDS配置・先行ロードを取り込んだ。実際の検証が2位置または3位置の場合に使える。LDSの活性化領域は実位置数分を確保し、両幅で同じ内積・SwiGLU処理を使う。Expertの連続配置・直接DMAとページ固定は既存の経路を使う。

| 環境変数 | 通常起動 | LDS比較 |
| --- | ---: | ---: |
| `GGML_HIP_GFX906_IQ_SIGN_DECODE` | `1` | 両条件とも `1` |
| `GGML_HIP_GFX906_IQ3_XXS_LDS_PREFETCH` | `1` | `0` と `1` |
| `GGML_HIP_GFX906_IQ3_XXS_LDS_ROW_GROUPS` | `1` | LDS先読み単独の比較は両条件とも `0` |

環境変数を省略した場合はすべてOFF。LDS先読み単独の比較では、同じビルド・同じコンテナからサーバーを再起動しながら、いつもの5問をLDS OFF、ON、ON、OFFの順で測った。発動、生成ID・本文、MTP採用、本体検証時間、生成速度と、実行中のRAM・スワップ・I/O待ちを照合した。

#### 実幅2での適用範囲

RTXの短い行向けconcatとSSMのsoftplus＋係数乗算はテンソル形状による判定で、幅2でも形状が条件に合えば使う。GDNのRMS正規化＋sigmoidゲート融合は実幅3のみ。SSM畳み込みと履歴書き込みには既存の幅2経路がある。

ROCm単一バンクの自動幅は、Expert tuple DMAを使いながら実幅2を選択できる。常時1候補の固定幅2で起動する場合、現行のtuple DMAは幅3以上に対応する配置とサーバー設定を要求するため、従来のExpert配置を使う。Linuxの自動ページ固定はtuple DMAのRAM原本に適用する。今回の通常起動で使うRTX↔MI50非同期入出力、Expertスロット表転送、昇格書き戻しは、実幅3の判定を使う。幅4には別の有効化条件がある。

CUDAとHIPの `mmvq.cu` を増分コンパイルし、MI50でIQ3_XXS gate/up＋SwiGLUの合成入力を実行した。符号復号は両条件ともON。LDS先読みのON/OFFで、幅2はFP32 12,800個、幅3は19,200個の出力がそれぞれビット一致した。50回のウォームアップ後、250回のグラフ実行を測った平均は、幅2が125.40→98.96 µs、幅3が186.90→141.62 µs。生ログはGit外の `/tmp/llama-rocm-castagna-lds-width2-check-20261123/`。

#### 固定2幅の実モデル比較

MTP候補1個、単一バンクの従来Expert配置、符号復号ONを固定し、同じビルド・同じコンテナでいつもの5問をLDS OFF、ON、ON、OFFの順に実行した。生成は1組目33.50→33.70 tok/s、2組目33.34→34.02 tok/s。合算は33.42→33.86 tok/s（+1.3%）。本体検証の平均は50.44→49.73 ms/回で、各セッション350回・700検証トークンだった。全回で生成640 ID・本文・MTP採用281/350が一致し、実幅2のLDS発動はONの2回だけで確認した。生ログと応答別CSVはGit外の `/tmp/llama-rocm-castagna-fixed2-lds-abba-20261123/`。

同一バイナリ・起動設定でONだけを5回追加した。生成は33.44、33.65、33.45、34.21、34.06 tok/s。合算33.76 tok/sは前回のOFF合算33.42 tok/sに対して+1.0%。本体検証は49.89 ms/回（前回OFFは50.44 ms/回）。全回で実幅2のLDS発動、前回との生成ID・本文・MTP採用281/350の一致を確認した。速度域は一部重なる。生ログと応答別CSVはGit外の `/tmp/llama-rocm-castagna-fixed2-lds-on5-20261123/`。

4回とも完走し、符号復号は全回、LDS先読みはONの2回で発動した。順に37.16、37.46、35.50、40.36 tok/s。条件別の合算はOFF 38.69、ON 36.45 tok/sで、本体検証は51.65→55.00 ms/回。生成640 ID・本文・MTP採用349/566は全回一致した。生成リクエスト前後のコンテナスワップ最大はOFF 155〜216 MiB、ON 357〜1,626 MiBで、速度差のうちLDS先読み単独の寄与は未分離。通常起動は符号復号のみONを維持する。生ログはGit外の `/tmp/llama-rocm-castagna-lds-abba-20261123/`。

同じビルドで8,192トークン入力をOFF・ONの順で測った。各条件で初回とKVキャッシュ再実行を1回ずつ行い、再実行は8,188トークンを再利用して4トークンを評価した。生成速度は初回41.10→41.63 tok/s、再実行48.88→49.86 tok/s。本体検証はいずれも50回で、初回53.72→53.02 ms/回、再実行44.29→43.10 ms/回。各応答の生成128 ID・本文・MTP採用76/100は一致した。初回プリフィルは52.60→42.88秒で、ON側の初回と再実行を含むコンテナスワップ最大は652→156 MiB。LDS先読みの発動ログは初回プリフィル後の生成に出たため、プリフィルの差はLDS先読みの短縮として扱わない。生ログはGit外の `/tmp/llama-rocm-castagna-lds-8k-ab-20261123/`。

同じ8K入力の末尾4,096トークンで固定3幅のままOFF、ON、ON、OFFを測った。各条件で初回とキャッシュ再実行を1回ずつ行い、再実行では4,092トークンを再利用して4トークンを評価した。サーバーの生成速度を生成時間で重み付けすると、OFF→ONは初回39.85→37.13 tok/s、再実行45.14→46.07 tok/s。初回は1組目でONが速く、2組目ではOFFが速かった。再実行は両組でONが速く、本体検証は43.67→42.71 ms/回。各応答の生成128 ID・本文は条件間で一致し、MTP採用は初回76/100、再実行71/109で一致した。入力IDと生ログはGit外の `/tmp/llama-rocm-castagna-lds-4k-ab4-20261123/`。

#### いつもの5問での詳細計測（各5回）

同じビルド・一つのコンテナで、LDS OFF→ONを5組実行した。符号復号・共通のExpert直接DMAなどは両条件で有効。ログレベル4に加え、`LLAMA_EXPERT_PROFILE_CALLBACK=1`、`LLAMA_EXPERT_PROFILE_RAM_COPY=1`、`LLAMA_EXPERT_MISS_HISTOGRAM=1` で生成中の内訳を集計した。10回とも完走し、生成ID・本文・MTP採用349/566は全回一致。本体検証285回、Expert要求408,480件・ミス20,189件、直接アップロード36,292,656,384 Bも各回同じだった。

| 組 | OFFの生成（tok/s） | ONの生成（tok/s） |
| --- | ---: | ---: |
| 1 | 40.38 | 38.82 |
| 2 | 40.91 | 36.54 |
| 3 | 32.53 | 42.16 |
| 4 | 36.67 | 32.13 |
| 5 | 35.16 | 41.52 |
| 合算 | 36.86 | 37.87 |

ONは合算で2.7%速く、隣り合う5組のうち3組で遅かった。平均本体検証はOFF→ONで54.43→52.84 ms/回。MI50の処理完了をRTX側への返却前に待つ時間は17.86→16.52 ms/回、Expert DMA完了待ちは10.02→10.74 ms/回。RTX側の転送元待ちとドラフトの所要時間は同程度だった。第4問では本体検証71.31→74.47 ms/回、Expert DMA完了待ち23.37→26.59 ms/回。最も遅いON試行では、対応するOFFよりExpert DMA完了待ちが2.55 ms/回、MI50側の転送元待ちが2.16 ms/回伸び、スワップとI/O待ちも増えた。2組目のONでは本体検証が6.47 ms/回増えたが、この二つの待ちだけではその増加分を説明できない。この比較の時点では安定した速度向上を確認できず、通常起動ではLDS先読みをOFFとしていた。生ログ・応答別内訳はGit外の `/tmp/llama-rocm-castagna-lds-ab10-20261123/`。

#### 第4問の層別トレース

同じバイナリでLDSのOFF・ONを各1回トレースした。Router選択のJSONL、ROCmのHIP API・コピー・カーネル、CUDAカーネル、ホストの検証・Expert転送発行マーカーを突き合わせた。第4問の実幅3検証42回・2,016層を照合し、すべての層でRouter選択とアップロード対象が一致した。転送発行マーカーとHIP APIの対応に200 nsの許容幅を設け、各条件のH2D 6,328件を層別件数まで照合した。

OFF→ONでIQ3_XXS gate/up＋SwiGLUは4.184→3.088 ms/検証、MI50カーネルの合計は14.422→13.321 ms/検証。Expert H2DのGPU実時間は22.108→22.098 ms/検証、ホスト側のアップロード完了待ちは22.441→22.517 ms/検証だった。転送があった同じ1,700層で、最終H2D完了からgate/up開始までは平均46.60→42.59 µs。実幅3の本体検証全体は71.129→69.649 ms/回。全5問の生成ID・本文も一致した。このトレースでは通常実行の遅いON試行で見えたH2D完了待ちの増加は再現しなかった。

旧プロファイルの第4問も同じ方法で再集計した。マーカーの境界を厳密一致とした旧集計では数十nsの時刻差で転送が漏れ、H2Dを11.87→13.45 ms/検証と過小計上していた。全6,328件を照合すると22.10→22.07 ms/検証。生ログ・層別CSV・旧データの再集計はGit外の `/tmp/llama-rocm-castagna-lds-q4-deep-ab-20261123/`。

#### 別の5問での追加計測

図書館の返却窓口を題材にした新しい5問で、同じビルド・固定3幅・同一コンテナを使い、LDSをOFF→ON、ON→OFF、OFF→ONの順に測った。全6試行で生成640 ID・本文・MTP採用340/582、本体検証293回、Expert直接アップロード34,025,998,464 Bが一致した。組ごとのOFF→ONは33.87→36.62、30.31→40.05、31.63→41.85 tok/s。合算は31.87→39.39 tok/sで23.6%増加した。

本体検証61.74→48.99 ms/回、Expert DMA完了待ち12.41→9.04 ms/回、MI50側の受け渡し転送元待ち18.97→15.63 ms/回。2組目と3組目ではOFFのホストI/O待ちがそれぞれ約14.3秒、8.8秒多く、合算の差に実行環境のばらつきも含まれる。新しい5問ではONが3組とも速かった。プロンプト・生ログ・応答別CSVはGit外の `/tmp/llama-rocm-castagna-lds-new-prompts-ab6-20261123/`。

#### 固定3幅のLDSを出力行グループ間で再利用

Castagna Veloce `3483d46` の `moe_coal_iq` にある `RG` を参考に、gfx906のIQ3_XXS gate/up＋SwiGLUで、LDSに載せた参照テーブルと3位置分の `Q8_1` 入力を2行ずつ2組で使う。変更対象は既存の固定3幅LDS経路のうち、内積長2,560・出力幅640・10 Expert選択のケース。`GGML_HIP_GFX906_IQ3_XXS_LDS_ROW_GROUPS=1` で有効にし、既定は2行のままとする。

同じ重み・入力・Expert IDで出力ビット列を照合し、MI50の融合カーネル時間を比較する。単体で短縮が再現した場合は、同じビルドと8K入力で生成速度を確認する。

CUDAとHIPを増分ビルド。符号復号・LDS先読みを両条件で有効にし、MI50でLDS行グループだけを切り替えた。各条件3回、各回50回のウォームアップ後に融合カーネル1,000回を測定。2行は平均136.20〜137.16 µs、4行は122.81〜123.36 µsで、各組9.4〜10.1%短縮した。全6試行で19,200個のFP32出力がビット一致。ワークグループは3,200→1,600、VGPRは48→64、LDSは9,728 Bで共通、スピルは両方0。プロファイラーの初回起動で子プロセスが残った測定は除外し、停止を確認してから6試行を採り直した。生ログはGit外の `/tmp/llama-rocm-iq3xxs-lds-kernel-ab-20261123/clean-kernel-summary.json`。

実モデルは同じビルドと8,192トークン入力を使い、固定3幅・単一バンク・Expert直接DMAで従来2行と試作4行を比較した。初回の生成速度は41.90→42.50 tok/s、本体検証は52.26→51.90 ms/回。KVキャッシュを8,188トークン再利用した再実行では49.06→46.09 tok/s、本体検証は44.10→46.83 ms/回。各応答とも生成128 ID、本文、MTP採用76/100が一致し、4行が発動したのは試作側のみ。キャッシュ再実行でRTX側がMI50の処理完了を待つ時間が15.97→18.10 ms/検証に増えた。今回の実モデル測定は各条件1回で、その待ち時間が伸びた内訳は未分離。試作は既定OFF。生ログはGit外の `/tmp/llama-rocm-castagna-lds-rowgroups-8k-retry-20261123/`。

同じ8K入力を同一コンテナ内で、サーバーのみ再起動して2行・4行・4行・2行の順に追加計測した。4回とも完走し、LDS先読みと符号復号は共通。初回の生成速度は組ごとに39.99→41.61、41.49→42.11 tok/s。キャッシュ再実行は49.30→49.48、49.05→46.11 tok/s。キャッシュ再実行の全試行で、本体検証50回・生成128 ID・MTP採用76/100・Expertアップロード1,586件/3,271,378,176 B・層ごとの選択IDと転送対象が一致した。

遅かった4行版を同じ組の2行版と比較すると、本体検証は44.00→47.15 ms/回。RTX側で待つMI50の処理完了は15.29→16.51 ms/回、Expertアップロード完了待ちは4.77→5.30 ms/回。層ごとのアップロード完了待ちの差は中央値0 µsだったが、2,400層実行のうち8件で各1.6〜4.4 ms伸び、試行全体で増えた26.6 msのうち26.0 msを占めた。同試行のキャッシュ再実行に最も近いホストサンプル間ではスワップインが28→54 MiB、I/O圧力が0.17→0.21秒で、コンテナのスワップ残量は193→455 MiB。採取粒度は2秒で、個々の転送停滞とページ待ちの因果は確定していない。生ログはGit外の `/tmp/llama-rocm-castagna-lds-rowgroups-8k-multipair-20261123/`。

別のrocprof計測でキャッシュ再実行の各50検証・2,400層を比較した。IQ3_XXS gate/up＋SwiGLUは3.078→2.783 ms/検証、MI50全計算カーネルの区間和は14.047→13.698 ms/検証。downは4.304→4.290 ms/検証だった。ExpertのH2Dは1,586件を全層で照合し、GPU上のコピー区間和は6.82→4.72 ms/検証だった。4行側のプロファイルはCSVのみで、転送の分類はコピー時間の分布と層ごとの件数で確認した。両条件ともこのトレースでは4行側の失速が出ず、通常実行の遅い回で伸びた区間をこのGPUトレースへ直接対応づけることはできない。プロファイラーの終了処理に失敗した2行側も、GPUのカーネル・コピーとHTTP応答が揃った範囲を使用した。生ログはGit外の `/tmp/llama-rocm-castagna-lds-rowgroups-cached-trace-retry-20261123/`。

いつもの5問を4行版ONのみで10セッション実行した。固定3幅・単一バンク・Expert直接DMA・符号復号/LDS先読みON・ログレベル4。プロファイラーを使わず、同じコンテナでサーバーのみ再起動した。各サーバーの終了コードは0で、50応答を完走し、各セッションで640生成ID・本文・MTP採用349/566と4行版の発動を確認した。コンテナ停止時はサーバー終了後に外側の待機コンテナが137で終了した。

生成速度は順に33.71、41.18、41.91、41.40、42.05、42.12、37.68、38.70、40.16、32.01 tok/s。合算38.76 tok/s、中央値40.67 tok/s、本体検証51.51 ms/回。行グループなし・LDS先読みありの保存済み5セッションは37.87 tok/s、中央値38.82 tok/s、本体検証52.84 ms/回だった。モデル・対話・起動設定は揃っているが、過去計測とはGPUバックエンドのバイナリが異なる。10回目は第1・2問でホストI/O圧力が0.96・1.26秒、スワップインが243・307 MiBに達し、本体検証全体は63.61 ms/回、Expert転送の完了待ちは9.25 ms/回だった。過去比較で改善傾向は見えるが、行グループ単独の速度差は未確定。生ログはGit外の `/tmp/llama-rocm-castagna-lds-rowgroups-on10-20261123/`。

同じビルドと条件で4行版ONをもう10セッション実行した。速度は順に42.02、38.06、41.56、35.44、42.50、41.30、42.48、41.98、35.72、42.37 tok/s。合算40.15 tok/s、中央値41.77 tok/s、本体検証49.55 ms/回。前後のバイナリハッシュは一致し、全サーバーが正常終了した。出力640 ID・本文・MTP採用349/566が全10セッションで過去と一致した。前回と合わせたONの20セッションは合算39.44 tok/s、中央値41.35 tok/s。本体検証は50.53 ms/回で、保存済み2行版5セッションの52.84 ms/回に対して約4.4%短かった。第4・9セッションの遅い回ではホストI/O圧力も大きく、行グループだけの速度差は未分離。固定3幅の対象機では通常起動にフラグを追加して採用する。コードの既定値はOFF。生ログはGit外の `/tmp/llama-rocm-castagna-lds-rowgroups-on10-final-20261123/`。

#### IQ2_Sのgate/upでQ8_1入力を共有

`GGML_HIP_GFX906_IQ2_S_PAIRED_DOT=1` は、gfx906のIQ2_S・実3位置・LDSなし・2行のgate/up＋SwiGLUで、gateとupの内積に同じQ8_1入力を使う。通常の固定3幅の起動設定に採用した。量子化形式、重みの配置、積和順序とSwiGLUの式は現行と同じ。符号復号はON、IQ2_SのLDSとLDSなし4行はOFFで使う。

同一のHIPバイナリ、K=2,560、M=640、3位置・top-10、16個の合成Expertで、同じ重み・入力・Expert IDを使用。各条件3回、1回あたり50ウォームアップと1,000グラフ実行。2条件で19,200個のFP32出力は全試行でビット一致した。下表は1グラフあたりの平均時間で、投入と最終同期を含む。

| 条件 | 3回の平均 (µs) | 中央値 (µs) |
| --- | --- | ---: |
| 従来の2行 | 178.823 / 179.118 / 179.225 | 179.118 |
| Q8_1共有 | 167.020 / 167.542 / 167.248 | 167.248 |

gfx906のコードオブジェクトではVGPRが61から56に減った。両版ともSGPR 44、レジスタスピル0、固定LDS 0 B。実機での占有率は未計測。

中央値は6.63%短縮。HIPとCUDAの対象オブジェクトの増分コンパイル、分離HIPライブラリのリンク、6試行の終了コードはすべて0。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq2-paired-dot-20261125/`。実モデルは同じ採用済み設定で下記の固定5問を計測した。現在のトレース値4.877 ms/検証に単体の短縮率を適用する単純計算では約0.32 ms/検証。ほかのGPU演算や転送との重なりで実際の短縮幅は変わる。

##### Q8_1共有を有効にした実モデルの固定5問

Lunaが移植ブランチ `d1addaed1` を増分ビルドし、Docker内の `llama-server` build 12473で固定5問を通常実行1回、rocprofv3計測1回の順に実施した。基準は移植版 `41181e379` の通常実行とNsight Systems＋rocprofv3計測。モデル、ドラフト、起動引数、5問、コンテキストキャッシュの再利用量、正式採用設定は共通。単一バンク・固定3幅・直接DMAにQ8_1共有ONを加え、既定OFFのIQ2_S LDSと4行は明示的に0にした。実行ログでIQ2_S共有、IQ3_XXS LDS 4行、次層先読み、非同期プリフィル・昇格、原本固定と直接DMAの発動を確認した。

| 通常実行 | 前回 | Q8_1共有ON |
| --- | ---: | ---: |
| 生成速度 | 45.18 tok/s | 45.56 tok/s |
| 第1〜5問の生成速度（tok/s） | 36.32 / 45.83 / 46.45 / 49.30 / 49.05 | 36.83 / 45.57 / 46.95 / 50.01 / 49.48 |
| MTP採用/候補 | 358/549 | 358/549 |
| 本体検証（276回の平均） | 44.72 ms | 44.65 ms |
| 応答中スワップアウト（ホスト/コンテナ） | 0 / 0 MiB | 0 / 0 MiB |
| 応答中スワップイン（ホスト/コンテナ） | 19.68 / 15.71 MiB | 17.60 / 0 MiB |

5問の生成640 IDと本文は基準、通常実行、プロファイル実行で一致。MTP採用/候補も各問で一致した。通常実行の速度差は+0.86%。先読みヒットやスワップインも回によって異なるため、各1回から生成速度への寄与は確定しない。

各プロファイルの応答中から幅が実際に3の273検証だけを抽出し、同じ26層・7,098回のMI50 IQ2_S gate/up＋SwiGLUカーネルを照合した。全件でQ8_1共有版のディスパッチを確認。下表は各検証に含まれるIQ2_Sカーネル時間の合計を集計したもので、ほかの演算との重なりを含む。

| IQ2_S融合 | 従来のトレース | Q8_1共有ON |
| --- | ---: | ---: |
| 平均（ms/検証） | 4.877 | 4.344 |
| 中央値（ms/検証） | 4.801 | 4.396 |
| P95（ms/検証） | 4.883 | 4.444 |
| 1カーネル中央値（µs） | 182.40 | 166.88 |

平均は0.533 ms/検証短縮（10.9%）、中央値は0.405 ms短縮（8.4%）。カーネル名のほか、Grid 20,480×30、Workgroup 64×3で幾何条件を照合した。今回のONはrocprofv3のカーネル・ROCTx計測、基準はCUDA側も含む同時トレースなので、全体の生成速度はプロファイラーなしの通常実行で比較した。プロファイラーがCSVを出力したあともサーバーが残ったため、5応答とCSVの保存を確認し、サーバーへTERMを再送した。生ログと親側の集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq2-paired-dot-real-20261125/`。今回の作業で試作フラグの既定値や採用設定は変更していない。

###### Q8_1共有の処理別と層別の再集計

通常ログは固定5問の本体検証276回で正規化。MI50トレースはウォームアップを除く実3位置273検証で正規化した。通常ログのCPU計測には先行GPU計算の完了待ちが含まれる。異なる計測区間やGPUトレース値との足し算は行わない。

| 通常ログの区間（ms/検証） | OFF | ON |
| --- | ---: | ---: |
| 本体検証 | 44.720 | 44.649 |
| ドラフト | 4.182 | 4.192 |
| catch-up | 2.034 | 2.050 |
| CUDA→ROCm・送信元待ち | 14.487 | 14.534 |
| CUDA→ROCm・D2H / H2D投入 | 0.556 / 0.232 | 0.588 / 0.254 |
| ROCm→CUDA・送信元待ち | 14.495 | 14.085 |
| ROCm→CUDA・D2H / H2D | 0.117 / 0.566 | 0.118 / 0.590 |
| Expertコールバック全体 | 6.615 | 6.652 |
| うちExpert H2D完了待ち | 6.331 | 6.339 |
| うちExpert選定 / スロット表更新 | 0.065 / 0.044 | 0.071 / 0.046 |
| 次層先読みH2DのCPU発行（verify3プロファイル） | 1.924 | 0.779 |
| 次層先読みヒット時のCPU待ち（ログ集計） | 3.839 | 3.721 |

通常実行ではROCm→CUDAの送信元待ちが0.410 ms短かった。先読みによる重みの再利用は6,724→6,552件、需要H2Dは11,231→11,403件。先読みH2D発行時間も変動しており、これらはIQ2_Sの中で変更した処理ではない。需要H2D完了待ちと本体検証全体はほぼ同じだった。送信元待ちのうち両GPUとDMAも非活動の時間は、このONのトレースからは計算できない。

| MI50カーネルの合計時間（ms/実3位置検証） | OFF | ON |
| --- | ---: | ---: |
| IQ2_S gate/up＋SwiGLU | 4.877 | 4.344 |
| IQ4_NL down | 3.997 | 3.830 |
| IQ3_XXS gate/up＋SwiGLU | 2.769 | 2.692 |
| Q8_1入力量子化 | 0.519 | 0.497 |
| Q2_0 down | 0.378 | 0.377 |
| Expert出力の加重加算 | 0.259 | 0.253 |
| get_rows | 0.219 | 0.230 |
| IQ4_XS gate/up＋SwiGLU | 0.124 | 0.120 |
| MI50計算カーネル合計 | 13.142 | 12.342 |

各検証のgate/upをMI50の同一ストリームの時刻順に並べ、48層の型順が全検証で同じことを確認した。IQ2_Sの26層すべてで中央値が13.60〜32.64 µs短縮。層0の中央値は265.60→232.96 µsで、ONでも最長。OFFには最大9.99 msの外れ値があったので、10.9%の平均短縮に加え、外れ値の影響を受けにくい1カーネル中央値182.40→166.88 µs（8.5%短縮）も見る。ONとOFFでプロファイラー構成が異なるため、IQ4_NLやIQ3_XXSの差を今回のパッチには帰属しない。

IQ2_Sのソース変更はgate/upの内積でQ8_1入力を共用する部分。入力量子化は別カーネルで回数26,208のまま。重みの復号、積和、wave内リダクション、SwiGLUは融合カーネル内にあり、保存済みのrocprofは個別命令区間の時間を記録していない。比較の元データとスクリプトはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq2-paired-dot-real-20261125/breakdown-*`。

#### 固定3幅のIQ4_NL downの内訳

Q8_1共有・正式採用設定ONのトレースを再利用し、実3位置273検証のうち、45層のIQ4_NL downを12,285回確認した。K=640、M=2,560、3位置×top-10。MI50の同じストリームでdispatch順と形状を照合し、各down直前のSwiGLU出力のQ8_1量子化と、直後のExpert出力の重み付き加算を対応づけた。

| 処理 | 平均 ms/検証 | 1層のカーネル中央値 µs |
| --- | ---: | ---: |
| down入力のQ8_1量子化 | 0.237 | 4.96 |
| IQ4_NL downの行列積 | 3.830 | 85.76 |
| Expert出力の重み付き加算 | 0.237 | 5.12 |
| 合計（GPUカーネル時間） | 4.304 | |

行列積が3処理の約89%。down行列積の層別中央値は層0が138.56 µsで最長、次点は約87.36 µs。層0は以前のトレースでは88.00 µsで、計測条件差を含め再現性は未確認。各工程のカーネル時間は得られるが、記録上は依存するカーネルの時刻が部分的に重なるため、サブµsの隙間は評価しない。カーネル内の重み読み出し、16値テーブル復号、整数内積、wave内の加算は個別計時されていない。

以前の3行詰めは、従来の40/64レーンによる2行計算を60/64レーンに詰め、1 waveで3行を計算する。過去の同じ合成入力・Expert IDの単体比較では行列積中央値が85.60→61.92 µs、VGPR割り当ては32→24（いずれもLDSとscratchは0）。入力のQ8_1量子化は両方3.04 µs。FP32加算順が変わり、76,800出力中24,237個が数値一致、最大絶対差は3.81e-6だった。過去の実モデルは40.77→38.48 tok/sで、生成IDとMTP採用数が異なる。単体では高速化したため、実モデルの失速を3行カーネルの実行時間だけに帰属できない。

##### 2出力行間のQ8_1共有をISAで確認

固定3幅の計測に使ったHIPライブラリと現行ビルドのSHA-256が一致することを確認し、同ビルドの `mmvq.cu.o` からgfx906コードを抽出した。対象は `mul_mat_vec_q_moe<(ggml_type)20, 2, false, false, 0, 1, false>`。トレース上の3位置の作業グループは64×3で、各waveが2出力行を計算する。

内積ループでは各レーンがQ8_1値を2本の `global_load_dwordx2` で `v19:v22` にロードし、両出力行の `v_dot4_i32_i8` が同じ4レジスタをそれぞれ参照する。Q8_1のスケールも1本の `global_load_dword` と1回の `v_cvt_f32_f16` の結果 `v25` を両行のスケール乗算が共用する。重みコードと重みスケールは行ごとに異なるアドレスから読む。したがって同じトークンとExpert順位のQ8_1入力は、現行の2行カーネルですでにレジスタ共有されている。今回の条件では共有を追加する試作や単体再計測は不要。残る候補は、重みロード待ちと復号コストを区別すること。

生の逆アセンブル、シンボル、コードオブジェクトとビルドのハッシュはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-down-isa-20261125/`。

再集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-down-breakdown-20261125/`。旧試作の単体と実モデルのログはそれぞれ `/tmp/llama-rocm-iq4-nl-down-kernel-ab-20261123/`、`/tmp/llama-rocm-iq4-nl-down-wave-20261123/`。

##### IQ4_NL downのメモリ側読み出しと復号を切り分け

Lunaが現行ビルドのgfx906・2行MMVQを、K=640、M=2,560、固定3位置・top-10、同じ入力とExpert IDで測定した。まず通常の16 Expertの合成重みを変えず、直前に別の64 MiBをGPUで読むかどうかだけを変更した。出力76,800要素はビット一致。各条件300回の行列積中央値は、連続→別領域読み出しの順で75.04→78.40 µs、逆順では同じ列順で85.44→78.56 µs。100回ずつのカウンター計測でTCC外部読み出し要求とTCCミスの平均差がともに0.004%未満だったため、この操作からメモリ側読み出しの寄与は評価できない。

次に、全Expertが同じ値の重みを持つ合成データを用意し、16面を別アドレスに置く条件と、`nb[2]=0` のビューで全Expertを同じ1面に参照させる条件を比較した。重み値・入力・Expert ID・カーネル名・Grid 81,920×30・Workgroup 64×3が共通。通常トレースの両順とカウンター計測で、出力76,800要素はビット一致した。

| 計測（各条件50回ウォームアップ後） | 16面を別アドレス | 1面を共有 |
| --- | ---: | ---: |
| 通常トレース・別アドレス→共有、中央値（各300回） | 78.08 µs | 75.20 µs |
| 通常トレース・共有→別アドレス、中央値（各300回） | 85.12 µs | 71.68 µs |
| カウンター付き、中央値（各100回） | 75.20 µs | 72.00 µs |
| `TCC_EA_RDREQ_sum`、1 dispatch平均 | 194,378 | 7,424 |
| `TCC_MISS_sum`、1 dispatch平均 | 393,495 | 19,591 |
| `SQ_INSTS_VALU` / `SQ_INSTS_VMEM_RD`、1 dispatch | 6,643,200 / 307,200 | 6,643,200 / 307,200 |

メモリ側への読み出し要求は96.2%、TCCミスは95.0%減った。カウンター付きの中央値は4.3%短縮し、通常トレースも両順とも1面のほうが短いが、差は3.7〜15.8%で順序間のばらつきがある。大半の時間は1面を共有しても残る。残った時間にはキャッシュからの読み出し、テーブル復号、内積、waveリダクション、書き出しが含まれるため、復号だけの時間は分離できていない。

現行ISAの内積ループ本体には `v_perm_b32` が24個、整数内積 `v_dot4_i32_i8` が8個ある。次は2行とFP32加算順を維持し、IQ4_NLの16値テーブル復号の命令列を短縮する案を、元の異なる16 Expert重み・同じ入力・同じExpert IDで比較する。測るのはカーネル時間、メモリ要求、出力ビット。生ログ、カウンター、解析コードはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-down-bottleneck-20261125/`。推論カーネルは今回の調査では変更していない。

##### IQ4_NL downの復号セレクタを短縮する試作

`GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE=1` で、gfx906、実3位置、top-10、K=640、M=2,560の非融合2行MMVQに適用する。下位3ビットの16値テーブル参照と最終選択の `v_perm_b32` は維持し、各ニブルの上位1ビットをバイト選択位置へ直接シフトし、`v_and_or_b32` で選択マスクと固定セレクタを合成する。重み形式、整数内積の順序、FP32の積和・wave加算順と出力配置は現行と同じ。既定OFF。

最初のC++式はclangで合成命令にまとまらず、内積ループが105→107命令だった。明示した `v_and_or_b32` を使う最終版では105→103命令。合成命令は0→8回、`v_perm_b32` 24回、整数dot4 8回、FP32 FMA 2回は共通。コンパイラがロードを分けたため、ループ内のロード命令は7→9、waitcntは4→8になった。

Lunaが同一の分離HIPライブラリを使い、異なる重みを持つ合成16 Expert・同じ入力・同じExpert IDでON/OFFを比較した。各条件50回ウォームアップ後に1,000回ずつ、順序を反転して2組採取した。別のハードウェアカウンター計測は各200回。全試行のFP32出力76,800要素はビット一致。カーネル名とONログで分岐を確認し、Grid 81,920×30・Workgroup 64×3は共通。

| 指標 | OFF | ON |
| --- | ---: | ---: |
| カーネル中央値、OFF→ON | 85.280 µs | 81.922 µs |
| カーネル中央値、ON→OFF | 85.281 µs | 81.920 µs |
| カウンター付き中央値 | 75.202 µs | 72.321 µs |
| 外部メモリへの読み出し要求、dispatch平均 | 194,400 | 194,427 |
| L2ミス、dispatch平均 | 393,495 | 393,514 |
| VALU命令、dispatchあたり | 6,643,200 | 6,374,400 |
| VMEM読み出し命令、dispatchあたり | 307,200 | 384,000 |

カーネルの中央値は両順とも約3.9%短縮。外部読み出し要求とL2ミスの変化は0.02%未満で、VMEM読み出し命令は25%増、VALU命令は4.0%減。現行環境の合成条件における結果。実モデルの生成速度とMTP採用数は未計測。生ログ・ISA・解析結果はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-compact-decode-20261125/`。最初にライブラリの指定を誤り通常ビルドをロードした4回は集計から除き、分離HIPライブラリのパスとシンボルを確認した再測定だけを使った。

###### 復号短縮ONで固定5問を実モデル計測

Lunaが `e3883094f` を増分ビルドし、Docker内の `llama-server` build 12479で通常実行1回とrocprofv3計測1回を逐次実施した。基準は `d1addaed1` の[IQ2_S共有ON固定5問](#q8_1共有を有効にした実モデルの固定5問)。固定3幅・単一バンク・直接DMA・全採用設定ONを共通にし、`GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE=1` を加えた。起動引数、モデル、ドラフト、プロンプト、再利用コンテキストトークン数は共通。通常ログでIQ4_NL復号短縮、IQ2_S入力共有、IQ3_XXS LDS 4行、次層先読み、非同期プリフィル・昇格を確認。

| 通常実行 | 前回 | 復号短縮ON |
| --- | ---: | ---: |
| 5問の合算生成速度 | 45.56 tok/s | 45.19 tok/s |
| 第1〜5問の生成速度（tok/s） | 36.83 / 45.57 / 46.95 / 50.01 / 49.48 | 36.79 / 45.94 / 46.49 / 49.61 / 47.84 |
| MTP採用/候補 | 358/549 | 358/549 |
| 本体検証（276回の平均） | 44.649 ms | 44.597 ms |
| 応答中スワップアウト（ホスト/コンテナ） | 0 / 0 MiB | 0 / 0 MiB |
| 応答中スワップイン（ホスト/コンテナ） | 17.60 / 0 MiB | 17.45 / 12.79 MiB |

通常とプロファイルの両方で、5問の生成640 ID・本文・各問のMTP採用/候補は基準と一致。通常実行は−0.83%。各1回の観測で、生成速度への寄与は確定しない。

| ROCmトレースのIQ4_NL down | 前回 | 復号短縮ON |
| --- | ---: | ---: |
| 平均（ms/検証） | 3.830 | 3.712 |
| 中央値（ms/検証） | 3.882 | 3.772 |
| P95（ms/検証） | 3.950 | 3.825 |
| カーネル1回の中央値（µs） | 85.76 | 82.56 |
| 前段のQ8_1量子化（平均ms/検証） | 0.237 | 0.236 |
| 後段のExpert重み付き加算（平均ms/検証） | 0.237 | 0.241 |

両試行の実3位置273検証から同じ45層を比較した。復号短縮のカーネルシンボルは12,285回すべてにあり、Grid 81,920×30・Workgroup 64×3。IQ4_NL downの平均は0.118 ms/検証（3.08%）短縮し、45層中44層でカーネル中央値が短くなった。層0は138.56→140.64 µs。タイムライン計測は通常実行の速度集計と分離した。試作は既定OFF。生ログ、ハッシュ、計測結果はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-compact-decode-real-20261125/`。

###### 復号短縮ONと前回の通常ログを処理別に比較

ウォームアップを除いた固定5問の本体検証276回で通常実行を正規化。生成ID・本文・MTP採用数と、問ごとの検証回数66/57/57/42/54は一致。GPU間受け渡しはホスト計測。送信元待ちは先行GPUの計算完了待ちも含み、転送や同期待ちを本体検証時間に重ねて足さない。

| 処理（ms/検証） | 前回 | 復号短縮ON | 差 |
| --- | ---: | ---: | ---: |
| 本体検証 | 44.649 | 44.597 | −0.052 |
| Expert H2D完了待ち | 6.339 | 6.386 | +0.047 |
| RTX→MI50受け渡しのホスト区間合計 | 15.387 | 15.347 | −0.040 |
| うち送信元待ち | 14.534 | 14.503 | −0.031 |
| うちD2H / H2D投入 | 0.588 / 0.254 | 0.580 / 0.254 | −0.009 / 約0 |
| MI50→RTX受け渡しのホスト区間合計 | 14.838 | 14.766 | −0.073 |
| うち送信元待ち | 14.085 | 14.009 | −0.076 |
| うちD2H / H2Dのホスト計測 | 0.118 / 0.590 | 0.118 / 0.593 | 約0 / +0.004 |
| ドラフト | 4.192 | 4.205 | +0.013 |
| ドラフトcatch-up | 2.050 | 2.057 | +0.007 |

| 5問の差（今回−前回、ms/応答） | 第1問 | 第2問 | 第3問 | 第4問 | 第5問 | 合計 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 生成タイマー | +4.16 | −22.44 | +26.71 | +20.90 | +87.93 | +117.25 |
| 本体検証 | −20.52 | −52.26 | +2.36 | −0.02 | +56.19 | −14.26 |
| Expert H2D完了待ち | +3.95 | +1.10 | +0.64 | +1.19 | +6.24 | +13.10 |
| MI50→RTX送信元待ち | −0.02 | −25.10 | −2.79 | −6.19 | +13.18 | −20.92 |

第5問で生成時間差の約75%が発生。本体検証も同問で56.19 ms増えた。5問全体では本体検証・単位置decode・ドラフト・catch-upの計測区間の合計は14,086.08→14,077.86 ms（−8.22 ms）、生成タイマーは14,046.02→14,163.27 ms（+117.25 ms）だった。両者の差分のずれ125.47 msは、応答単位のフェーズ計測と、最初のトークンから最後のトークンまでを測る生成タイマーの範囲が異なるため、特定のCPU処理に帰属できない。IQ4_NL downの0.118 ms/検証短縮は別のrocprof試行で計測した値。

集計スクリプトと元の値はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-compact-decode-real-20261125/compare-response-phases.py` と `parent-response-phases.json`。

###### 復号短縮だけをON→OFF→ON→OFFで再比較

Lunaが既存の `e3883094f` ビルドをハッシュで照合し、同じコンテナで `llama-server` だけを毎回再起動した。正式採用フラグ、固定3幅、単一バンク・直接DMA、モデル・プロンプト、ウォームアップとその後のスロット消去の手順をそろえ、`GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE` だけを切り替えた。4回とも通常実行で、ホストの `vm.compact_unevictable_allowed=0`。初回のランナーは非同期昇格、非同期プリフィル、次層先読みを継承していなかった。初回バッチを打ち切って隔離し、正式採用フラグの完全一致を確認した別の4回を採用した。

| 実行順 | 5問全体（tok/s） | 第5問（tok/s） | 第5問の生成（ms） | 第5問の本体検証合計（ms） | 第5問のExpert H2D完了待ち（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 ON | 45.68 | 49.56 | 2562.78 | 2224.84 | 149.80 |
| 2 OFF | 45.18 | 49.24 | 2579.18 | 2244.55 | 149.36 |
| 3 ON | 45.51 | 49.43 | 2569.37 | 2224.78 | 149.72 |
| 4 OFF | 45.60 | 49.40 | 2570.81 | 2223.47 | 149.59 |

5問全体の2回合算はON 45.60、OFF 45.39 tok/s（+0.46%）。隣接ペアのON−OFF差は+0.50、−0.09 tok/sで方向が揃わず、条件間の差は今回の反復で見えたばらつきに収まる。前回のONで第5問が47.84 tok/s（2654.46 ms）まで落ちた事象は再現せず、今回のONの第5問は各ペアで16.40 ms、1.43 ms短かった。第5問のExpert転送待ちは149.36〜149.80 msで近い。

各回とも640生成IDと本文が基準と一致し、MTP採用数は全5問で一致（計358/549）、検証各276回。応答中のスワップアウトは各回ともホスト・コンテナ0 MiB。ホストスワップインは実行順に43.77 / 335.85 / 28.89 / 83.22 MiB、コンテナは17.12 / 11.72 / 12.39 / 14.66 MiB。全20応答完走、全サーバー終了コード0、ランナー終了コード0。計測と解析はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-25/rocm-iq4-nl-compact-decode-abab-20261125/corrected/`。

2026-11-25、単体・実モデルともにIQ4_NL downのカーネルが短縮し、通常実行の反復で出力とMTP採用数が一致し、第5問の失速も再現しなかったため、移植ブランチの固定3幅の通常起動で `GGML_HIP_GFX906_IQ4_NL_DOWN_COMPACT_DECODE=1` を採用した。全体速度差の+0.46%は今回の反復のばらつきに収まる。個別比較は `0` を指定する。

#### 固定3幅のIQ2_Sへの横展開

統合版の固定5問・281検証では、gfx906のgate/up＋SwiGLUの11.879 ms/検証のうち、IQ2_Sが7.032 ms（26層）、IQ3_XXSが4.722 ms（21層）、IQ4_XSが0.125 ms（1層）だった。まず時間の大きいIQ2_Sに絞る。

- gfx906の実3位置・gate/up＋SwiGLU融合で、IQ2_Sの参照テーブルとQ8_1入力をLDSに置き、次の重みブロックを先読みする。符号復号は従来のIQ2_Sと同じ計算を使う。
- 同じLDSを2行ずつ2組で再利用し、ワークグループあたり4行を処理する。内積長2,560・出力幅640・10 Expert選択の条件に限定する。
- 初期実装では既存の2つのLDSフラグをIQ3_XXSと共用した。単体確認は同じ入力・重み・Expert IDでLDSなし、LDSあり2行、LDSあり4行の出力を照合した。フラグ分離後の試験は[起動フラグ一覧](#固定3幅の起動フラグ一覧)を参照。

MI50で直接DMAと同じ形式のExpertストライドを使った合成入力を確認した。符号復号ONで3構成とも正常終了し、19,200個のFP32出力がビット一致した。ログでIQ2_SのLDS先読みと4行処理それぞれの発動を確認した。IQ2_Sは参照テーブルと入力にワークグループあたり16,832 BのLDSを使う。合成入力の検証データはGit外の `/tmp/llama-rocm-iq2s-lds-check.flxNHu/`。

`db59c9792` に未コミットのIQ2_S差分を加え、CUDA/HIPとサーバーを増分ビルドした。固定3幅・単一バンク・直接DMA・LDS両フラグONで、同じDockerコンテナ内のサーバーだけを再起動して固定5問を10回実行した。各回でIQ2_Sの4行処理が発動し、全50応答が完走。1回あたり640生成ID、本文、MTP採用349/566は比較対象と一致した。

10回の生成速度は順に40.81、41.98、32.19、38.80、42.32、34.95、34.97、30.91、32.03、42.14 tok/s。合算36.59 tok/s、中央値36.89 tok/s、本体検証54.86 ms/回。IQ2_S追加前の同設定20回は合算39.44 tok/s、中央値41.35 tok/s、本体検証50.53 ms/回だった。遅かった第8回は5問の区間でホストのスワップイン338 MiB、I/O PSI full 1.48秒、Expert転送完了待ち13.75 ms/検証を記録した。別時点の過去ログとの比較で、カーネル単体の寄与は未分離。速度向上は確認できなかった。生ログはGit外の `/tmp/llama-rocm-castagna-lds-10sessions-20261124/`。

Astraレビューでは、LinuxのExpert原本の常時ページ固定 `85e2ae78a` が `a27f8e33f` で取り込まれており、第8回の応答前の `smaps` で固定済み6領域に `Swap: 0` を確認した。同じ時点で `llama-server` の約111 MiBがスワップ上にあり、主な内訳は固定範囲外の匿名マッピング49.2 MiBとヒープ45.1 MiB。実行前からホスト全体では10.66 GiB使用していた。第8回の応答区間でコンテナのスワップ残量は最大440.1 MiBに達した。約26.8 GiBのPLEはファイルマップから遅延読み込みするため、スワップと同時に通常のファイルI/Oも発生し得る。応答中のプロセス別 `VmSwap` は採取しておらず、どの領域が追加で退避されたかや、転送待ちの増加分が何に起因するかは未特定。

##### スワップの再現計測

`dd27b2540` の固定3幅・単一バンク・Expert直接DMA・IQ2_SのLDS4行を同じバイナリで5回再計測した。[採取スクリプト](../scripts/collect_swap_telemetry.py)で、サーバーの `VmSwap`、cgroupの `memory.stat`、ホストのページ回収・デバイス別I/Oを0.75秒間隔および各応答の前後に記録した。全25応答が完走し、各回で生成640 ID・本文・MTP採用349/566が前回と一致した。生成の合算は38.08 tok/s、中央値39.69 tok/s。

第1回の第2問は18.03 tok/s。応答の前後でサーバーの `VmSwap` は175→507 MiB、cgroup内のスワップアウトは290 MiB。約1秒でcgroupの `file` が低下し、問の前後では3.72→1.20 GiBだった。`shmem` はほぼ一定で、ページ回収は主に `kswapd`。同区間の共有モデルドライブの読み込みは約15 MiBで、スワップ領域があるOSドライブでは読み込み約112 MiB、書き込み約455 MiBだった。Expert転送完了待ちは2.39秒。第2回の同じ問は41.65 tok/s、cgroupスワップアウト0、転送完了待ち0.37秒だった。

第1回の応答前後の `smaps` では、ヒープの退避量が82.9→290.0 MiB、固定済みExpert原本は6領域とも `Swap: 0` だった。物理メモリの回収時に、通常のファイルキャッシュが破棄され、固定対象外のサーバーの匿名ページが追加で退避された。ヒープ内の個別アロケーションと、ページングがGPUの転送待ちに寄与した時間までは未分離。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq2-swap-diagnostic-20261124/session-batch-01/`。

##### IQ2_SのLDSなし・2行・4行の単体比較

実3位置・内積長2,560・出力幅640・10 Expert選択で同じ合成入力、重み、Expert IDを使った。プロファイラーなしで50回のウォームアップ後に1,000回のグラフを測り、順序を変えて各3回実行した。別にカーネルトレースだけの1,000回と、LDSカウンター採取を行った。すべての構成で19,200個のFP32出力がビット一致した。

| 項目 | LDSなし | LDSあり2行 | LDSあり4行 |
| --- | ---: | ---: | ---: |
| グラフ時間（3回の中央値、µs） | 177.98 | 204.74 | 175.82 |
| 融合カーネル時間（トレースの中央値、µs） | 165.44 | 196.40 | 168.16 |
| LDS割り当て（KiB/ワークグループ、ハードウェア割り当て単位） | 0 | 16.5 | 16.5 |
| HIPによる占有率上限 | 37.5% | 22.5% | 22.5% |
| LDSバンク競合率（rocprof中央値） | 0.00% | 7.10% | 8.20% |
| 検証1層のWavefront発行総数 | 9,600 | 9,600 | 4,800 |

MI50の1 CUあたりLDSは64 KiB。LDSありは同時に3ワークグループまでで、1ワークグループあたり3 Wavefront。HIPの理論上限はLDSなしで15/40 Wavefront、LDSありで9/40 Wavefrontだった。実行中の常駐Wavefront数は利用可能なカウンターからは測れなかった。4行は1回配置したLDSデータを再利用し、発行数を半分にして2行版の遅れを取り戻した。LDSなしとの差はグラフ全体で約1%短縮、融合カーネルの中央値では約2%増加で、安定した優位は確認できなかった。今回の3条件は単体で比較し、実モデルの再現計測は4行で行った。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq2-swap-diagnostic-20261124/iq2-synthetic/`。占有率の出力は同ルートの `iq2-code-object/occupancy.txt`。

##### IQ2_SのLDS先読みなしで出力2行と4行を比較

gfx906の実3位置・内積長2,560・出力幅640・10 Expert選択のgate/up＋SwiGLU融合を使い、LDSに参照テーブルとQ8_1入力を置かずに4行を2行ずつ処理する。符号復号を両条件で有効にし、同じビルドで2行と4行の出力、融合カーネル時間、LDS割り当て、占有率上限を比較する。

`GGML_HIP_GFX906_IQ2_S_NO_LDS_ROW_GROUPS=1` で対象のIQ2_Sだけを4行に切り替える。既定はOFF。ONではIQ2_SのLDS先読みより優先する。フラグ分離前の計測では共有LDSフラグを両条件でOFFにし、50回のウォームアップ後に同じグラフを1,000回実行した。順序を変えた各3回で19,200個のFP32出力はビット一致した。

| 項目 | LDS先読みなし・2行 | LDS先読みなし・4行 |
| --- | ---: | ---: |
| グラフ時間（3回の平均、µs） | 177.43 | 209.64 |
| 融合カーネル時間（トレースの中央値、µs） | 165.12 | 197.76 |
| LDS割り当て（B/ワークグループ） | 0 | 0 |
| 使用VGPR数（コードオブジェクト） | 61 | 70 |
| 占有率上限（HIP） | 37.5% | 30.0% |

4行処理はワークグループ数を3,200から1,600に減らしたが、融合カーネル時間は19.8%増えた。LDS先読みなしの比較では、従来の2行を使う判断とした。実モデル未計測。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq2-no-lds-rows-20261124/`。

##### IQ2_SだけLDS先読みと4行を有効にした固定5問

フラグを分離した `dd27b2540` からの作業差分をCUDA/HIPで増分ビルドした。IQ2_SのLDS先読みと4行だけをONにし、IQ3_XXSのLDSとIQ2_SのLDSなし4行はOFF。固定MTP 3幅・単一バンク・直接DMA・ページ固定を共通にして、同じコンテナ内でサーバーだけを再起動しながら固定5問を3回実行した。全15応答を完走し、IQ2_Sの4行だけ発動した。各回で保存済みの両型LDS ONと640トークンのID・本文・MTP採用349/566が一致した。

生成は41.05、34.21、37.00 tok/s。合算37.21 tok/s、中央値37.00 tok/s、本体検証53.90 ms/回。以前の両型LDSなし5回は合算36.86 tok/s、両型LDSありの再現計測5回は38.08 tok/s。異なる時点とビルドの計測で、今回の差だけでは速度向上を判定できない。

各5問の前後でコンテナのスワップアウトは0、17.12、55.80 MiB。サーバーの `VmSwap` の最大は3回目の241.48 MiB。2回目の第3問は22.70 tok/sだったが、その問のコンテナのスワップアウトは0.2 MiB、サーバーの `VmSwap` は約94→93 MiBだった。スワップは残っているが、この失速に大きなスワップ増加は伴わなかった。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq2-only-lds4-20261124/`。

##### IQ2_SだけLDS先読みあり・2行で固定5問

直前の4行と同じサーバー・CUDA・HIPバイナリを使い、`GGML_HIP_GFX906_IQ2_S_LDS_ROW_GROUPS=0` だけを変更した。固定MTP 3幅・同じ5問を3回実行し、全15応答が完走。IQ2_S先読みあり2行を全回のログで確認し、各回の生成640 ID・本文・MTP採用349/566は4行と一致した。

生成は39.21、40.49、40.52 tok/s。4行から2行で合算37.21→40.06 tok/s、中央値37.00→40.49 tok/s、本体検証53.90→49.63 ms/回、Expert転送完了待ち9.98→9.36 ms/検証。今回の2行では5問の中にコンテナのスワップアウトはなく、スワップインは各回19.71〜30.41 MiB。4行のスワップアウトは各回0、17.12、55.80 MiBだった。順次計測でホストのスワップ状況に差があり、カーネル単体では2行が遅かったため、実モデルの速度差は行数だけには帰属できない。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq2-only-lds2-20261124/`。

##### IQ3_XXSだけLDS先読みを有効にした2行と4行の再比較

同じバイナリ、固定MTP 3幅・単一バンク・Expert直接DMAで、IQ2_SのLDSをOFF、IQ3_XXSのLDS先読みをONにした。変更したのは `GGML_HIP_GFX906_IQ3_XXS_LDS_ROW_GROUPS` のみ。同じコンテナ内でサーバーを再起動し、固定5問を2行→4行、4行→2行、2行→4行の順で実行した。全30応答が完走し、各回の640生成ID・本文・MTP採用349/566は一致した。4行側の3位置の発動と、IQ2_SのLDS未発動をログで確認した。

| 項目 | 2行 | 4行 |
| --- | ---: | ---: |
| 各組の生成速度（tok/s） | 37.58、41.72、42.02 | 34.90、40.69、42.23 |
| 生成速度・合算（tok/s） | 40.33 | 39.01 |
| 生成速度・中央値（tok/s） | 41.72 | 40.69 |
| 本体検証（ms/回） | 49.30 | 51.17 |
| Expert転送完了待ち（ms/検証） | 10.18 | 10.23 |

最初の4行の回はコンテナのスワップアウト96.58 MiB、残り5回は0だった。スワップインは全回で発生した。全回の合算は2行が約3.4%速かった一方、第3組は42.02と42.23 tok/sでほぼ同じだった。この6回だけで行数単独の優位は確定しない。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq3-lds-rows-ab-20261124/`。

##### rocprofでIQ3_XXSとIQ2_Sを量子型別に計測

同じバイナリと固定5問でIQ3_XXSのLDS先読みあり2行・4行を各1回トレースした。IQ2_SはLDSなし2行で共通。各回の生成ID・本文・MTP採用349/566は一致した。ROCTxの開始・終了マーカーで実3位置の本体検証を各281回切り出し、[型別レポート](../scripts/report-rocm-verify-kernels.py)でMI50のカーネルを集計した。4行のグリッドはテンプレートの行グループ数を含めて分類する。

| Expertカーネル | 2行 平均（ms/検証） | 4行 平均（ms/検証） | 2行 中央値 | 4行 中央値 | 2行 p95 | 4行 p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gate/up＋SwiGLUのIQ3_XXS | 6.228 | 2.783 | 3.059 | 2.766 | 3.113 | 2.821 |
| gate/up＋SwiGLUのIQ2_S | 5.073 | 6.415 | 4.768 | 4.758 | 4.843 | 4.839 |
| gate/up＋SwiGLUのIQ4_XS | 0.125 | 0.125 | 0.124 | 0.124 | 0.128 | 0.129 |
| downのIQ4_NL | 3.949 | 4.564 | 3.895 | 3.893 | 3.959 | 3.953 |
| downのQ2_0 | 0.378 | 0.378 | 0.378 | 0.378 | 0.379 | 0.379 |

IQ3_XXSは各5,901回、IQ2_Sは各7,306回。IQ3_XXSの中央値は4行で約9.6%短く、IQ2_Sは同程度。平均は2行側のIQ3_XXSで最大888.7 ms、4行側のIQ2_Sで最大456.5 msの長い起動を含むため、行数による通常時の差には中央値とp95を使う。トレース中の本体検証全体は59.30→64.41 ms/回。計測対象はカーネルとマーカーで、SDMAのコピーは採っていない。

rocprof終了時に一時ファイルの読み込みでエラーが出たため、書き込み可能な `ROCPROF_TMPDIR` を実行ごとに明示して再収集した。生ログと型別レポートはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq3-lds-profile-ab-20261124/`。集計例は `python3 fork-docs/scripts/report-rocm-verify-kernels.py <host-marks.csvとrocprof CSVをまとめたディレクトリ> --width 3 --json <出力先>`。

##### IQ2_SまたはIQ3_XXSだけ先読みを有効にした4条件比較

同じバイナリ、固定MTP 3幅・単一バンク・直接DMAで、同じコンテナ内のサーバーを再起動して固定5問を各条件1回実行した。順序はIQ2_S・2行、IQ3_XXS・4行、IQ3_XXS・2行、IQ2_S・4行。指定した量子型だけがLDS先読みを使った。全20応答を完走し、各回の640生成ID・本文・MTP採用349/566は一致した。

| LDS先読みを有効にした型 | 行数 | 今回の生成（tok/s） | 今回の本体検証（ms/回） | 今回のコンテナのスワップアウト（MiB/5問） | 過去3回の生成合算（tok/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 2 | 28.37 | 72.46 | 237.87 | 40.06 |
| IQ2_S | 4 | 30.86 | 66.06 | 241.14 | 37.21 |
| IQ3_XXS | 2 | 41.95 | 47.17 | 0 | 40.33 |
| IQ3_XXS | 4 | 35.90 | 55.93 | 71.81 | 39.01 |

今回の4条件ではコンテナのスワップアウト量が異なり、IQ2_Sの2行と4行は過去3回の合算から速度の順序が逆転した。過去の計測は別の実行系列として扱う。今回の通常実行のログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq-lds-4way-20261124/session-batch-01/`。

4条件の `smaps` では、Expert原本6領域・19.56 GiBは応答前後とも全回 `Swap: 0`。IQ2_S・2行のサーバーヒープの退避は74.7→249.8 MiB、4行は61.2→219.6 MiBだった。両回でコンテナの通常ファイルキャッシュ（`memory.stat` の `file - shmem`）が約4.0 GiBから0.03〜0.07 GiBまで減り、ページ回収は主に `kswapd` が実行した。IQ3_XXS・4行でもキャッシュが4.49→0.05 GiBとスワップアウト71.81 MiBを記録。IQ3_XXS・2行ではキャッシュが約2.50 GiB残り、応答中の追加スワップアウトは0だった。開始前のホスト全体のスワップ残量は約11.02 GiB。LDSの変更はGPUローカルの共有メモリを使い、どのホスト側アロケーションが圧迫を増やしたかは `smaps` から特定できない。

rocprofはIQ2_SだけONの2行・4行を各1回追加し、同条件の保存済みIQ3_XXSだけONの2行・4行と比較した。全条件で実3位置の検証は各281回、呼び出しは各条件IQ2_Sが7,306回、IQ3_XXSが5,901回だった。保存済みIQ3のトレースと今回のIQ2のトレースで、固定5問の出力およびMTP採用も一致した。

| LDS先読みを有効にした型 | 行数 | IQ2_Sの融合カーネル中央値（ms/検証） | IQ3_XXSの融合カーネル中央値（ms/検証） |
| --- | ---: | ---: | ---: |
| IQ2_S | 2 | 5.727 | 4.121 |
| IQ2_S | 4 | 4.895 | 4.131 |
| IQ3_XXS | 2 | 4.768 | 3.059 |
| IQ3_XXS | 4 | 4.758 | 2.766 |

先読みを有効にした型の融合カーネルは、4行でIQ2_Sが14.5%、IQ3_XXSが9.6%短くなった。IQ2_Sの中央値はLDSあり4行で4.895 ms、LDSなし2行で4.758〜4.768 msだった。今回の通常実行で最速だったのはIQ3_XXSのみON・2行。追加したIQ2_Sの型別レポートは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq-lds-4way-20261124/report/`、既存IQ3_XXSのレポートは `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq3-lds-profile-ab-20261124/report/`。

##### `--cache-ram 0` で固定5問を再計測

IQ2_SだけLDS先読みON・2行、固定MTP 3幅、1スロット、Expert直接DMAの同じサーバー・バックエンドで、起動引数に `--cache-ram 0` を加えて固定5問を3回実行した。起動ログはRAM上のプロンプトキャッシュが無効、コンテキストチェックポイント上限は従来どおり32。`cache_prompt=true` の同一スロットで全回のキャッシュ再利用は0、190、397、593、856トークン、チェックポイントは112.610 MiBを5個。全15応答が完走し、各回の生成640 ID・本文・MTP採用349/566は一致した。

生成は40.17、39.68、35.62 tok/s、合算38.38 tok/s、本体検証52.07 ms/回。応答中のコンテナのスワップアウトは3回とも0、スワップインは29.83、21.74、26.62 MiB。既定の8192 MiBで測った同条件の別系列3回は合算40.06 tok/s、本体検証49.63 ms/回、スワップアウト0。4条件比較のIQ2_S・2行では、RAM上のプロンプトキャッシュは第1問の開始時に0件・0 MiBで、その後の保存ログはなく、コンテナは約238 MiBをスワップアウトした。今回の実験で、RAM上のプロンプトキャッシュと、スロット内の再利用やチェックポイントを切り分けた。スワップアウトが0だったこととフラグの因果は未確定。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-cache-ram-zero-20261124/`。

##### サーバー起動中のLDS切り替え

`LLAMA_HIP_GFX906_LDS_MODE_FILE` にコンテナ内の設定ファイルの絶対パスを指定する。Dockerではファイルを含むディレクトリをマウントする。下記の例ではコンテナ内のファイル名を `/lds-config/modes` とする。

```bash
--mount "type=bind,src=$lds_config_dir,dst=/lds-config,readonly" \
-e LLAMA_HIP_GFX906_LDS_MODE_FILE=/lds-config/modes
```

ファイルには `IQ2_S` と `IQ3_XXS` の両方を記載する。`off` はLDS先読みなし・2行、`2` はLDS先読みあり・2行、`4` はLDS先読みあり・4行。例えばIQ2_Sだけ先読みあり・2行に切り替えるには、ホスト側で次のようにファイルを置き換える。

```bash
tmp=$(mktemp "$lds_config_dir/.modes.XXXXXX")
printf 'IQ2_S=2\nIQ3_XXS=off\n' > "$tmp"
mv -- "$tmp" "$lds_config_dir/modes"
```

設定はサーバーの全スロットがアイドルのときに、次のリクエストへ反映する。変更時にHIPの前の処理を同期し、影響を受けるHIP Graphを再キャプチャする。`GGML_HIP_GFX906_IQ_SIGN_DECODE=1` も起動時に指定する。性能比較では条件間でスロットを消去し、最初の問のキャッシュ再利用数が0であることを確認する。

`--cache-ram 0` で単一コンテナ・サーバーPID 13を使い、モデルロード1回で4条件を検証した。各条件で8トークンのウォームアップを入れ、スロットを消去してから固定5問を実行。全20応答を完走し、各条件でモード反映と該当カーネルの起動をログで確認した。各条件のKV再利用数は0、190、397、593、856だった。

| LDS先読みON | 行数 | 生成速度（tok/s） | 本体検証（ms/回） | MTP採用 | コンテナのスワップアウト（MiB/5問） |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_Sのみ | 2 | 40.15 | 51.26 | 358/549 | 0 |
| IQ2_Sのみ | 4 | 39.48 | 52.69 | 361/543 | 242.78 |
| IQ3_XXSのみ | 2 | 48.00 | 42.82 | 363/537 | 56.41 |
| IQ3_XXSのみ | 4 | 41.88 | 48.35 | 355/552 | 20.79 |

固定5問の生成ID・本文は条件間および過去の再起動ありの実行と異なった。新しく起動したサーバーでIQ2_S・2行を固定して第1問を対照計測すると、最初の応答は過去の `--cache-ram 0` と一致した。同じ設定・PIDでスロットを消去して再実行すると、キャッシュ再利用数は0のまま生成IDとMTP採用が変わった。MTP採用は初回65/123、スロット消去後67/118、8トークンのウォームアップと再消去の後69/115。フラグ切り替えを伴わない対照にも差が出るため、4条件の表は切り替え経路の動作確認として扱う。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-live-lds-cache-ram-zero-20261124/`。

##### ウォームアップを揃えた2巡のライブ切り替え計測

`--cache-ram 0`、固定MTP 3幅、Expert直接DMAの同じバイナリを使い、4条件を順序を変えて2回ずつ実行した。各回とも同じ8トークンのウォームアップを行い、スロットを消去して固定5問を計測。全40問が同じPIDで完走し、モデルロードは1回、モードの反映は8回だった。全回のKV再利用数は0、190、397、593、856。

| LDS先読みON | 行数 | 1巡目（tok/s） | 2巡目（tok/s） | 合算（tok/s） | 本体検証（ms/回） | MTP採用（2回合計） | コンテナのスワップアウト（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ2_Sのみ | 2 | 40.36 | 46.61 | 43.26 | 46.93 | 714/1103 | 0 |
| IQ2_Sのみ | 4 | 41.11 | 46.40 | 43.60 | 45.68 | 704/1121 | 192.12 |
| IQ3_XXSのみ | 2 | 45.99 | 49.82 | 47.83 | 43.09 | 727/1076 | 75.47 |
| IQ3_XXSのみ | 4 | 42.37 | 49.23 | 45.54 | 44.75 | 718/1089 | 0 |

同じ設定の2巡でも生成ID・本文が変わった。全条件で2巡目の速度が上がり、2巡目の応答中はコンテナのスワップアウトが0だった。IQ2_Sの合算差は約0.8%、IQ3_XXSは2行が両巡で速かった。速度はこの順次実行の観測値で、行数単独の効果は未確定。生ログはGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-live-lds-warmup-ab-20261124/`。


ウォームアップを除いた本体検証と関連区間の内訳。プリフィルは5問の実測合計を2巡で平均し、残りの時間は各条件の本体検証回数で正規化した。

| LDS先読みON | 行数 | プリフィル（秒/5問） | 本体検証（ms/回） | ドラフト（ms/回） | catch-up（ms/回） | Expert H2D完了待ち（ms/回） | MI50転送元待ち（ms/回） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ2_Sのみ | 2 | 3.94 | 46.93 | 4.19 | 2.06 | 6.75 | 17.12 |
| IQ2_Sのみ | 4 | 3.75 | 45.68 | 4.21 | 2.11 | 4.14 | 17.37 |
| IQ3_XXSのみ | 2 | 3.53 | 43.09 | 4.22 | 2.14 | 4.19 | 15.53 |
| IQ3_XXSのみ | 4 | 3.45 | 44.75 | 4.21 | 2.09 | 4.23 | 16.43 |

IQ2_S・2行のExpert待ちは1巡目9.53 ms、2巡目3.99 ms。4行は4.19、4.09 ms。IQ3_XXSの本体検証は1巡目に2行が44.92対48.69 msで速く、2巡目は4行が40.83対41.27 msで速かった。2巡目も生成速度は2行が49.82対49.23 tok/sで上回り、MTP採用は2行364/539、4行357/546だった。Expert待ちと転送元待ちは本体検証中の計測で、転送元待ちには先行するMI50計算の完了待ちも含む。このログに型別のGPUカーネル時間はない。別計測のrocprofの中央値では、対象型の融合カーネルは両型とも4行が速かった。集計は生ログと同じ場所の `warmup-stage-breakdown.json`。


##### IQ2_SとIQ3_XXSの両方でLDS先読み・2行

移植版 `8ce1b6932` の既存ビルドで、両型の `LDS_PREFETCH=1`、`LDS_ROW_GROUPS=0`、IQ2_Sの `NO_LDS_ROW_GROUPS=0`、符号復号ONを起動時に指定した。固定MTP 3幅・単一バンク・Expert直接DMAと原本ページ固定・`--cache-ram 0`。同一コンテナでサーバーだけを再起動し、同じ8トークンをウォームアップしてスロット消去後、固定5問を各128トークン計測。GPUプロファイラーは無効。

| 試行 | 生成 tok/s | 本体検証 ms/回 | cgroup swap-in / out MiB |
| --- | ---: | ---: | ---: |
| 1 | 42.508 | 48.109 | 17.08 / 0 |
| 2 | 42.555 | 48.077 | 15.48 / 0 |
| 3 | 42.519 | 48.100 | 14.70 / 0 |
| 合算 | 42.527 | 48.095 | 47.25 / 0 |

合算速度は1,920トークンを生成時間の合計で割った値。各回の本体検証は276回、MTP採用358/549。全15応答が完走し、5問の出力IDと本文は3回間および保存済みの再検証基準と一致。各回で両型の実3位置のLDS先読み発動と4行フラグOFFを確認した。今回の3回は両型先読みON・2行の同じ設定での速度記録。生ログ・スワップ・応答別集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq23-lds2-ab-20261124/session-batch-01/`。


###### 両型LDS先読みOFFの追加2回

上の先読みONと同じバイナリ・固定3幅・単一コンテナ内でのサーバー再起動・ウォームアップ・固定5問を使い、両型の `LDS_PREFETCH` だけを0にした。両型の実3位置でLDS先読みログがなく、符号復号の発動は維持。各回640生成ID・本文とMTP採用358/549、検証276回はONと一致した。

| 先読み | 試行 | 生成 tok/s | 本体検証 ms/回 | cgroup swap-in / out MiB |
| --- | --- | ---: | ---: | ---: |
| OFF | 1 | 37.302 | 55.598 | 17.67 / 0 |
| OFF | 2 | 42.734 | 47.907 | 12.44 / 0 |
| OFF | 合算 | 39.834 | 51.752 | 30.11 / 0 |
| ON・両型2行 | 先行3回の合算 | 42.527 | 48.095 | 47.25 / 0 |

合算はONが6.8%上回ったが、OFF最速の42.734 tok/sとON 3回の42.508〜42.555 tok/sはほぼ同等。OFFの第1回と第2回の本体検証時間差は全5問で約2.12秒で、第4・5問が計約2.12秒を占めた。どちらも応答中のスワップアウトは0。順次測定の1回の失速から、両型ONが停止を防ぐとは判断できない。過去の型別rocprofでは2行のIQ3_XXSは先読みで約4.12→3.06 ms/検証、IQ2_Sは約4.77→5.73 ms/検証で、影響の向きが異なった。2026-11-24に、通常起動では既存のIQ3_XXS先読みON・4行を維持し、IQ2_Sは先読み・4行ともOFFと確定。IQ2_Sが他の改善のボトルネックになった場合に再調査する。OFFの生ログと応答別集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-iq23-lds2-off-20261124/session-batch-01/`。

### MTPドラフトのグラフ再利用

`codex/rocm-castagna-port` は統合版 `8aa09a859` から分岐した。Castagna Veloce `3483d46` のドラフトグラフ再利用を `LLAMA_MTP_DRAFT_GRAPH_CACHE2=1` で試す。MTPドラフトの小さいバッチ（8トークン以下）で、KVを追いつかせる処理と候補生成が交互に使うグラフを、スケジューラごと最大2つ保持する。Castagnaのcatch-up統合は候補1個用のため、固定3幅では従来どおり別処理とする。

実モデルでは `MTP draft graph cache2` の `switches` と `hits` で再利用の発動を確認し、同じ5問で出力、MTP採用数、ドラフト時間と生成速度を比べる。2つ目のスケジューラが使う作業領域も計上する。

catch-up統合の評価は後回しとする。移植元の実装を試すときは、候補1個の固定2幅にcatch-up統合を入れ、現行の固定3幅と同じ入力で比較する。

初回の実機測定は固定3幅・単一バンク・Expert直接DMA・ログレベル4で5問を完走した。統合版と生成640 ID・本文・MTP採用349/566が一致した。キャッシュ切り替え577回のうち557回で再利用した。ドラフトは285回で合計1,170 ms、ログレベル3の統合版は4回とも1,193〜1,198 msだった。生成は30.68 tok/sで、ログレベルの揃った速度比較は未成立。

ログレベル3のON再試行では第1問のプリフィルに146.57秒かかった。120秒の進捗基準で停止を開始し、終了処理中に第1・2問が返ったため結果は2/5。コンテナのスワップ使用は最大5.43 GiB、OOMは0件。2試行とも `8aa09a859` を基準とし、直接DMAの既存HIPピン留めは有効。Expert原本をOSでも固定する `e91fd8fbd` は含まれていなかった。完走ログと停止時の採取データはGit外の `/tmp/llama-rocm-castagna-mtp-graph-cache2-20261123/` と `/tmp/llama-rocm-castagna-mtp-graph-cache2-lv3-20261123/`。

`e91fd8fbd` を `codex/rocm-integrated-test` と移植ブランチへ取り込んだ。当時の再計測では `LLAMA_EXPERT_HIP_TUPLE_MLOCK=1` とDockerの `memlock` 上限を設定し、`smaps` の `Locked` と `Swap` で固定の実効性を確認した。現在は `85e2ae78a` の取り込みにより、LinuxのExpert直接DMAではページ固定を自動で適用する。

ページ固定を有効にしたログレベル3の再試行では、6領域・19.56 GiBの固定を確認し、5問を完走した。第1問プリフィルは1.64秒、コンテナのスワップ使用は最大0.24 GiB。生成640 ID・本文・MTP採用349/566は統合版と一致。ドラフトは285回で1,169 ms、生成は37.55 tok/s。既存の統合版の完走例は39.13 tok/s・ドラフト1,193 ms、ページ固定ありの別コミットの参照は39.42 tok/s・ドラフト1,192 ms。キャッシュ再利用でドラフトは約2%短縮したが、生成全体の短縮は確認できなかった。生ログはGit外の `/tmp/llama-rocm-castagna-mtp-graph-cache2-mlock-20261123/`。

### ドラフト語彙の先頭範囲

Castagna Veloceの語彙プレフィックスを、既存の語彙ファイル指定と併存する `LLAMA_MTP_DRAFT_VOCAB_PREFIX` で試す。既定では無効。QWEN4EXP単一ヘッドのドラフトだけを対象にし、LMヘッドの先頭N行をビューで参照する。既存のトークンID配置と全語彙サイズの出力を再利用し、本体検証では全語彙を評価する。実モデルでは候補数2、ページ固定ON、グラフ再利用OFFで先頭98,304語と全語彙のドラフト時間・採用数・生成速度を比較する。

`0` は無効。正の値は全語彙数未満にする。正の値と `LLAMA_MTP_DRAFT_VOCAB` の同時指定、ドラフトモデルの行分割・テンソル分割はエラーにする。追加で確保するのはトークンIDの配列だけで、LMヘッドの重みは既存の領域を参照する。起動ログの `mode=prefix`、`subset_rows`、`buffer_bytes` で発動を確認する。

先行計測の通常5問で生成した640トークンのうち、先頭98,304語に入るのは409個（63.9%）、先頭196,608語では580個（90.6%）。これは出力列に対する語彙のカバー率。MTP採用率は、ドラフト候補と本体検証の実測で別途確認する。

先頭196,608語の試行は固定3幅・ページ固定ON・グラフ再利用OFFで5問を完走した。CUDA0で `mode=prefix` を確認。全248,320行から196,608行を参照し、追加バッファは1.50 MiB。全語彙のページ固定ONの既存ログ（`35b26a36f`、同じ起動引数と5問）に比べ、MTP採用は349/566（61.7%）から338/586（57.7%）、ドラフト時間は1,192.32 ms/285回から1,091.27 ms/295回、生成は39.42から31.48 tok/sだった。第1・4問の生成IDと本文が一致し、第2・3・5問で差が出た。本体検証も50.60から62.48 ms/回に増えた。ビルド差と会話出力の差があるため、本体検証の増加分は語彙制限の直接コストとして扱わない。生ログはGit外の `/tmp/llama-rocm-castagna-prefix196608-20261123/`。

同一バイナリで全語彙（先頭範囲0）を再測定して5問を完走した。生成39.18 tok/s、MTP採用349/566、ドラフト1,193.95 ms/285回、本体検証14,490.59 ms/285回（50.84 ms/回）。先頭196,608語では本体検証18,430.88 ms/295回（62.48 ms/回）。全語彙の単価を基準にすると検証10回増は約0.51秒、1回あたりの時間差は約3.43秒。GPU間受け渡しの記録項目の差は約0.75 ms/検証で、バイト数/検証もほぼ同じ。第1問は同じ履歴と最終出力でも55.80から66.22 ms/検証に増えた。GPUの実行時間とホスト待ちを分ける計測は今回含まれず、開始時のサンプラー出力先の誤りでホストの時系列も比較できない。生ログはGit外の `/tmp/llama-rocm-castagna-fullvocab-matched-20261123/`。

第1問だけを同じビルド・ページ固定ON・固定3幅・グラフ再利用OFFで、同じコンテナ内でサーバーを再起動しながら全語彙、先頭196,608語、全語彙、先頭196,608語の順に測った。生成は28.64、29.21、31.74、32.31 tok/s、本体検証は順に65.52、63.72、58.74、56.71 ms/回。128 IDと本文は4回とも一致。全語彙の採用は65/123、196,608語は64/125で各2回一致した。初回のホストサンプラーは起動直後で終了したため、起動方法を修正して2回目から連続収集した。

同条件の別トレース1組では、実幅3の検証窓（全語彙61回、196,608語62回）をNVTXとROCTXで時刻合わせした。全語彙から196,608語にすると、検証は66.43から66.25 ms/回、RTX計算は15.18から15.17、MI50計算は16.56から16.69、GPU転送は19.17から19.07 ms/回。CPUの同期API待ちのうちGPU活動の記録と重ならない区間は7.89から7.96 ms/回だった。各時系列は重なるため、GPU時間とCPU待ちを加算しない。先の5問で見えた大幅な検証時間差は第1問の交互測定では再現しなかった。生ログと区間集計はGit外の `/tmp/llama-rocm-castagna-prefix-first-question-ab-20261123/`。

第3問は全語彙の前回ログから第1・2問の会話を固定し、同一の466トークンを使った。両条件で先頭397トークンを別途プリフィルし、計測した第3問は`cache_n=397`、`prompt_n=69`。同じビルド・設定で全語彙、先頭196,608語の順にトレースを1回ずつ取り、128 IDと本文は一致した。履歴のKVはプリフィルで作ったため、前回の対話を順に生成した場合のExpert配置まで揃えた比較ではない。

全語彙から196,608語にすると、生成は29.26から27.65 tok/s、採用は68/118から65/124、検証は59回から62回に増えた。実幅3の検証あたりでは、経過時間66.98→67.96 ms、RTX計算15.30→15.30 ms、MI50計算16.25→16.89 ms、GPU転送20.98→21.16 ms、GPU活動と重ならないCPU同期API待ち7.51→7.78 ms。検証の総時間差約262 msのうち約201 msは3回分の追加検証。前回の第3問で観測した26.34 ms/検証の差は再現しなかった。生ログと区間集計はGit外の `/tmp/llama-rocm-castagna-prefix-question3-ab-20261123/`。

### gfx906のHIP Graphsを個別に切り替える

Castagnaのgfx906向けQSA疎プリフィルは、Attentionをgfx906で実行し、既定ではクエリが16トークン以上であることが前提。現行の `-ts 1,0` ではAttentionとKVがRTX側にあり、QWEN4EXPの選択マスクも移植元と構造が異なるため、候補4の直接移植は保留とする。

CastagnaのQwen3.8 Flash Nextのデコード設定で使うGraphs無効化を、`GGML_HIP_GFX906_DISABLE_GRAPHS=1` でgfx906側だけに適用する。既定OFF。固定3幅のMI50側でHIP Graphsの発行を確認済みなので、同じ5問とページ固定ONでRTXのCUDA Graphsを維持したまま、MI50のグラフ起動、出力、速度を比較できるようにする。

ページ固定ON・固定3幅・全語彙・グラフ再利用OFFで、gfx906側のGraphsだけOFFにした5問を完走した。既存の全語彙ログと生成640 ID・本文・MTP採用349/566は一致。生成は39.18→37.67 tok/s、本体検証は285回で14,490.59→15,050.65 ms（50.84→52.81 ms/回）。第1〜4問の検証時間合計はほぼ同じで、第5問の検証時間が約566 ms増えた。別の32トークントレースの幅3検証13回で、RTXの `cudaGraphLaunch` は588回、MI50の `hipGraphLaunch` は0回、通常の `hipLaunchKernel` は3,744回だった。既定はHIP Graphs有効を維持する。生ログとグラフ起動集計はGit外の `/tmp/llama-rocm-castagna-gfx906-graphs-off-20261123/`。

### 短い行の非連続concat

Castagnaの `concat_dim0_small` を検証幅3のSSM入力に適用する。RTX上の第3問トレースでは、SSMの履歴と転置した入力の連結に使う `concat_non_cont` が、幅3検証59回で2,183回（37回/検証）、合計約24.0 ms（0.41 ms/検証）実行された。短い各行に1ブロックを使う代わりに、1スレッドで1要素をコピーする。

`GGML_CUDA_CONCAT_SMALL=1` は、非量子化・次元0・幅32以下・第4次元が1の非連続concatに適用する。既定OFF。入力のストライドを保持し、連続入力や対象外の形状では既存経路を使う。コンパイルとストライド付き入力のコピー結果を確認し、実機では同じ幅3のSSM入力で既存カーネルとの時間と出力を比較する。

ページ固定ON・固定3幅・全語彙・グラフ再利用OFF・HIP Graphs有効で、短い行のconcatだけを有効にした5問を完走した。既存の全語彙ログに対して生成640 ID・本文・MTP採用349/566とExpert tuple DMAの総バイト数が一致。生成は39.18→28.88 tok/s、本体検証は285回で14,490.59→20,192.80 ms（50.84→70.85 ms/回）。既存ログは別ビルドで、前回はホストサンプラーの記録範囲も足りないため、この差をカーネルの変更には帰属しない。

別の第1問トレースでは幅3検証61回を比較し、RTXの対象concatは37起動/回のまま0.40684→0.06492 ms/回（約84%短縮）。新カーネルは240ブロックで36起動、480ブロックで1起動/回。連続concatは約0.0132 ms/回で同程度。CUDA Graph起動2,940回、HIP Graph起動2,880回を確認した。第1問トレース中の本体検証は66.43→64.04 ms/回。生ログと集計はGit外の `/tmp/llama-rocm-castagna-small-concat-20261123/`。

同じ実行ファイルとライブラリの6本のハッシュを確認し、同条件でconcatだけOFFにして同じ5問を完走した。ON/OFFで生成640 ID・本文・MTP採用349/566は一致。OFF→ONで生成は26.66→28.88 tok/s、本体検証は285回で22,029.54→20,192.80 ms（77.30→70.85 ms/回）。リクエストの前後を含む2秒サンプルで、コンテナRAMの最大は25.30→25.12 GiB、コンテナスワップの最大は667→438 MiB、ホストスワップの読み戻し/書き出しは296/591→128/406 MiB、ホストI/O PSI fullの累積増分は1.52→0.68秒だった。OFFの方が本体検証が長い回はI/Oも増えたが、比較は各1回であり、短い行のconcatだけの寄与は分離できない。生ログと集計はGit外の `/tmp/llama-rocm-castagna-small-concat-off-20261123/`。

2026-11-23に固定3幅の通常起動設定へ `GGML_CUDA_CONCAT_SMALL=1` を採用した。コンテキスト全体や生成全体のトークン数による条件は追加しない。現行のSSM連結では行幅が履歴位置数とそのバッチの入力位置数の和になるため、固定3幅では行幅6になり、大きなプリフィルバッチでは行幅32の条件を超える。コード上は、起動設定にフラグがない場合の既定OFFと `0` で比較できる動作を維持する。

### SSMゲートのsoftplusと係数乗算の融合

Castagnaのブロードキャスト付き `UNARY + MUL` を、QWEN4EXPのSSMゲートに合わせて試す。幅3では `softplus` の出力が `[48, 3]`、重み `ssm_a` が `[48]` となる。前回のconcat ONトレースでは幅3検証61回で、該当するsoftplusと乗算が2,196組あり、2演算の合計は約0.079 ms/検証だった。

`GGML_CUDA_UNARY_MUL_BCAST=1` は既定OFF。FP32の `softplus` と、重み領域にある1行の係数の乗算で、出力形状が `softplus` の結果と一致するときだけ融合する。既存の融合カーネルで係数の行ストライドを0にする。同一形状の既存融合と対象外の経路は維持する。コンパイルと複数行の係数参照を確認し、実機で起動回数、出力、速度を比べる。

### GDN出力のRMS正規化とsigmoidゲートの融合

CastagnaのGDNゲート付き正規化から、RMS正規化・重み乗算・sigmoidゲートを1カーネルにまとめる部分を試す。RTXの幅3トレースでは、48ヘッドの重み付きRMS正規化が36回/検証だった。現行の順序では正規化とゲートの間に独立したゲート射影が入るため、試作ではGDN出力、既存のゲート射影、融合対象の順にグラフを展開する。

`GGML_CUDA_GDN_GATED_NORM=1` は既定OFF。AdaのCUDAでFP32・1系列・3位置・48ヘッド・ヘッド幅128を対象とし、従来の32スレッドのfloat4ロードとリダクション順序を維持する。出力射影とQ8量子化は従来の処理を使う。`GGML_CUDA_GRAPH_OPT=1` で並行実行領域が作られたグラフと、テンソル配置が条件を満たさない場合は従来経路を使う。実モデルで確認する項目は融合の発動回数・出力・生成速度。

2026-11-23にAda（sm89）、HIP（gfx906）、モデルグラフを含む変更対象の5オブジェクトのコンパイルに成功した。

同日の固定5問を `a73545951` で測った。比較元はconcatのみONの `0d5c9aa47`。固定3幅・単一バンク・Expert直接DMA・ページ固定ON、両GPUのGraphs有効、全語彙、ドラフトグラフ再利用OFF、ログレベル4を揃え、今回はSSMとGDNの融合を両方ONにした。速度計測中のプロファイラーは無効。5問を完走し、生成640 ID・本文・MTP採用349/566が一致した。

生成の合算は28.88→32.02 tok/s、プリフィルは80.74→86.58 tok/s、本体検証は285回で平均70.85→63.50 ms/回。設問順の生成は18.37→18.17、33.46→31.62、32.50→38.55、37.42→42.12、30.61→47.52 tok/s。本体検証の短縮2.09秒のうち1.42秒は第5問。計測区間のコンテナスワップ最大は438→245 MiB、ホストのI/O PSI fullは0.68→0.89秒だった。各ビルド1回の比較で、速度差のうち融合自体の寄与は未分離。生ログはGit外の `/tmp/llama-rocm-castagna-gdn-ssm-on-20261123/`。

別途、第1問の生成32トークンのCUDAトレースで、GDN融合カーネル468回とsoftplus融合カーネル612回を確認した。

この計測を受け、固定3幅の通常起動設定で両融合をONにした。環境変数を指定しない場合は既定OFF。

### Castagna移植のスワップ再検証

同じビルドで固定3幅・単一バンク・Expert直接DMAと原本ページ固定・`--cache-ram 0` を使い、通常の5問をGPUプロファイラーなしで各条件1回ずつ実行した。同じDockerコンテナの中で条件ごとにサーバーを再起動し、同じ8トークンのウォームアップとスロット消去の後に計測。基準はconcat・SSM・GDN・符号復号がON、両型のLDSがOFF、全語彙、ドラフトグラフ再利用OFF、両GPUのGraphsが有効。各条件では対象だけを変更した。4行のLDS条件では該当型の先読みと行数をセットで変えた。

| 変更 | 生成 tok/s | 検証 ms/回 | ドラフト ms/回 | cgroup swap-in / out MiB |
| --- | ---: | ---: | ---: | ---: |
| 基準（5回の範囲） | 35.39〜42.54 | 48.18〜59.14 | 4.19〜4.22 | 9.87〜17.27 / 0〜9.71 |
| concat OFF | 35.63 | 58.43 | 4.24 | 19.00 / 67.50 |
| SSM softplus融合 OFF | 41.57 | 49.33 | 4.21 | 11.69 / 0 |
| GDN融合 OFF | 35.97 | 57.85 | 4.24 | 17.34 / 75.85 |
| ドラフトグラフ再利用 ON | 42.33 | 48.60 | 4.09 | 10.07 / 0 |
| ドラフト先頭196,608語 | 41.10 | 47.25 | 3.62 | 15.04 / 0 |
| MI50 HIP Graphs OFF | 42.16 | 48.55 | 4.20 | 12.37 / 0 |
| 符号復号 OFF | 41.45 | 49.63 | 4.18 | 11.69 / 0 |
| IQ3_XXSのみLDS先読み・4行 | 43.52 | 46.87 | 4.19 | 16.82 / 0 |
| IQ2_SのみLDS先読み・4行 | 42.18 | 48.45 | 4.22 | 12.09 / 0 |

14回すべて完走し、語彙制限以外では5問の生成ID・本文、MTP採用358/549、本体検証276回が一致した。語彙制限は2問で出力が一致し、MTP採用340/585、本体検証294回。ドラフトグラフ再利用は565切り替え中545ヒット。先読みの発動は型別ログで確認した。今回の通常ログにはRTXの3施策の専用カーネル発動マーカーがなく、実プロセスに渡ったフラグと過去のGPUトレースを区別した。

cgroupのスワップ入出は5問の応答窓に限って集計。スワップアウト0の基準でも、生成35.39〜42.54 tok/s、I/O PSI fullの累積増分173〜369 msの振れがあった。元の比較より小さくなった差もあり、単発の生成速度差を施策の効果とみなさない。生ログ・段階別集計はGit外の `/home/t-saka/Documents/Codex/benchmark-archive/rocm/2026-11-24/rocm-transplant-swap-audit-20261124/`。

同じバイナリでRTX側を再試行し、7回とも完走。基準を前後に置き、各OFF条件を一度追加で測った。

| 項目 | 前後の基準 tok/s | 個別OFF tok/s | 個別OFFの検証 ms/回 | 個別OFFのcgroup swap-in / out MiB |
| --- | ---: | ---: | ---: | ---: |
| concat | 42.54 / 42.54 | 35.24 | 59.25 | 60.82 / 232.52 |
| SSM softplus融合 | 42.54 / 37.97 | 42.33 | 48.53 | 6.00 / 0 |
| GDN融合 | 37.97 / 42.24 | 38.77 | 53.43 | 9.44 / 0 |

再試行は全応答の生成ID・本文とMTP採用358/549が基準と一致。基準4回に応答中のcgroupスワップアウトはなかった。concatは両方のOFF試行でスワップアウトが発生したため、生成速度差の帰属は保留。SSMとGDNはスワップアウト0でOFFの生成速度が前後の基準の範囲内。旧ログで両方ONにした際の全体差は個別施策に帰属できない。

ドラフトグラフ再利用はドラフト約4.20→4.09 ms/検証、catch-up約2.08→1.95 ms/検証で、出力や検証数は変わらなかった。生成全体では基準に近い。語彙制限はドラフト約3.62 ms/検証まで短縮したが、MTP採用率65.2→58.1%、検証276→294回、生成は最終基準42.36に対し41.10 tok/s。MI50のGraphs無効化、符号復号OFF、IQ2_S先読み4行は基準の変動幅内。IQ3_XXS先読み4行は43.52 tok/sで最速だったが、基準末尾との差は約2.7%で、今回の単発測定では全体の増分は未確定。起動設定は変更していない。

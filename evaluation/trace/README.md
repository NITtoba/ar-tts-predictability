# 逸脱開始位置と生成終了時の挙動

論文 4.1 節・5.4 節（表 4・図 2）および本稿未掲載の補足集計（系列長比 p90、音声終端時の $P_{\mathrm{end}}$、ブロック境界付近での逸脱割合、条件別自己情報量図、生成終了状況）を再現するコードです。

## 音声区間の定義と共通ルール

AR モデルの出力系列では、音声区間が音声開始トークン `<|start_semantic_token|>` と音声終了トークン `<|end_semantic_token|>` で区切られ、系列全体が EOS で終了します。実際の生成では最初の `<|end_semantic_token|>` 出力後も EOS に達せず生成が継続する場合があるため、本分析では以下の共通ルールを適用します。

| 項目                           | 定義・扱い                                                                                                                                                                                      |
| :----------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 音声区間の終点                 | 最初に出力された `<\|end_semantic_token\|>` を音声区間の終点とし、音声開始トークンと音声終了トークンの間の介入後トークンを分析対象とします。                                                                                    |
| 音声区間長・終端確率の対象     | EOS 到達の有無にかかわらず、`<\|end_semantic_token\|>` が出力された発話を対象とします。未出力の発話は「音声区間未完了」として別途集計します。                                                   |
| 逸脱開始位置・自己情報量の対象 | 復号に失敗して無音 WAV を出力した発話（`audio_status != "ok"`）は除外します。                                                                                                                   |
| 期待生成長 $L_{\mathrm{exp}}$  | 同一入力文について、基準条件（`d0`）の 3 シードで生成した音声区間内の介入後トークン数の中央値です。基準条件のいずれかのシードで音声区間が未完了の場合は集計を停止します。                       |
| 自己情報量・終端確率の算出     | いずれも repetition penalty 適用前の確率から求めます。自己情報量は実際に生成された介入後トークンの負の対数確率（nat）であり、最初の `<\|end_semantic_token\|>` より後のステップは集計しません。 |

## 集計方法

**1. 逸脱開始位置（論文 表 4）**

- 採用した ASR 認識結果を MMS_FA で音声に対応付け、最後のアンカーの末尾文字の終了時刻を 25 Hz のフレーム位置に換算します。
- 対象は「早期終了」または「崩壊」と判定された発話とし、内部欠落のみの事例は除外します。現行コードでは、MMS_FA のアライメントに失敗した発話や有効な文字時刻が一つもない発話を先に除外し、その後アンカーの有無を判定します。有効なアライメントがあり、アンカーがない場合は発話先頭を逸脱開始位置とします。
- 音声区間の先頭を $t = 1$ として正規化フレーム位置を $\tau = (t - 1) / L_{\mathrm{exp}}$ と定義し、位置を推定できた対象発話について $\tau$ の中央値と $\tau < 0.9$ の割合を集計します。

> [!NOTE]
> 論文ではアンカーがない場合を発話先頭としていますが、現行の `failure_locked.py` では上記のアライメント検査が先に行われます。また、`align_char_times.py` は時刻が得られない文字を直前の有効な文字時刻で補完し、`failure_locked.py` は末尾文字の時刻がない場合にそれ以前の有効な時刻を探索します。これらは現行実装の処理であり、論文本文の説明をそのまま実装したものとは区別してください。

**2. 逸脱開始前後の自己情報量（論文 図 2・補足図）**

- 早期終了または崩壊と判定された発話から、逸脱開始位置の前後 20 フレーム（中心を含む 41 点、$\pm 800\text{ ms}$）の自己情報量を抽出します。発話先頭での逸脱および 41 点揃わない不完全な窓は除外します。
- 集計対象となった失敗発話ごとに、同一条件・同一入力文の正常生成発話からも同じフレーム位置の前後 20 フレームを抽出します。同一の正常生成発話が複数の失敗発話に対応する場合は失敗発話ごとに区間を抽出し、41 点を欠損なく取得できた区間のみを集計します。
- 抽出元の発話の生成シードごとに区間の自己情報量を平均し、区間が得られたシード間を等しい重みで平均します。条件別補足図の陰影はシード間の標準偏差（`ddof=0`）です。

> [!NOTE]
> `failure_locked_surprisal_seed_counts.csv` に記録される件数は、重複を除いた発話数ではなく抽出区間数です。

**3. 過長生成と音声区間の終端確率（論文 表 4・補足列）**

現行コードでは音声区間が完了した発話を対象に、以下の指標を集計します（音声区間の完了数・未完了数も併せて記録します）。

| 指標 | CSV 列名 | 定義 |
| :--- | :--- | :--- |
| 過長生成率 | `overrun_rate` | 介入後トークン数が $1.5 L_{\mathrm{exp}}$ を超えた発話数を、音声区間完了発話数で割った値（現行実装） |
| 系列長比 p90 | `length_ratio_p90` | 介入後トークン数を $L_{\mathrm{exp}}$ で割った値を昇順に並べ、0 始まりのインデックス $\lfloor 0.9(N-1)\rfloor$ の値を取得（$N$ は音声区間完了発話数、補間なし） |
| 最大終端確率 | `normal_max_p_end_semantic_median`<br>`overrun_max_p_end_semantic_median` | $\tau \le 1.3$ における最大 $P_{\mathrm{end}}$ を発話ごとに求め、非過長・過長に分けて集計した中央値。論文の表 4 は過長生成発話側の値を掲載 |
| 音声終了時の終端確率 | `audio_end_p_end_semantic_median` | 最初の `<\|end_semantic_token\|>` が選ばれたステップにおける $P_{\mathrm{end}}$ の中央値 |

> [!NOTE]
> 論文の表 4 では過長生成率の分母を各条件の全発話数としていますが、現行の `end_semantic_hazard.py` では音声区間完了発話数で割っています。実験時の全 2,100 発話では音声終了トークンが生成されているため、保存済みの実験結果では両者は一致します（[生成終了状況](../../results/end_semantic/termination_counts.csv)）。

**4. 音声終了トークン未生成・EOS 未到達の件数（補足表）**

全 21 ラン（各 100 発話、計 2,100 発話）の推論トレースを使用し、各条件の全発話数を分母として以下を独立に集計します（両者は重複し得ます）。

- **音声終了トークン未生成（`audio_unfinished_count`）**: 最初の `<|end_semantic_token|>` が出力系列に存在しない発話数
- **EOS 未到達（`eos_unreached_count`）**: `finish_reason` が `eos` ではない発話数（音声区間が完了していても EOS に達しなかった発話を含む）

> [!NOTE]
> この集計では最初の `<|end_semantic_token|>` より後の系列も参照しますが、他の分析における音声区間長・終端確率の定義は変更しません。欠損した発話や異なる入力文集合を含む場合は集計を停止します。

**5. ブロック境界付近での逸脱開始割合（論文 5.4 節・補足表）**

- 1 始まりの逸脱開始フレーム $t$ について、$((t - 1) \bmod 32) \in \{30, 31, 0, 1\}$ をブロック境界付近とします。
- 早期終了または崩壊と判定され、逸脱開始位置を推定できた発話のうち、発話先頭（1 始まりの $t=1$、実装上の 0 始まりのインデックスでは 0）での逸脱は分子・分母から除外します。
- 基準条件（`d0`）および固定 ID 置換（`static`）にも同じ判定を適用して比較対象とし、境界付近の件数・対象件数・割合（%）・基準条件との差（パーセントポイント）を出力します。

## 実行

事前に ASR 結果を `J-HARD-TTS-Eval/tts_inference/result/`、推論トレースと WAV を `J-HARD-TTS-Eval/tts_inference/tts_data/` に配置する必要があります（取得・生成方法は [J-HARD-TTS-Eval](https://github.com/NITtoba/ar-tts-predictability-J-HARD-TTS-Eval) の `tts_inference/README.md` を参照してください）。

```bash
# 1. 逸脱開始位置（論文 表 4）
/venv-a/bin/python -m evaluation.trace.build_align_input
/venv-a/bin/python -m evaluation.trace.align_char_times --input output_dirs/reproduction/results/failure_onset/align_input.jsonl
/venv-a/bin/python -m evaluation.trace.failure_locked --input-dir output_dirs/reproduction/results/failure_onset

# 2. 逸脱開始前後の自己情報量（論文 図 2・補足図）
/venv-a/bin/python -m evaluation.trace.surprisal_all_conditions --input-dir output_dirs/reproduction/results/failure_onset
/venv-a/bin/python -m evaluation.trace.surprisal_by_seed --input-dir output_dirs/reproduction/results/failure_onset

# 3. 過長生成と終端確率（論文 表 4・補足列）
/venv-a/bin/python -m evaluation.trace.end_semantic_hazard

# 4. 音声終了トークン未生成・EOS 未到達の件数（補足表）
/venv-a/bin/python -m evaluation.trace.termination_counts

# 5. ブロック境界付近の逸脱割合（論文 5.4 節・補足表）
/venv-a/bin/python -m evaluation.trace.reset_boundary_table --input-dir output_dirs/reproduction/results/failure_onset
```

> [!NOTE]
> 再計算結果は `output_dirs/reproduction/results/` 配下に保存されます。`align_char_times` や後続スクリプトは既定で `results/failure_onset/` の保存済みファイルを参照するため、前処理から一括で再計算する場合は上記のように `--input` / `--input-dir` を指定してください。論文の表・図と出力ファイルの対応は [results/README.md](../../results/README.md) を参照してください。

## ファイル構成と出力対応

| ファイル                      | 役割                                                                                               | 出力ファイル（`output_dirs/reproduction/results/` 配下）                                             | 論文・補足との対応                    |
| ----------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `trace_data.py`               | 推論トレースの検証付き読み込みと期待生成長 $L_{\mathrm{exp}}$ の算出                               | —                                                                                                    | 共通モジュール                        |
| `build_align_input.py`        | 採用した ASR 認識結果のヘボン式ローマ字変換と最終アンカー位置の抽出                                | `failure_onset/align_input.jsonl`                                                                    | 5.4 節 前処理                         |
| `align_char_times.py`         | MMS_FA による認識文字と音声時刻の対応付け                                                          | `failure_onset/char_times.jsonl`                                                                     | 5.4 節 前処理                         |
| `failure_locked.py`           | 最終アンカー末尾時刻からの逸脱開始フレーム推定（25 Hz）                                            | `failure_onset/table5.csv`                                                                           | **論文 表 4**                         |
| `surprisal_all_conditions.py` | 逸脱開始位置前後 20 フレーム（$\pm 800\text{ ms}$）の自己情報量推移（全条件比較）                  | `surprisal/failure_locked_surprisal.svg`                                                             | **論文 図 2**                         |
| `surprisal_by_seed.py`        | 条件別・3 シードの平均と標準偏差の作図                                                             | `surprisal/failure_locked_surprisal_<cond>.svg`,`surprisal/failure_locked_surprisal_seed_counts.csv` | **補足図**（7 条件分）                |
| `end_semantic_hazard.py`      | 過長生成率（$> 1.5 L_{\mathrm{exp}}$）と $\tau \le 1.3$ における最大 $P_{\mathrm{end}}$ などの集計 | `end_semantic/table6.csv`                                                                            | **論文 表 4（過長生成）**＋**補足列** |
| `termination_counts.py`       | 音声終了トークン未生成・EOS 未到達の条件別件数の集計                                               | `end_semantic/termination_counts.csv`                                                                | **補足表**（4.1 節の生成終了状況）    |
| `reset_boundary_table.py`     | ブロック境界付近 $((t - 1) \bmod 32) \in \{30, 31, 0, 1\}$ での逸脱開始割合の算出                  | `failure_onset/reset_boundary_table.csv`                                                             | 5.4 節本文＋**補足表**                |

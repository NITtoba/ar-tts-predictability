# トークン予測容易性の測定（NLL）

学習済み AR モデルと対応する条件の NLL 評価用データ（`heldout`）を用いて、教師強制による NLL を計測する評価コードです。論文 3.5 節および 5.2 節（表 3）の NLL に対応します。

## 評価仕様と指標

入力系列は、学習時の `semantic-only` 形式に合わせます。

| 項目                             | 仕様                                                                                                                         |
| :------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| ユーザー発話（プロンプト）       | 読み付きテキスト（`reading[surface]`）をルビ dropout `0` 固定で生成し、tokenizer の chat template を適用（損失計算から除外） |
| アシスタント発話（損失計算対象） | 音声開始トークン `<\|start_semantic_token\|>`、介入後トークン列、音声終了トークン `<\|end_semantic_token\|>`、EOS            |
| 論文の NLL の評価対象            | 介入後トークン列と音声終了トークンのみ（音声開始トークンと EOS は除外）                                                      |
| 確率計算                         | LM の全語彙に対する確率を使用（介入後トークンのみへの再正規化、sampling、repetition penalty は適用しない）                   |
| 学習側の参照コード               | `axolotl/src/axolotl/utils/data/` 配下の `semantic_only.py`、`dynamic_inline_reading_text.py`、`tts_shared.py`               |

出力される主な評価指標（単位: nat/token）は以下のとおりです。

| 指標名                                          | 対象・定義                                                                                                                                      |
| :---------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| `primary_nll_micro`                             | 全発話の介入後トークンと音声終了トークンの NLL 合計を、その総トークン数で割った主指標（トークン数で重み付けした平均）                           |
| `primary_nll_micro_ci95`                        | 発話単位の bootstrap（2,000 回、乱数シード `0`）で、再標本化ごとにトークン重み付き平均を計算した分布の 2.5・97.5 パーセンタイル（95% 信頼区間） |
| `primary_nll_macro`                             | 各発話の主指標対象トークンの平均 NLL を発話間で等しい重みで平均した値                                                                           |
| `all_label_nll_micro`                           | `<\|start_semantic_token\|>` と EOS を含む、損失計算の対象となる全トークンの平均 NLL                                                            |
| `semantic_nll_micro` / `end_semantic_nll_micro` | 介入後トークンおよび `<\|end_semantic_token\|>` それぞれの平均 NLL                                                                              |
| `marker_nll_micro`                              | 音声開始トークン `<\|start_semantic_token\|>` の平均 NLL                                                                                        |
| `eos_nll_micro`                                 | 末尾 EOS トークンの平均 NLL                                                                                                                     |

> [!NOTE]
> 条件間比較には主指標（`primary_nll_micro`）を使用します。`all_label_nll_micro` は学習時の loss と同じトークン範囲を含む照合用の指標ですが、学習時は ruby dropout や sample packing が有効なため、学習ログの数値とは必ずしも一致しません。

## 実行

全 21 モデルを評価する場合は、以下を実行してください。

```bash
source /venv-a/bin/activate
bash scripts/evaluate_nll.sh
```

実験時の保存済み結果は [results/nll/](../../results/nll/) にあります。

**基準条件（`d0`）の先頭 200 発話**

```bash
/venv-a/bin/python -m evaluation.nll.evaluate \
  --run emilia_d0_0_first200 \
  --model ./output_dirs/pre-trained_d0_0/model \
  --heldout ./emilia_split_v1/d0/heldout \
  --axolotl-src ./axolotl/src \
  --out-dir ./output_dirs/reproduction/results/nll \
  --limit 200
```

**全軸の残差化（`d2`）の先頭 200 発話**

```bash
/venv-a/bin/python -m evaluation.nll.evaluate \
  --run emilia_d2_0_first200 \
  --model ./output_dirs/pre-trained_d2_0/model \
  --heldout ./emilia_split_v1/d2/heldout \
  --axolotl-src ./axolotl/src \
  --out-dir ./output_dirs/reproduction/results/nll \
  --limit 200
```

> [!NOTE]
> 全件評価を行う際は `--limit` を外し、動作確認時とは別の `--run` 名を指定してください。他の介入条件も、モデルと NLL 評価用データの条件を対応させて同様に評価できます。条件の一覧は [評価・分析コードの README](../README.md#介入条件名と内部-id) を参照してください。

## 出力と確認項目

指定した `--out-dir` に、発話ごとの詳細と集計結果の 2 ファイルが出力されます。いずれかのファイルが既に存在する場合は上書きせず停止します。

```text
output_dirs/reproduction/results/nll/
├── emilia_d0_0_first200.jsonl.gz
└── emilia_d0_0_first200_summary.json
```

- **`<run>.jsonl.gz`**: 元の行順で、1 行ごとに 1 発話のカテゴリ別トークン数と NLL 合計を記録します。
- **`<run>_summary.json`**: `emilia_heldout_nll_v1` 形式で、各種指標・信頼区間・採点件数・除外行番号・モデルとデータのパスなどを保存します。

集計 JSON の主な確認項目は以下のとおりです。

| 出力キー                                | 内容                                                               |
| --------------------------------------- | ------------------------------------------------------------------ |
| `n_utterances`                          | 実際に採点した発話数                                               |
| `limit`                                 | 指定した発話数の上限（全件評価時は `null`）                        |
| `skipped_too_long`                      | 系列長上限を超えて除外した行番号のリスト                           |
| `tokens_semantic`                       | 評価対象の介入後トークン数                                         |
| `tokens_primary`                        | 介入後トークン数＋音声終了トークン数（評価発話数）                 |
| `split_manifest_heldout_indices_sha256` | `split_manifest.json` に記録された heldout 行番号ファイルの SHA256 |

実験時の全件評価（各条件）の基準値は、発話数 **4,124**、介入後トークン数 **817,637**、`tokens_primary` **821,761** です。条件間を比較する際は、評価行・除外行・トークン数・前処理および bootstrap 設定が一致していることを確認してください。

> [!NOTE]
>
> - `split_manifest_heldout_indices_sha256` は `split_manifest.json` から読み取った値であり、評価時にデータセットの内容を再ハッシュした値ではありません。
> - 系列長上限を超える発話は途中で切り詰めず、発話全体を除外して `skipped_too_long` に記録します。
> - 入力が空、全発話が除外、トークン ID が不正、または NLL に非有限値が生じた場合はエラーで停止します。

## 実行オプションとメモリ管理

必須引数（`--run`、`--model`、`--heldout`、`--out-dir`）のほかに、以下のオプションを指定できます。

| 引数                  | 既定値         | 内容                                                               |
| --------------------- | -------------- | ------------------------------------------------------------------ |
| `--axolotl-src`       | `axolotl/src`  | 学習側の参照ソースディレクトリ（存在確認のみ実施）                 |
| `--limit`             | `null`（全件） | 評価する先頭発話数の上限                                           |
| `--max-len`           | `4096`         | プロンプトを含む系列長の上限（モデルの文脈長でも制限）             |
| `--max-batch`         | `16`           | 1 バッチあたりの最大発話数                                         |
| `--token-budget`      | `32000`        | padding 後の「バッチ発話数 × 最大系列長」の上限                    |
| `--nll-chunk-size`    | `128`          | LM head で一度に処理する評価対象トークン位置数                     |
| `--bootstrap-samples` | `2000`         | 発話単位 bootstrap の再標本化回数                                  |
| `--bootstrap-seed`    | `0`            | bootstrap の乱数シード                                             |
| `--device`            | `auto`         | 使用デバイス（`auto` は CUDA 利用可能時に `cuda`）                 |
| `--dtype`             | `auto`         | 推論精度（`auto` は対応 CUDA で `bfloat16`、それ以外は `float32`） |

現行の Llama モデルに対しては、backbone の出力から教師トークン直前の位置だけを抽出し、LM head と全語彙 cross entropy（`float32`）をチャンク単位で計算します。「バッチ × 系列長 × 全語彙」の logits 全体を展開しないため、ピークメモリを抑えて評価できます。

> [!NOTE]
> メモリが不足する場合は、`--max-batch`、`--token-budget`、`--nll-chunk-size` の値を下げてください。なお、1 発話のみで `--token-budget` を超える場合は自動で除外せずエラーで停止します。

## ファイル構成

| ファイル       | 内容                                                                |
| -------------- | ------------------------------------------------------------------- |
| `evaluate.py`  | 教師強制 NLL 評価の実行スクリプト（前処理・チャンク計算・結果出力） |
| `metrics.py`   | 発話単位の集計とトークン重み付き bootstrap 信頼区間の計算           |
| `summaries.py` | 全条件・全シードの NLL 集計結果を整合性検証付きで読み込むヘルパー   |

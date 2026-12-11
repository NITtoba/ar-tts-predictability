# 学習設定ファイル（Axolotl）

全 7 表現介入条件 × 3 乱数シード（`0`, `42`, `271828`）の計 21 ランに対応する学習設定ファイル群です。

## ファイル命名規則と条件対応

ファイル名は `pre_<condition>_seed_<seed>.yaml` の形式です。

| 条件     | 論文中の条件名   | 残差化対象軸                 | 履歴リセット周期 $B$ |
| :------- | :--------------- | :--------------------------- | :------------------- |
| `d0`     | 基準（変換なし） | なし（恒等変換）             | なし                 |
| `d1`     | 軸 3〜4          | 3, 4                         | 32 フレーム          |
| `i1`     | 軸 2〜4          | 2, 3, 4                      | 32 フレーム          |
| `i2`     | 軸 1〜4          | 1, 2, 3, 4                   | 32 フレーム          |
| `i3`     | 軸 0, 2〜4       | 0, 2, 3, 4                   | 32 フレーム          |
| `d2`     | 全軸             | 0, 1, 2, 3, 4                | 32 フレーム          |
| `static` | 固定 ID 置換     | なし（seed `43` 一対一置換） | なし                 |

## 学習設定一覧（論文 3.4 節の補足詳細）

条件と乱数シードを除き、以下のモデル構成・学習ハイパーパラメータを統一しています。

| 項目                                          | 設定値                                                                                                                                                                                   |
| :-------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ベースモデル                                  | [`2121-8/ar-tts-predictability-initial-checkpoint`](https://huggingface.co/2121-8/ar-tts-predictability-initial-checkpoint)（`llm-jp/llm-jp-3-150m-instruct3` に 12,802 トークンを追加） |
| ベースモデルの revision                       | `0edfadaa85ad9c06d964ce842917e0a2fbf88534`                                                                                                                                               |
| 学習方式                                      | フルパラメータ学習                                                                                                                                                                       |
| 最大系列長                                    | 4,096 トークン                                                                                                                                                                           |
| エポック数                                  | 10                                                                                                                                                                                       |
| オプティマイザ                                | AdamW（$\beta_1 = 0.9$, $\beta_2 = 0.99$, weight decay = $0.01$）                                                                                                                        |
| 学習率・スケジューラ                          | 初期学習率 $2 \times 10^{-4}$、cosineスケジューラ（`warmup_ratio = 0.03`、最終学習率は初期値の 5%）                                                                                        |
| バッチ構成                                    | 実効バッチサイズ 32（`micro_batch_size = 16`, `gradient_accumulation_steps = 1`, 2 GPU）                                                                                                 |
| 学習時の検証データ                            | なし                                                                                                                                                                                     |
| Sample packing                                | 有効                                                                                                                                                                                     |
| 計算精度                                      | `bfloat16`                                                                                                                                                                               |
| 乱数シード（`seed`）                          | `0`, `42`, `271828`                                                                                                                                                                      |
| ルビドロップ（`dynamic_inline_reading_text`） | 学習進行度に応じてコサイン関数に従い 0.0 から 0.5 まで上昇                                                                                                                               |

## 計算環境・外部モデル配布情報

- **GPU**: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition × 2 枚
- **音声コーデック**: Kanade（25 Hz）— Hugging Face `frothywater/kanade-25hz`（revision: `16c9a61ff94a1a197306ab0d4c71865a2ffafbd1`）
- **話者埋め込み（音声生成時）**: LibriSpeech 発話 ID `260-123286-0028` から抽出（全条件共通）

## データセット・出力先

条件ごとに `emilia_split_v1/<condition>/train` を学習に使用します。入力は `text` と `local_tokens` の 2 列です。学習済みモデルは `output_dirs/pre-trained_<condition>_<seed>/model/`、前処理済みデータセットは同じディレクトリの `prepared/` に保存されます。

初期モデルの復元手順は [initial_checkpoint/README.md](../initial_checkpoint/README.md)、学習実行方法は [scripts/README.md](../scripts/README.md) を参照してください。

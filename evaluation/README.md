# 評価・分析コード

トークン予測容易性（NLL）の評価、生成安定性（FFR）の評価、推論トレースの分析、補助実験を行うコードです。コマンドはリポジトリのルートから実行してください。

| ディレクトリ・ファイル                            | 内容                                                                         |
| :------------------------------------------------ | :--------------------------------------------------------------------------- |
| [`nll/`](nll/README.md)                           | トークン予測容易性の測定（NLL、論文 3.5 節）                                 |
| [`ffr/`](ffr/README.md)                           | 自動失敗判定、FFR 集計、NLL と FFR の統計分析（論文 4.2–4.3 節、5.1–5.3 節） |
| [`human_validation/`](human_validation/README.md) | 人手判定用発話の抽出、表 2・評価者間一致度の算出（論文 4.4 節）              |
| [`trace/`](trace/README.md)                       | 逸脱開始位置と生成終了時の挙動（論文 4.1 節、5.4 節）                        |
| [`eir/`](eir/README.md)                           | 誤り注入応答（EIR、論文 3.3 節）                                             |
| [`gru/`](gru/README.md)                           | GRU による次トークン予測の補助検証                                           |
| `learning_curves.py`                              | 学習損失の推移                                                               |
| `tests/`                                          | 評価コードのテスト                                                           |

生成音声・ASR の実行方法は J-HARD-TTS-Eval の `tts_inference/README.md` を参照してください。実験時の結果は [results/README.md](../results/README.md) にまとめています。再計算結果は `output_dirs/reproduction/results/` に保存します。

## 介入条件名と内部 ID

論文では基準条件、残差化を適用する 5 条件、固定 ID 置換を比較します。実行コマンド、パス、出力ファイルの条件 ID は次のとおりです。

| 論文の条件名 | 内部 ID  |
| :----------- | :------- |
| 基準         | `d0`     |
| 軸 3〜4      | `d1`     |
| 軸 2〜4      | `i1`     |
| 軸 1〜4      | `i2`     |
| 軸 0, 2〜4   | `i3`     |
| 全軸         | `d2`     |
| 固定 ID 置換 | `static` |

論文 3.1 節に従い、可逆変換前の離散表現をコーデックトークン、変換後に AR モデルが扱う離散表現を介入後トークンと呼びます。音声開始トークン・音声終了トークンおよび EOS は介入後トークンとは区別します。

## 人手判定による妥当性検証

抽出方法と一致度の算出方法は [human_validation/README.md](human_validation/README.md) を参照してください。

## 学習損失の推移（補足結果）

```sh
/venv-a/bin/python -m evaluation.learning_curves
```

`logs/train/` の 7 条件 × 3 シード（0、42、271828）の学習ログを使用します。1 epoch は 3,299 ステップ、10 epoch で 32,990 ステップです。

各シードの学習損失を 201 ステップの移動平均で平滑化します。系列の端は端点の値で補います。曲線は各ステップの 3 シード平均、陰影は平均 ± 1 標本標準偏差（`ddof=1`）です。日本語の図には Noto Sans CJK JP を使用します。

再学習したログを使用する場合は `--log-dir output_dirs/reproduction/logs/train` を指定してください。

出力先は `output_dirs/reproduction/results/learning_curves/` です。

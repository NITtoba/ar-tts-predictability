# GRU による予備検証（補足結果）

基準条件のコーデックトークン列に各介入条件の可逆変換を適用し、同じデータ分割で小型 GRU の介入後トークンの予測 NLL を測る補助実験です。条件 ID は [評価・分析コードの README](../README.md#介入条件名と内部-id) を参照してください。

入力は `emilia_split_v1/d0/train` と `emilia_split_v1/d0/heldout` のHF Datasetの `local_tokens` 列。変換表は `token_transforms/frozen_tables/` の JSON を使用し、`DoseTransform` で manifest の SHA256 と照合します。

リポジトリのルートで実行する。

```bash
/venv-a/bin/python -m evaluation.gru.run_kanade_gru --train-limit 90000 --dev-count 1000 --heldout-limit 500 --epochs 8 --conditions d0,d1,i1,i2,i3,d2,static --modes flat --out output_dirs/reproduction/results/gru/kanade_gru_results.json
```

train の先頭 90,000 発話から seed `42` で 1,000 発話を dev に分離し、残り 89,000 発話を学習に用います。heldout は先頭 500 発話です。入力やテーブルの位置、計算デバイス、seedは `--train-data`、`--heldout-data`、`--table-dir`、`--device`、`--seed` で指定できる。結果は `--out` のJSONに保存する。

## 学習設定

| 項目           | 設定値                                                                                        |
| :------------- | :-------------------------------------------------------------------------------------------- |
| モデル         | 2 層 GRU、隠れ状態 128 次元                                                                   |
| 出力形式       | `flat`（12,800 ID）                                                                           |
| バッチサイズ   | 64 発話                                                                                       |
| オプティマイザ | Adam（学習率 `0.002`）                                                                        |
| エポック数     | 最大 8                                                                                        |
| 乱数シード     | `42`                                                                                          |
| モデル選択     | dev NLL が最良の重みを使用（最良値を `1e-4` より大きく更新できない状態が 3 epoch 続くと終了） |

実験では `flat`（12,800 ID の埋め込みと出力層）を用い、padding を除いたトークン平均 NLL を計算します。

`heldout_ppl2_plugin` は NLL 評価用データ（`heldout`）の介入後トークン列から経験的な隣接トークン対の条件付きエントロピーを求めて算出した PPL2 であり、GRU の予測 NLL とは異なります。

## 出力

実験時の結果は [results/gru/kanade_gru_results.json](../../results/gru/kanade_gru_results.json) にあります。

| キー                  | 内容                                                                                                                 |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------- |
| `heldout_ppl2_plugin` | NLL 評価用データ（`heldout`）の介入後トークン列から経験的な隣接トークン対の条件付きエントロピーを求めて算出した PPL2 |
| `gru_flat.held_nll`   | GRU の heldout NLL（nat/token）                                                                                      |
| `gru_flat.held_ppl`   | heldout NLL の指数                                                                                                   |
| `gru_flat.dev_nll`    | 採用したモデルの dev NLL                                                                                             |
| `gru_flat.epochs_run` | 学習を実行した epoch 数                                                                                              |

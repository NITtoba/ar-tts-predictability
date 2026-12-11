# 学習・評価実行スクリプト

21 ラン（7 条件 × 3 シード）の学習および heldout NLL 評価を一括実行するためのシェルスクリプトです。

## スクリプト一覧

| ファイル                   | 役割                                                                                                             |
| :------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| `train_d0_d1_d2_static.sh` | `d0`, `d1`, `d2`, `static` の各 3 シード（計 12 ラン）の Axolotl 学習を実行                                      |
| `train_i1_i2_i3.sh`        | `i1`, `i2`, `i3` の各 3 シード（計 9 ラン）の Axolotl 学習を実行                                                 |
| `evaluate_nll.sh`          | 学習済み 21 モデルすべてに対し `evaluation.nll.evaluate` を実行し `output_dirs/reproduction/results/nll/` へ出力 |

## 実行例

```bash
# 1. モデル学習（2 GPU 環境）
source /venv-a/bin/activate
bash scripts/train_d0_d1_d2_static.sh
bash scripts/train_i1_i2_i3.sh

# 2. Heldout NLL 評価（全 4,124 発話）
source /venv-a/bin/activate
bash scripts/evaluate_nll.sh
```

学習済みモデルの保存先は `output_dirs/pre-trained_<condition>_<seed>/model/` です。学習ログは `output_dirs/reproduction/logs/train/` に出力します。

学習設定の詳細は [configs/README.md](../configs/README.md)、NLL 評価の詳細は [evaluation/nll/README.md](../evaluation/nll/README.md) を参照してください。

# ar-tts-predictability

「可逆表現介入が自己回帰型音声合成の生成安定性に与える影響の評価」の実験コードおよび補足資料です。

音声コーデック Kanade のトークン列に対する可逆表現介入、各条件での AR モデルの学習、負の対数尤度（NLL）と正常生成率（FFR）の評価に使用したコード・設定・集計結果を収録しています。論文に掲載していない補足結果も以下に示します。

## リポジトリの取得

本論文に対応するコード・設定・集計結果は、タグ `paper-v1.0` で公開しています。
各サブモジュールも特定のコミットに固定しています。

```bash
git clone --recursive --branch paper-v1.0 https://github.com/NITtoba/ar-tts-predictability.git
cd ar-tts-predictability
```

実験環境の構築および各実験の実行手順は、以下の目次から参照してください。

## 目次

| 内容                               | README                                              |
| :--------------------------------- | :-------------------------------------------------- |
| Docker による実験環境の構築        | [docker/](docker/README.md)                         |
| データセットの作成・分割・変換     | [data_preparation/](data_preparation/README.md)     |
| 可逆表現介入・変換表の生成         | [token_transforms/](token_transforms/README.md)     |
| 初期チェックポイントの再現         | [initial_checkpoint/](initial_checkpoint/README.md) |
| AR モデルの学習設定・計算環境      | [configs/](configs/README.md)                       |
| 学習・NLL 評価の一括実行           | [scripts/](scripts/README.md)                       |
| 評価・分析コード                   | [evaluation/](evaluation/README.md)                 |
| 誤り注入応答（EIR）                | [evaluation/eir/](evaluation/eir/README.md)         |
| AR モデルの NLL                    | [evaluation/nll/](evaluation/nll/README.md)         |
| 自動失敗判定・FFR・統計分析        | [evaluation/ffr/](evaluation/ffr/README.md)         |
| 逸脱開始位置・自己情報量・終端確率 | [evaluation/trace/](evaluation/trace/README.md)     |
| GRU による予備検証                 | [evaluation/gru/](evaluation/gru/README.md)         |
| 論文中の図表と集計結果の対応       | [results/](results/README.md)                       |

### 関連リポジトリ・配布データ

| 内容                           | 配布元                                                                                                                |
| :----------------------------- | :-------------------------------------------------------------------------------------------------------------------- |
| 学習用の Axolotl               | [ar-tts-predictability-axolotl](https://github.com/NITtoba/ar-tts-predictability-axolotl)                            |
| 音声コーデック Kanade          | [ar-tts-predictability-kanade](https://github.com/NITtoba/ar-tts-predictability-kanade)                              |
| 音声生成・ASR 評価             | [ar-tts-predictability-J-HARD-TTS-Eval](https://github.com/NITtoba/ar-tts-predictability-J-HARD-TTS-Eval)            |
| 初期チェックポイント           | [Hugging Face](https://huggingface.co/2121-8/ar-tts-predictability-initial-checkpoint)                                |
| 評価用の生成音声・推論トレース | [Hugging Face](https://huggingface.co/datasets/2121-8/ar-tts-predictability-evaluation-data)                          |

> [!TIP]
> 本実験で学習した 21 個の AR モデルは一般公開していません。学習済みモデルの利用を希望される方は、著者までお問い合わせください。</br>
> 学習から実験を再現する手順は各 README に記載しています。また、保存済みの NLL 評価結果と Hugging Face で配布する評価データを用いて、AR モデルの再学習・音声生成を行わずに分析を再現できます。

## 補足結果

以下は論文に掲載していない補足の集計結果です。表の数値はリポジトリに収録した JSON・CSV の値を丸めて示しています。

### 1. GRU による予備検証

2 層・隠れ状態 128 次元の GRU を用いた次トークン予測の結果です。学習用 89,000 発話、検証用 1,000 発話、評価用 500 発話を使用しました。

| 条件         |   PPL2 | GRU NLL (nat/token) |
| :----------- | -----: | ------------------: |
| 基準         | 11.024 |               7.559 |
| 軸3〜4       |  9.078 |               8.547 |
| 軸2〜4       |  8.381 |               9.033 |
| 軸1〜4       |  7.833 |               9.297 |
| 軸0, 2〜4    |  7.980 |               9.301 |
| 全軸         |  7.742 |               9.404 |
| 固定 ID 置換 | 11.024 |               7.552 |

全軸の残差化における GRU NLL（9.404）は一様予測の NLL（$\ln 12800 \approx 9.457$）に近いため、条件間の小さな差の解釈には注意が必要です。

集計結果: [kanade_gru_results.json](results/gru/kanade_gru_results.json)／[実験設定・実行方法](evaluation/gru/README.md)

### 2. 系列長比と音声終了時の終端確率

論文の表 4 から省略した 2 項目です。系列長比は音声区間内のトークン数を期待生成長 $L_{\mathrm{exp}}$ で割った値です。$P_{\mathrm{end}}$ は repetition penalty 適用前の音声終了トークンの確率です。

| 条件         | 系列長比 p90 | 音声終了時の $P_{\mathrm{end}}$ 中央値 |
| :----------- | -----------: | -------------------------------------: |
| 基準         |         1.52 |                                  0.176 |
| 軸3〜4       |         4.75 |                                  0.083 |
| 軸2〜4       |         7.32 |                                  0.107 |
| 軸1〜4       |         7.34 |                                  0.021 |
| 軸0, 2〜4    |         4.81 |                                  0.047 |
| 全軸         |         4.64 |                                  0.021 |
| 固定 ID 置換 |         1.71 |                                  0.184 |

集計結果: [table6.csv](results/end_semantic/table6.csv)／[集計方法](evaluation/trace/README.md)

### 3. リセット境界付近での逸脱開始割合

32 フレーム周期のリセット境界付近を $((t-1)\bmod 32)\in\{30,31,0,1\}$ とします。発話先頭での逸脱は集計から除外しています。逸脱開始位置が 32 通りの位相に一様に分布する場合の期待値は 12.5% です。

| 条件         | 境界付近／対象発話数 | 割合 (%) |
| :----------- | -------------------: | -------: |
| 基準         |               6 / 49 |    12.24 |
| 軸3〜4       |              4 / 100 |     4.00 |
| 軸2〜4       |             10 / 126 |     7.94 |
| 軸1〜4       |             15 / 174 |     8.62 |
| 軸0, 2〜4    |             18 / 162 |    11.11 |
| 全軸         |              9 / 194 |     4.64 |
| 固定 ID 置換 |               4 / 50 |     8.00 |

集計結果: [reset_boundary_table.csv](results/failure_onset/reset_boundary_table.csv)／[集計方法](evaluation/trace/README.md)

### 4. 学習損失の推移

曲線は 3 シードの平均、陰影はシード間の標準偏差です。各シードの学習損失を 201 ステップの移動平均で平滑化しています。

学習ログ: [logs/train/](logs/train/)／[図の生成方法](evaluation/README.md#学習損失の推移補足結果)

学習時は、公開している初期チェックポイントと同じ重みを、非公開の `2121-8/cat_kanade` から読み込みました。

![学習損失の推移（7 条件）](results/learning_curves/tts_learning_curves.svg)

### 5. 条件別の自己情報量の推移

逸脱開始位置の前後 20 フレーム（±800 ms）における自己情報量です。曲線はシードごとの平均を等しい重みで集計した値、陰影はシード間の標準偏差です。

| 条件         | 図                                                           |
| :----------- | :----------------------------------------------------------- |
| 基準         | [SVG](results/surprisal/failure_locked_surprisal_d0.svg)     |
| 軸3〜4       | [SVG](results/surprisal/failure_locked_surprisal_d1.svg)     |
| 軸2〜4       | [SVG](results/surprisal/failure_locked_surprisal_i1.svg)     |
| 軸1〜4       | [SVG](results/surprisal/failure_locked_surprisal_i2.svg)     |
| 軸0, 2〜4    | [SVG](results/surprisal/failure_locked_surprisal_i3.svg)     |
| 全軸         | [SVG](results/surprisal/failure_locked_surprisal_d2.svg)     |
| 固定 ID 置換 | [SVG](results/surprisal/failure_locked_surprisal_static.svg) |

### 6. 音声終了トークン未生成・EOS 未到達の件数

全 2,100 発話について、音声区間の終了と出力系列全体の終了を区別して集計した補足結果です。

| 条件         | 発話数 | 音声終了トークン未生成 | EOS 未到達の件数 |
| :----------- | -----: | ---------------------- | ---------------- |
| 基準         |    300 | 0                      | 6                |
| 軸3〜4       |    300 | 0                      | 22               |
| 軸2〜4       |    300 | 0                      | 25               |
| 軸1〜4       |    300 | 0                      | 43               |
| 軸0, 2〜4    |    300 | 0                      | 1                |
| 全軸         |    300 | 0                      | 0                |
| 固定 ID 置換 |    300 | 0                      | 2                |

集計結果: [termination_counts.csv](results/end_semantic/termination_counts.csv)／[集計方法](evaluation/trace/README.md)


## 出典

本研究では、学習用音声データとして Amphion が公開する [Emilia-Large](https://huggingface.co/datasets/amphion/Emilia-Dataset) に含まれる Emilia および Emilia-YODAS の日本語音声を使用しました（[He et al., 2025](https://arxiv.org/abs/2501.15907)）。

AR モデルの初期チェックポイントは、国立情報学研究所 大規模言語モデル研究開発センターが公開する [llm-jp-3-150m-instruct3](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3) をもとに構築しました。

## ライセンス

- 本リポジトリのコードは [MIT ライセンス](LICENSE) で公開しています。
- `results/` と `logs/` に収録したデータ、および `evaluation/human_validation/` 内の CSV ファイルは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja) で公開しています。

使用したデータやモデルの利用条件は、各出典元のライセンスに従います。

- [Emilia および Emilia-YODAS（Amphion のデータセットカード）](https://huggingface.co/datasets/Amphion/Emilia-Dataset)
- [J-HARD-TTS-Eval（Parakeet のデータセットカード）](https://huggingface.co/datasets/Parakeet-Inc/J-HARD-TTS-Eval)
- [Kanade（25 Hz 版のモデルカード）](https://huggingface.co/frothywater/kanade-25hz)
- [llm-jp-3-150m-instruct3（LLM-jp のモデルカード）](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3)
- [LibriSpeech（OpenSLR の配布ページ）](https://www.openslr.org/12/)

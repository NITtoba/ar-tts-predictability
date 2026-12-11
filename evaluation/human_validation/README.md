# 人手判定による妥当性検証

論文 4.4 節・表 2 に対応します。

## 一致度の算出

`kanade_annotation_key_validation.csv` は実験時の自動判定結果、`第1評価者結果.csv` と `第2評価者結果.csv` は同じ 50 発話の人手判定結果です。人手判定 CSV は `clip_id` と `脱落(0/1)`、`反復(0/1)`、`途中打ち切り(0/1)`、`挿入(0/1)`、`崩壊(0/1)` の列を使用します。

```bash
/venv-a/bin/python -m evaluation.human_validation.metrics
```

表 2 は第 1 評価者を正解、自動判定を予測として、失敗あり・正常生成・5 種類の失敗カテゴリごとの適合率、再現率、F1 スコア、Cohen's κ を求めます。評価者間の κ は正常生成と 5 種類の失敗カテゴリについて算出します。カテゴリの重複を許し、いずれかの失敗があれば失敗あり、すべてなければ正常生成とします。

発話の対応付けには `clip_id` を使います。抽出スクリプトを再実行する必要はありません。集計結果は `output_dirs/reproduction/results/human_validation/human_validation.json` に保存します。

## 人手判定用 50 発話の抽出（論文 4.4 節）

`sample_human_validation.py` で複数の失敗カテゴリが検出された発話に単一の代表カテゴリを割り当てる際は、**反復 ＞ 挿入 ＞ 早期終了 ＞ 欠落 ＞ 崩壊** の優先順を適用しています。

混合整数計画（SciPy の `milp`）で 80 件を抽出し、そこから 50 件を選びます。乱数シードは順に 42、50 です。

| 代表カテゴリ | 80 件 | 50 件 |
| ------------ | ----: | ----: |
| 反復         |    18 |    11 |
| 欠落         |    18 |    11 |
| 早期終了     |    19 |    11 |
| 失敗なし     |    18 |    10 |
| 挿入         |     4 |     4 |
| 崩壊のみ     |     3 |     3 |

各入力文は最大 2 件とします。80 件の抽出では各ラン 3〜4 件、各条件 11〜12 件、各サブセット 40 件を選びます。50 件の抽出では各ラン 2〜3 件、各条件 7〜8 件、各サブセット 25 件とし、解が得られなければ各サブセット 22〜28 件とします。挿入 4 件と崩壊のみ 3 件はすべて残します。最適化の時間上限は 30 秒、相対 MIP ギャップは 0.02 です。ソルバーの版や実行条件により選ばれる発話が異なる場合があります。

`output_dirs/reproduction/results/human_validation/` に未記入の評価票（`kanade_annotation_sheet_validation_50.csv`）と自動判定結果の対応表（`kanade_annotation_key_validation_50.csv`）を出力します。音声パスは `J-HARD-TTS-Eval/tts_inference/tts_data/` からの相対パスです。

```bash
/venv-a/bin/python -m evaluation.human_validation.sample_human_validation
```

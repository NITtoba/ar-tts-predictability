# 集計結果・図表一覧（論文掲載分および補足）

論文に掲載した数値・図の元となる集計結果と、本文から省略した補足集計を格納しています。ファイル名の表番号は実験時の番号を維持しているため、論文中の表番号とは異なる場合があります。

## 論文掲載の表・図との対応

| 論文中の番号   | 内容                                                                     | 対応ファイル                                                                                                                       | 生成スクリプト                                                                             |
| :------------- | :----------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| **表 1**       | 32 フレーム周期における各介入条件の EIR 累積誤差量                       | `eir/tosp_real_results.json`                                                                                                       | `evaluation/eir/run_kanade_eir.py`                                                         |
| **表 2**       | Kanade 音声 50 発話における自動判定器と第 1 評価者の一致度               | `../evaluation/human_validation/` の判定 CSV（入力）、`results/human_validation/human_validation.json`                             | `evaluation/human_validation/metrics.py`                                                   |
| **4.4 節本文** | 第 1 評価者と第 2 評価者の Cohen's κ                                     | 同上                                                                                                                               | `evaluation/human_validation/metrics.py`                                                   |
| **表 3**       | 各介入条件における FFR、$\Delta$FFR、NLL、PPL2、失敗カテゴリ付与率       | `ffr/condition_ffr.csv`, `ffr/run_ffr.csv`, `nll/emilia_*_summary.json`, `../token_transforms/frozen_tables/manifest.json`（PPL2） | `evaluation/ffr/primary_ffr.py`, `evaluation/nll/evaluate.py`, `token_transforms/build.py` |
| **5.2 節本文** | Spearman 順位相関・正確な両側置換検定および GLMM オッズ比                | `ffr/spearman.json`, `ffr/glmm.json`                                                                                               | `evaluation/ffr/spearman.py`, `evaluation/ffr/glmm.py`                                     |
| **図 1**       | 評価パイプライン構成図                                                   | —                                                                                                                                  | —                                                                                          |
| **表 4**       | 早期終了または崩壊に対応する逸脱開始位置                                 | `failure_onset/table5.csv`                                                                                                         | `evaluation/trace/failure_locked.py`                                                       |
| **図 2**       | 逸脱開始前後の平均自己情報量の推移（全条件）                             | `surprisal/failure_locked_surprisal.svg`                                                                                           | `evaluation/trace/surprisal_all_conditions.py`                                             |
| **表 4**       | 過長生成率と音声区間の終端確率（$\tau \le 1.3$ 最大 $P_{\mathrm{end}}$） | `end_semantic/table6.csv`                                                                                                          | `evaluation/trace/end_semantic_hazard.py`                                                  |

## 本稿未掲載の補足結果

以下は論文に掲載していない補足集計です。数値表・図の元データと生成コードを示します。

### 1. GRU による予備検証

- **ファイル**: `gru/kanade_gru_results.json`（生成: `evaluation/gru/run_kanade_gru.py`）
- **内容**: 2 層・隠れ状態 128 次元の GRU（seed `42`）による各条件の PPL2 および heldout 500 発話 NLL。

### 2. 過長生成表の追加列

- **ファイル**: `end_semantic/table6.csv`（列 `length_ratio_p90`, `audio_end_p_end_semantic_median`）（生成: `evaluation/trace/end_semantic_hazard.py`）
- **内容**: 期待生成長に対する系列長比の 90 パーセンタイル値（`length_ratio_p90`）、最初の `<|end_semantic_token|>` 出力時点の $P_{\mathrm{end}}$ 中央値（`audio_end_p_end_semantic_median`）。

### 3. リセット境界付近での逸脱開始割合

- **ファイル**: `failure_onset/reset_boundary_table.csv`（生成: `evaluation/trace/reset_boundary_table.py`）
- **内容**: 発話先頭での逸脱を除いた発話のうち、逸脱開始位置が 32 フレーム周期の境界付近 $((t-1)\bmod 32)\in\{30,31,0,1\}$（一様分布仮定時の期待値 12.5%）に該当した発話数・対象発話数・割合の条件別一覧（本文 5.4 節には残差化条件の範囲 `4.0〜11.1%` のみ記載）。

### 4. 学習損失推移図・条件別自己情報量推移図

- **ファイル**: `surprisal/failure_locked_surprisal_{d0,d1,d2,i1,i2,i3,static}.svg`（生成: `evaluation/trace/surprisal_by_seed.py`）、[`learning_curves/tts_learning_curves.svg`](learning_curves/tts_learning_curves.svg)（[学習曲線の生成方法](../evaluation/README.md#学習損失の推移補足結果)）
- **内容**: 条件別の逸脱前後の自己情報量（シード平均・標準偏差、7 条件分）および学習損失の 3 シード平均・標準偏差推移（201 ステップ移動平均）。

### 5. 音声終了トークン未生成・EOS 未到達の件数

- **ファイル**: [`end_semantic/termination_counts.csv`](end_semantic/termination_counts.csv)（集計: `evaluation/trace/termination_counts.py`）
- **内容**: 各条件の全発話数、音声終了トークン未生成数、EOS 未到達数、および全条件の合計。両指標は独立に数えます。

## 保存済みの結果と再計算結果

- `nll/emilia_<condition>_<seed>.jsonl.gz`：発話単位の NLL 合計と対象トークン数（全 21 ラン）。
- `nll/emilia_<condition>_<seed>_summary.json`：モデル単位の NLL と信頼区間、評価件数、実行設定。
- `ffr/utterance_flags.csv`：全 2,100 発話の自動判定結果。
- `failure_onset/align_input.jsonl`、`failure_onset/char_times.jsonl`：逸脱開始位置の集計に用いた中間データ。

学習ログは [logs/train/](../logs/train/) にあります。各指標の定義と再計算方法は [evaluation/README.md](../evaluation/README.md) を参照してください。

ここに保存した結果は実験当時の記録です。再計算結果は `output_dirs/reproduction/results/` に保存し、既存の結果は変更しません。実験後にコードの配置を変更したため、JSON やログに記録されたパス・コードの SHA256 は現行のものと異なる場合があります。

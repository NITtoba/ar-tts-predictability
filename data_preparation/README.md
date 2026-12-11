# データセットの作成と変換

Emilia の音声を Kanade のトークン列に変換し、学習用（train）と評価用（heldout）に分割した後、全 7 表現介入条件のデータセットを作成します。

## 0 . 前処理

前処理として [Emilia-Large](https://huggingface.co/datasets/amphion/Emilia-Dataset) の日本語サブセット（Emilia および Emilia-YODAS）を結合したデータセットを `./raw-tts-dataset_emilia` に保存します。既に保存済みの場合はこのステップをスキップできます。

```bash
/venv-a/bin/python -m data_preparation.make_dataset
```

## 1. 音声をコーデックトークン列へ符号化

前のステップで作成したデータセット（`./raw-tts-dataset_emilia`）を入力して Emilia の音声をコーデックトークン列へ符号化します。
入力は DatasetDict で、`audio` 列に音声ファイルのパス、`text` 列に入力文が格納されている必要があります。出力は DatasetDict で、`local_tokens` 列にトークン ID 列が格納されます。

| 項目           | 設定値                                                                      |
| :------------- | :-------------------------------------------------------------------------- |
| 音声コーデック | [`frothywater/kanade-25hz`](https://huggingface.co/frothywater/kanade-25hz) |
| Revision       | `16c9a61ff94a1a197306ab0d4c71865a2ffafbd1`                                  |
| フレームレート | 25 Hz                                                                       |
| 語彙数         | 12,800                                                                      |
| バッチサイズ   | 8                                                                           |
| GPU 数         | 2                                                                           |

```bash
/venv-b/bin/torchrun --nproc_per_node=2 data_preparation/encode_hf_dataset_batch.py \
  --input-dir ./raw-tts-dataset_emilia \
  --output-dir ./tts-dataset_emilia \
  --audio-column audio --text-column text --batch-size 8
```

`--audio-column` と `--text-column` には入力データセットの列名を指定します。符号化できない行は除外し、各 GPU の処理結果を元の行順に戻して保存します。

出力は DatasetDict（既定の split は `train`）です。

| 列名           | 内容                            |
| :------------- | :------------------------------ |
| `text`         | 入力文                          |
| `local_tokens` | 音声トークン ID 列（0〜12,799） |

## 2. 学習用・評価用データセットの分割

D0 の全発話から `numpy.random.default_rng(20261008).permutation(N)` により 1%（`round(N * 0.01)` 件）を抽出します。NFKC 正規化と空白除去の後で同一となる入力文が元データ全体に 2 件以上ある場合、heldout から除外して train に戻します。残った候補の行番号を昇順に並べ、学習用・評価用の両方を元の行順で保存します。

実験時の分割結果は以下のとおりです。

| 区分    |    発話数 |
| :------ | --------: |
| 分割前  | 1,323,823 |
| train   | 1,319,699 |
| heldout |     4,124 |

```bash
/venv-a/bin/python -m data_preparation.make_emilia_heldout \
  --base ./tts-dataset_emilia \
  --out-root ./emilia_split_v1 \
  --num-proc 8
```

出力先には未作成または空のディレクトリを指定してください。

```text
emilia_split_v1/
├── split_manifest.json
├── heldout_indices.npy
└── d0/
    ├── train/
    └── heldout/
```

`heldout_indices.npy` はEmilia の元の発話 ID ではなく、分割前の D0 データセットにおける heldout の行番号です。同じ発話を再抽出するには、符号化後の D0 の内容と行順を揃える必要があります。実験時の [`split_manifest.json`](split_manifest.json) には分割条件、発話数、行番号ファイルの SHA256（`heldout_indices_sha256`）、正規化済みテキストの MD5 を行順に連結した値の SHA256（`heldout_text_md5_sha256`）が記録されています。

## 3. 各条件のデータセット作成

論文の実験に使用した変換表は [token_transforms/frozen_tables/](../token_transforms/frozen_tables/) にあります。

> [!NOTE]
> 係数を再探索する必要はありません。</br>
> もし、変換表を再生成する場合は、[token_transforms/README.md](../token_transforms/README.md) を参照してください。再生成した変換表を使用する場合は `--table-root` でそのディレクトリを指定してください。

分割済みの D0 の train と heldout を別々に変換します。全条件で発話数、行順、入力文、train・heldout への所属を維持します。

```bash
/venv-a/bin/python -m data_preparation.make_dose_dataset \
  --split-root ./emilia_split_v1 \
  --num-proc 8
```

全 6 条件の train と heldout を生成します。各条件の保存先は `emilia_split_v1/<condition>/<split>/` です。

> [!NOTE]
> また、条件と分割を指定して変換することもできます。
>
> ```bash
> python -m data_preparation.make_dose_dataset \
>   --split-root ./emilia_split_v1 \
>   --conditions i1 --splits heldout --num-proc 8
> ```

変換表の SHA256 を manifest と照合し、抽出した発話について順変換後に逆変換すると元の ID 列に戻ることを検証します。各データセットの隣に `train.conversion_manifest.json` または `heldout.conversion_manifest.json` を保存します。

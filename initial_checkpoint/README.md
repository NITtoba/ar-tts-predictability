# 初期チェックポイントの生成

本手順は、実験に使用した共通の初期チェックポイント [`2121-8/ar-tts-predictability-initial-checkpoint`](https://huggingface.co/2121-8/ar-tts-predictability-initial-checkpoint) の重みと tokenizer を、元の言語モデルから生成します。

## 環境構築と実行

```bash
python -m venv .venv-initial
source .venv-initial/bin/activate
python -m pip install -r initial_checkpoint/requirements-initial-checkpoint.txt
python -m initial_checkpoint.initial_checkpoint --output-dir ./output_dirs/initial-checkpoint
```

元モデル [`llm-jp/llm-jp-3-150m-instruct3`](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3) の revision `5be263e1a3613cd5c163f41ad828c8de6a2aa6ec` を取得する。元モデルのライセンス・利用条件に従うこと。

## 構成

元の tokenizer は 99,574 token、元モデルの埋め込みは 99,584 行。次の順に通常の `AddedToken`（`normalized=False`）を追加する。

| token                                        |              ID |
| -------------------------------------------- | --------------: |
| `<\|start_semantic_token\|>`                 |           99574 |
| `<\|end_semantic_token\|>`                   |           99575 |
| `<\|semantic_0\|>` 〜 `<\|semantic_12799\|>` | 99576 〜 112375 |

追加後の tokenizer は 112,376 token。モデルの語彙を 32 の倍数の 112,384 行に拡張し、tokenizer に対応しない末尾 8 行も含め、ID 99574 以降を float32 正規分布（平均 0、標準偏差 0.02）で再初期化する。入力埋め込みは seed 42、独立した出力埋め込みは seed 43。元の tokenizer に対応する行と他の重みは保持する。元モデルの未使用の余剰行にも新規 token が割り当たるため、その行も再初期化する。

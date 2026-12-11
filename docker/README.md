# 実験環境の構築（Docker）

実験に使用した Python 環境を Docker 上に構築するための設定とスクリプトです。AR モデルの学習・ASR 評価用と、Kanade による音声の符号化・生成用の 2 つの仮想環境を作成します。

## 1. コンテナの作成

リポジトリのルートから実行してください。サブモジュールはルート直下の `axolotl/`、`kanade/`、`J-HARD-TTS-Eval/` に配置します。

```bash
git submodule update --init --recursive
docker build -t ar-tts-predictability docker/

docker run --gpus all --shm-size=16g -it \
  --name ar-tts-predictability \
  -v "$PWD:/workspace" \
  ar-tts-predictability bash
```

上記は GPU 2 枚を搭載したホストでの実行例です。


## 2. Python 環境の構築

```bash
cd /workspace
bash docker/install-a.sh
bash docker/install-b.sh
```

| 仮想環境 | 主な用途 | 依存ライブラリのバージョン |
| :--- | :--- | :--- |
| `/venv-a` | Axolotl による学習、ASR、NLL 評価・統計分析 | [constraints-a.txt](constraints-a.txt) |
| `/venv-b` | Kanade による音声の符号化・生成 | [constraints-b.txt](constraints-b.txt) |

※ OS パッケージは Docker イメージの作成時に [apt-packages.txt](apt-packages.txt) に従ってインストールします。

もし、コンテナ内で図を生成する場合は以下のコマンドを実行してください。

```bash
# Noto Sans CJK JP のインストール
apt-get update
apt-get install -y --no-install-recommends fonts-noto-cjk

# matplotlib のインストール
source /venv-a/bin/activate
python -m pip install -c docker/constraints-a.txt matplotlib
deactivate
```

## 3. 環境の確認

各仮想環境で依存関係と CUDA の認識状況を確認します。

```bash
/venv-a/bin/python -m pip check
/venv-a/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'

/venv-b/bin/python -m pip check
/venv-b/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
```

## 4. 実験の実行

各処理を実行する前に、対応する仮想環境を有効にしてください。

| 処理 | 仮想環境 | 実行方法 |
| :--- | :--- | :--- |
| データセットの作成・符号化・分割・変換 | `/venv-a` | [data_preparation/README.md](../data_preparation/README.md) |
| データセットの符号化 | `/venv-b` | 同上 |
| 変換表の生成 | `/venv-a` | [token_transforms/README.md](../token_transforms/README.md) |
| AR モデルの学習・heldout NLL 評価 | `/venv-a` | [scripts/README.md](../scripts/README.md) |
| 音声生成・推論トレースの取得 | `/venv-b` | [J-HARD-TTS-Eval](https://github.com/NITtoba/ar-tts-predictability-J-HARD-TTS-Eval) の `tts_inference/README.md` |
| ASR・CER 評価 | `/venv-a` | 同上 |
| FFR・統計分析・逸脱開始位置・終端確率・EIR・GRU・図の生成 | `/venv-a` | [evaluation/README.md](../evaluation/README.md) |

初期チェックポイント自体を作成・検証する場合は、[initial_checkpoint/README.md](../initial_checkpoint/README.md) に記載した専用の環境を使用してください。

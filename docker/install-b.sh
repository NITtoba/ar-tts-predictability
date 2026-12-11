#!/usr/bin/env bash
set -euo pipefail

# Run from the main repository using the Ubuntu 24.04 system Python.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

/usr/bin/python3.12 -m venv /venv-b
source /venv-b/bin/activate
python -m pip install -c constraints-b.txt pip setuptools

# Install the recorded CUDA 13.0 PyTorch and TorchAudio wheels.
python -m pip install -c constraints-b.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch torchaudio

# Local Kanade, dataset tokenization and TTS inference.
# KanadePipeline is imported by encode_hf_dataset_batch.py.
# The furigana-spans revision is a public snapshot of version 0.2.0.
python -m pip install -c constraints-b.txt \
    -e ../kanade \
    datasets transformers lightning librosa einops \
    'furigana-spans @ git+https://github.com/getuka/furigana-spans.git@cdad65e74210dae0c765a0724cd981ba183a34c0'

python -m pip check

#!/usr/bin/env bash
set -euo pipefail

# Run from the main repository using the Ubuntu 24.04 system Python.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

/usr/bin/python3.12 -m venv /venv-a
source /venv-a/bin/activate
python -m pip install -c constraints-a.txt pip

# CUDA 13.0 PyTorch and TorchCodec wheels.
python -m pip install -c constraints-a.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch torchcodec
python -m pip install -c constraints-a.txt 'torchaudio===2.11.0'
python -m pip install -c constraints-a.txt --no-deps \
    --index-url https://download.pytorch.org/whl/cu130 torchvision

# Axolotl training dependencies (DDP, sample packing, Liger, ruby dropout).
python -m pip install -c constraints-a.txt \
    accelerate datasets transformers tokenizers safetensors huggingface-hub hf-xet peft trl \
    bitsandbytes torchao axolotl-contribs-lgpl axolotl-contribs-mit liger-kernel triton \
    numba einops fastcore evaluate wandb tensorboard pydantic addict fire click pyyaml \
    python-dotenv posthog psutil art colorama requests packaging zstandard tqdm \
    sentencepiece pandas numpy scipy nvidia-ml-py

# Whisper, ReazonSpeech ESPnet and CER dependencies.
python -m pip install -c constraints-a.txt \
    librosa soxr soundfile omegaconf jiwer configargparse typeguard humanfriendly filelock \
    jamo h5py kaldiio torch-complex nltk protobuf hydra-core opt-einsum lightning pypinyin \
    espnet-tts-frontend ci-sdr fast-bss-eval asteroid-filterbanks editdistance \
    importlib-metadata

# Statistical analysis and Japanese text normalization.
python -m pip install -c constraints-a.txt statsmodels pykakasi

# Native extension build tools; wheel is a build tool, absent from the recorded pip list.
python -m pip install -c constraints-a.txt \
    setuptools setuptools-scm cython cmake ninja wheel
python -m pip install -c constraints-a.txt --no-build-isolation \
    ctc-segmentation pyworld pyopenjtalk

# ASR packages. ReazonSpeech and Model Zoo revisions come from J-HARD-TTS-Eval/uv.lock.
python -m pip install -c constraints-a.txt --no-deps \
    espnet \
    'espnet-model-zoo @ git+https://github.com/espnet/espnet_model_zoo.git@8b7301923c1c529a126c86c16fc73ce356b94d62' \
    'reazonspeech-espnet-asr @ git+https://github.com/reazon-research/ReazonSpeech.git@5a120830a2240f0237a153c081c995c767fc6d02#subdirectory=pkg/espnet-asr'

# Ruby analysis: public 0.1.0 revision; package source matches the private repository snapshot.
# The original installed Git revision was not recorded in pip list.
python -m pip install -c constraints-a.txt \
    'furigana-spans @ git+https://github.com/getuka/furigana-spans.git@100698e328047669c3cb2116a754b1ef480b2f2a'

# FlashAttention must build against the installed PyTorch and CUDA toolkit.
MAX_JOBS=4 python -m pip install -c constraints-a.txt --no-build-isolation --no-deps flash-attn

# Trust only the mounted research fork during this install; do not change global Git config.
(
    task_git_dir=$(mktemp -d)
    trap 'rm -rf -- "$task_git_dir"' EXIT
    mkdir -p "$task_git_dir/git"
    git config --file "$task_git_dir/git/config" --add safe.directory "$(cd ../axolotl && pwd -P)"
    XDG_CONFIG_HOME="$task_git_dir" python -m pip install --no-deps -e ../axolotl
)

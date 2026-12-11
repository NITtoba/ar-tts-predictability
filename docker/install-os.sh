#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# The CUDA devel base image supplies CUDA, cuDNN, NCCL and the base toolchain.
# Only additional dependencies for Python and audio processing are listed here.
mapfile -t packages < apt-packages.txt
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
/usr/bin/python3.12 --version

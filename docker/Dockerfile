FROM nvcr.io/nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04

COPY install-os.sh apt-packages.txt /tmp/reproduction/
RUN bash /tmp/reproduction/install-os.sh \
    && rm -rf /tmp/reproduction /var/lib/apt/lists/*

WORKDIR /workspace

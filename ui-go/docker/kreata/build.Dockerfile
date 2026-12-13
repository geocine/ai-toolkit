# kreata build toolbox matched to the worker image: Ubuntu 24.04 + CUDA 13.0,
# so the binary links the worker's own libcublas/libcudart .so.13.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates pkg-config git \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:${PATH} LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.92.0
WORKDIR /workspace

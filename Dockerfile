# syntax=docker/dockerfile:1
#
# Multi-target Dockerfile for muse-me (CPU & CUDA GPU):
#   CPU (default):  docker build -t muse-me .
#   CUDA GPU:       docker build --target cuda -t muse-me:cuda .
#   Specific arch:  docker build --target cuda --build-arg CUDA_ARCH=sm_80 -t muse-me:cuda .
#
# Run OpenAI-compatible server:
#   docker run --rm -p 8080:8080 -v /path/to/models:/models:ro muse-me
#   docker run --rm --gpus all -p 8080:8080 -v /path/to/models:/models:ro muse-me:cuda

# =============================================================================
# Stage 1 (CUDA): Build with NVIDIA CUDA toolkit + Rust stable
# =============================================================================
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder-cuda

ARG CUDA_ARCH=""
ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/usr/local/cuda/bin:${PATH} \
    CUDA_PATH=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        binutils \
        g++ \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY cuda ./cuda
COPY src ./src

RUN if [ -n "${CUDA_ARCH}" ]; then \
        CUDA_ARCH="${CUDA_ARCH}" cargo build --release --features cuda; \
    else \
        cargo build --release --features cuda; \
    fi

# =============================================================================
# Runtime Target (CUDA): docker build --target cuda -t muse-me:cuda .
# =============================================================================
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04 AS cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin muse \
    && mkdir -p /models && chown muse:muse /models

COPY --from=builder-cuda /src/target/release/muse-me /usr/local/bin/muse-me

USER muse
WORKDIR /models
EXPOSE 8080

ENTRYPOINT ["muse-me"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080", "--model", "/models", "--device", "cuda:0"]

# =============================================================================
# Stage 1 (CPU): Build pure-Rust binary (AVX2 / NEON)
# =============================================================================
FROM rust:1-bookworm AS builder-cpu

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src

RUN cargo build --release

# =============================================================================
# Runtime Target (CPU, default): docker build -t muse-me .
# =============================================================================
FROM debian:bookworm-slim AS cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin muse \
    && mkdir -p /models && chown muse:muse /models

COPY --from=builder-cpu /src/target/release/muse-me /usr/local/bin/muse-me

USER muse
WORKDIR /models
EXPOSE 8080

ENTRYPOINT ["muse-me"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080", "--model", "/models"]

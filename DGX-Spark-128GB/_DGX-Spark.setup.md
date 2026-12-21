# NVIDIA DGX Spark (128 GB Unified, ARM64 GB10) - Machine Setup and Engine Build

One-time setup and engine build instructions for `DGX-Spark-128GB/`. Every model guide in this
directory links here instead of repeating ARM64 GB10 or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA DGX Spark (Grace ARM64 `aarch64` + Blackwell GB10 `sm_121`, 273 GB/s) |
| **Memory** | 128 GB unified LPDDR5X (~112 to 116 GiB safe pool after OS headroom) |
| **OS and Backend** | DGX OS (ARM64 Ubuntu) / CUDA `sm_121` (CMake rewrites `121` to `121a`) |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Build natively on `aarch64` with `CMAKE_CUDA_ARCHITECTURES="121"`; never copy x86_64 or `sm_120` binaries |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Native ARM64 builds only:** Confirm `uname -m` prints `aarch64`. Never copy x86_64 binaries or prebuilt x64 release tarballs onto the Spark.
- **CUDA Toolkit:** Requires **CUDA 12.9+** for `sm_121` (DGX OS ships with CUDA 13.x).
- **Pin `121`, not `120`:** CMake rewrites `"121"` to **`121a`** (`Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a`) and enables GB10-specific CUDA MoE and decode kernels (`mmq-few.cu` / `mmvq.cu`).
- **Unified memory headroom:** Check `free -h` before launching large models and reserve **12 to 16 GiB** for DGX OS and background services.

## Upstream Master

Primary engine for all new and modern guides (Muse Glimmer 1.5, Qwen4-35B-A3B, NemoChonk Nano,
Inkling 2 Mini, and LFM2.5). Upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
(`master`) runs `q8_0` / `q8_0` KV cache natively on GB10 and does not require
`llama-cpp-turboquant`.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/Documents/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- If you already built `~/Documents/GitHub/llama.cpp-muse` or `~/Documents/GitHub/llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models ([DGX-Spark-Bonsai-2-27B.md](DGX-Spark-Bonsai-2-27B.md)). Build from source on the Spark because PrismML's prebuilt CUDA tarballs are x86_64. Keep it in its own directory (`~/Documents/GitHub/llama.cpp-prism`). Requires `prism-b10658` or newer.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server
```

Verify before loading Bonsai 2 weights:

```bash
uname -m
cd ~/Documents/GitHub/llama.cpp-prism/build/bin
./llama-server --version
./llama-server --help | grep -E 'PTQ1|PQ2' || true
```

## Legacy TurboQuant Fork

Required for [DGX-Spark-Qwen3.6.md](DGX-Spark-Qwen3.6.md) and
[DGX-Spark-Qwen3.8.md](DGX-Spark-Qwen3.8.md) while those guides pass `--cache-type-v turbo4`.
All other guides in `DGX-Spark-128GB/` use `q8_0` / `q8_0` KV and run natively on upstream
`master`.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone -b feature/turboquant-kv-cache https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server
mkdir -p build/bin/kv-cache
./build/bin/llama-server --help | grep -A2 cache-type-v
```

## Verify Before Running Any Guide

```bash
# 1. Confirm ARM64 host, memory baseline, and GPU status
uname -m
free -h
nvidia-smi

# 2. Confirm binary version and GB10 device detection
cd ~/Documents/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared NVIDIA DGX Spark ARM64 GB10 setup and build guide)

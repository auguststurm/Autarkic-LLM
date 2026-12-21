# Dual RTX PRO 6000 Blackwell Max-Q (192 GB) - Machine Setup and Engine Build

One-time setup and engine build instructions for `Dual-RTX6000-192GB/`. Every `llama.cpp` model
guide in this directory links here instead of repeating CUDA or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | Dual NVIDIA RTX PRO 6000 Blackwell Max-Q (300 W TDP each) |
| **Memory** | 96 GB GDDR7 per card (192 GB total, ~95.6 GiB usable per GPU) |
| **OS and Backend** | Ubuntu Linux / CUDA `sm_120` (CMake rewrites `120` to `120a`) |
| **Default Weights Directory** | `/data/AIML/models` (dedicated NVMe via `--local-dir`) |
| **Default Engine Directory** | `/data/AIML/` (legacy checkouts live in `~/Documents/GitHub/`) |
| **Safety Rule** | Pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none`; never run blanket `pkill llama-server` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Driver and CUDA Toolkit:** Use NVIDIA Open Kernel Modules (driver `570+`; verified on `595.99.02` and `595.112.07`) and CUDA Toolkit `12.8+` (verified on CUDA `13.5`).
- **Multi-GPU isolation:** Always pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none` for single-card servers so other active GPUs stay untouched.
- **No blanket kills:** Never run `pkill llama-server` on a multi-GPU host. Stop one server with `Ctrl-C` in its terminal or by exact PID.
- **Idle and port checks:** Run `nvidia-smi` and `ss -ltn` before launching any server to avoid colliding with an occupied GPU or port.
- **Video input (optional):** Guides with video support (such as Muse Glimmer 1.5) require `ffmpeg` and `ffprobe` on `PATH` (`sudo apt install -y ffmpeg`).
- **Separate runtimes:** [Dual-RTX6000-GLM-5.3-Flash-TensorFold.md](Dual-RTX6000-GLM-5.3-Flash-TensorFold.md) uses TensorFold, not `llama.cpp`; follow its own self-contained build steps.

## Upstream Master

Primary engine for all new and modern guides. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Blackwell `sm_120a` Flash Attention and does not require
`llama-cpp-turboquant`.

One compiled `master` binary serves Muse Glimmer 1.5, Qwen4-35B-A3B, NemoChonk Nano, Qwen3.8,
Qwen3.6, Qwen3-Coder-Next, and Inkling 2 Mini (at the minimum commit listed in each model guide).

```bash
cd /data/AIML
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place (do not delete `build/` while a server runs from that tree):

```bash
cd /data/AIML/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- CMake rewrites `"120"` to `120a` (`Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`). If you see `no kernel image is available for execution on the device`, confirm `nvcc --version` is `12.8+` and rebuild.
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- **Existing workstation checkouts:** Newer guides in this directory reference `/data/AIML/llama.cpp-muse`, and the tested Inkling 2 Mini guide uses a pinned checkout at `~/Documents/GitHub/llama.cpp-inkling` (`b12843` / `918fe468d`). Keep any existing working checkout in place or use one shared `/data/AIML/llama.cpp` checkout and match your `cd` path.

## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models ([Dual-RTX6000-Bonsai-2-27B.md](Dual-RTX6000-Bonsai-2-27B.md)). Keep it in its own directory (`llama.cpp-prism`) so your upstream `master` tree stays untouched. Requires `prism-b10658` or newer.

```bash
cd ~/Documents/GitHub
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server
```

Verify before loading Bonsai 2 weights:

```bash
cd ~/Documents/GitHub/llama.cpp-prism/build/bin
./llama-server --version
./llama-server --help | grep -E 'PTQ1|PQ2' || true
```

Prebuilt alternative: [PrismML CUDA 12.8 Linux x64](https://github.com/PrismML-Eng/llama.cpp/releases/latest) (`llama-prism-*-bin-linux-cuda-12.8-x64.tar.gz`). Source build with `"120"` is more reliable on Blackwell.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `Dual-RTX6000-192GB/` uses `q8_0` / `q8_0` KV cache and runs on
upstream `master`. Older guides (`Qwen3.6`, `Qwen3.8`, `Qwen3-Coder-Next`, `Muse-Glimmer`) built
[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
(`feature/turboquant-kv-cache`) in `~/Documents/GitHub/llama-cpp-turboquant`.

Build this legacy fork only if you explicitly want to test optional `--cache-type-v turbo2`,
`turbo3`, or `turbo4` capacity fallbacks:

```bash
cd ~/Documents/GitHub
git clone -b feature/turboquant-kv-cache https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server
mkdir -p build/bin/kv-cache
```

## Verify Before Running Any Guide

```bash
# 1. Confirm target GPU is idle and check PCI bus IDs
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.used,memory.total,temperature.gpu,power.limit --format=csv

# 2. Confirm target port is free
ss -ltn | grep -E ':808[0-9]|:809[0-9]' || true

# 3. Confirm CUDA devices visible to llama-server
cd /data/AIML/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared Dual RTX PRO 6000 setup and build guide)

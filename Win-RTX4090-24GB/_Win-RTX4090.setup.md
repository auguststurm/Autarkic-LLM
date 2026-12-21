# Windows RTX 4090 (24 GB, WSL2) - Machine Setup and Engine Build

One-time setup and engine build instructions for `Win-RTX4090-24GB/`. Every model guide in this
directory links here instead of repeating WSL2, CUDA, or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA GeForce RTX 4090 (Ada Lovelace AD102, 1,008 GB/s, 450 W TDP) |
| **Memory** | 24 GB GDDR6X (24,564 MiB / 23.99 GiB total) |
| **OS and Backend** | Windows 11 + WSL2 Ubuntu / CUDA `sm_89` |
| **Default Weights Directory** | `~/AIML/models` (native WSL2 ext4, never `/mnt/c/`) |
| **Default Engine Directory** | `~/GitHub/` (native WSL2 ext4) |
| **Safety Rule** | Leave 3.0 to 4.0 GiB VRAM free for Windows desktop; enable Prefer No Sysmem Fallback |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Windows driver and WSL2:** Install WSL2 Ubuntu (`wsl --install` in Admin PowerShell), reboot, and keep the Windows NVIDIA driver current.
- **Never install Linux GPU drivers inside WSL2:** Install only the `cuda-toolkit-*` package from NVIDIA's `wsl-ubuntu` repository. Do **not** install `cuda`, `cuda-drivers`, `nvidia-driver-*`, or `nvidia-cuda-toolkit` inside WSL2 Ubuntu (they overwrite WSL's `libcuda` stub).
- **Native ext4 storage only:** Store models and git clones under `~/` (ext4). Avoid `/mnt/c/...` (slow over 9P and can segfault on `mmap`).
- **WSL2 host RAM cap:** Check `free -h` inside WSL2 before loading hybrid CPU/GPU models. Raise `memory=` in `%UserProfile%\.wslconfig` if WSL2 is capped too low.
- **No silent PCIe spill (WDDM):** In **NVIDIA Control Panel -> Manage 3D Settings -> CUDA - Sysmem Fallback Policy**, select **Prefer No Sysmem Fallback**.
- **Desktop VRAM headroom:** Reserve at least **3.0 to 4.0 GiB** of VRAM for Windows DWM, displays, browser, and IDE.

## Upstream Master

Primary engine for all new and modern guides. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Ada `sm_89` Flash Attention and does not require `llama-cpp-turboquant`.

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `"89"` targets Ada Lovelace AD102 (RTX 4090). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- Omit `GGML_CUDA_FA_ALL_QUANTS` on upstream `master`; `q8_0` / `q8_0` Flash Attention is included by default.
- If you already built `~/GitHub/llama.cpp-muse` or `~/GitHub/llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `Win-RTX4090-24GB/` uses `q8_0` / `q8_0`
KV cache and runs on upstream `master`. Older guides (`Qwen3.6` and `LFM2.5`) built
[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
(`feature/turboquant-kv-cache`) in `~/GitHub/llama-cpp-turboquant`.

Build this fork only if you explicitly test optional `--cache-type-v turbo4` context stretches:

```bash
cd ~/GitHub
git clone -b feature/turboquant-kv-cache https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server
mkdir -p build/bin/kv-cache
```

## Verify Before Running Any Guide

```bash
# 1. Confirm GPU VRAM baseline and WSL2 host RAM
nvidia-smi
free -h

# 2. Confirm binary version and RTX 4090 detection
cd ~/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared Windows RTX 4090 WSL2 setup and build guide)

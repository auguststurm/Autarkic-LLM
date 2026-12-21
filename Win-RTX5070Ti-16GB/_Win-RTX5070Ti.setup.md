# GeForce RTX 5070 Ti (16 GB, WSL2 or Ubuntu) - Machine Setup and Engine Build

One-time setup and engine build instructions for `Win-RTX5070Ti-16GB/`. This directory serves
both Windows WSL2 guides (`Windows-RTX5070Ti-*.md`) and native Ubuntu Linux guides
(`Ubuntu-RTX5070Ti-*.md`).

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA GeForce RTX 5070 Ti (Blackwell GB203, 8,960 CUDA cores, 896 GB/s, 300 W TDP) |
| **Memory** | 16 GB GDDR7 (16,303 MiB / 15.92 GiB usable) |
| **OS and Backend** | Windows 11 WSL2 or Ubuntu Pro Linux / CUDA `sm_120` (CMake rewrites `120` to `120a`) |
| **Default Weights Directory** | `~/AIML/models` (WSL2) or `~/Documents/AIML/models` (Ubuntu) |
| **Default Engine Directory** | `~/GitHub/` (WSL2) or `~/Documents/GitHub/` (Ubuntu) |
| **Safety Rule** | Single-GPU desktop: reserve at least 2.0 to 2.5 GiB VRAM free for OS, displays, and IDE |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Windows WSL2

For `Windows-RTX5070Ti-*.md` guides:

- **Driver and CUDA Toolkit:** Keep the Windows NVIDIA driver current for Blackwell and install **CUDA Toolkit 12.8+** (13.x recommended) from NVIDIA's `wsl-ubuntu` repository inside WSL2. Never install `cuda`, `cuda-drivers`, `nvidia-driver-*`, or `nvidia-cuda-toolkit` inside WSL2 Ubuntu.
- **Native ext4 storage only:** Store models in `~/AIML/models` and checkouts in `~/GitHub/` (never `/mnt/c/`).
- **WSL2 host RAM:** Check `free -h` inside WSL2 before running hybrid CPU-offload models (`-ot` or `--n-cpu-moe`). Raise `memory=` in `%UserProfile%\.wslconfig` when needed.
- **No silent PCIe spill:** In **NVIDIA Control Panel -> Manage 3D Settings -> CUDA - Sysmem Fallback Policy**, select **Prefer No Sysmem Fallback**.
- **Desktop headroom:** Keep `llama-server` VRAM at or below **13.4 GiB** so at least **2.5 GiB** stays free for Windows DWM, displays, browser, and IDE.

## Ubuntu Linux

For `Ubuntu-RTX5070Ti-*.md` guides:

- **Open Kernel Modules required:** Blackwell RTX 50-series GPUs require **NVIDIA Open Kernel Modules** (`nvidia-driver-570-open`, `580-open`, or `595-open`). Legacy closed kernel modules do not bind to GB203.
- **CUDA Toolkit and BIOS:** Install **CUDA Toolkit 12.8+** (13.x recommended). Enable *Above 4G Decoding* and *Re-Size BAR* in BIOS; enroll the MOK key during driver install if Secure Boot is on.
- **Desktop headroom:** Keep `llama-server` VRAM at or below **13.7 GiB** so **2.2 to 2.5 GiB** stays free for GNOME/Wayland, VS Code, and browser tabs.

```bash
# Verify open kernel driver (570+), CUDA toolkit (12.8+ / 13.x), and desktop VRAM baseline
nvidia-smi
nvcc --version
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# Optional: enable persistence mode across restarts
sudo nvidia-smi -pm 1

# Optional: gentle power cap if the 300 W card runs loud in a desktop case (for example 250 W)
# sudo nvidia-smi -pl 250
```

## Upstream Master

Primary engine for all guides in `Win-RTX5070Ti-16GB/`. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Blackwell `sm_120a` Flash Attention and does not require
`llama-cpp-turboquant`.

Use `~/GitHub` on WSL2 or `~/Documents/GitHub` on native Ubuntu Linux:

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `"120"` targets Blackwell GB203; CMake rewrites it to **`120a`** (confirm `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a` in configure output). `no kernel image` means the `120a` rewrite did not happen; confirm `nvcc --version` is `12.8+`.
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- If you already built `llama.cpp-muse` or `llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Verify Before Running Any Guide

```bash
# 1. Confirm GPU VRAM baseline and free port
nvidia-smi
ss -ltn | grep ':8080' || true

# 2. Confirm binary version and Blackwell device detection
cd ~/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared GeForce RTX 5070 Ti WSL2 and Ubuntu setup guide)

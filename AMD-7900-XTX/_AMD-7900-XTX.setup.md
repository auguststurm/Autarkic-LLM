# AMD Radeon RX 7900 XTX (24 GB, Linux) - Machine Setup and Engine Build

One-time setup and engine build instructions for `AMD-7900-XTX/`. Every model guide in this
directory links here instead of repeating Vulkan, ROCm/HIP, or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | AMD Radeon RX 7900 XTX (RDNA3 Navi 31, `gfx1100`, 960 GB/s) |
| **Memory** | 24 GB GDDR6 |
| **OS and Backend** | Linux / **Vulkan** (primary for all standard GGUFs) or **HIP/ROCm** (Ternary Bonsai 2 only) |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Never pass CUDA flags; keep Vulkan and HIP builds in separate directories; reserve 2.5 to 3.5 GiB desktop VRAM |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Vulkan prerequisites (primary path):** Install `libvulkan-dev` and `glslc` (`shaderc`) on `PATH`. CMake stops inside `find_package(Vulkan)` if `glslc` is missing.
- **ROCm / HIP prerequisites (Ternary Bonsai 2 only):** Install the ROCm toolkit (`hipcc`) matching your Linux distribution. Keep the HIP PrismML checkout separate from your Vulkan upstream checkout.
- **Strict backend isolation:** Never mix Vulkan and HIP flags in the same build directory, and never use CUDA build flags on this GPU.
- **Desktop VRAM headroom:** On a single-GPU Linux desktop, check idle VRAM with `rocm-smi` (or `amd-smi`) and leave **2.5 to 3.5 GiB** free for your display server, browser, and IDE.

## Upstream Master

Primary engine for all standard GGUF guides in `AMD-7900-XTX/` (Muse Glimmer 1.5, Qwen4-35B-A3B,
Inkling 2 Mini, Qwen3.6). Upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
(`master`) runs `q8_0` / `q8_0` KV cache natively over Vulkan and does not require
`llama-cpp-turboquant`.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/Documents/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- If you already built `~/Documents/GitHub/llama.cpp-muse` or `~/Documents/GitHub/llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models ([7900-XTX-Bonsai-2-27B.md](7900-XTX-Bonsai-2-27B.md)), which need ROCm HIP kernels (`gfx1100`). Keep this build in its own directory (`~/Documents/GitHub/llama.cpp-prism`). Requires `prism-b10658` or newer and `hipcc`.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx1100"
cmake --build build --config Release -j"$(nproc)" --target llama-server
```

Verify before loading Bonsai 2 weights:

```bash
cd ~/Documents/GitHub/llama.cpp-prism/build/bin
./llama-server --version
./llama-server --help | grep -E 'PTQ1|PQ2' || true
./llama-server --list-devices
```

Prebuilt alternative: [PrismML Ubuntu x64 ROCm 7.2](https://github.com/PrismML-Eng/llama.cpp/releases/latest) (`llama-prism-*-bin-ubuntu-rocm-7.2-x64.tar.gz`, match your installed ROCm major version).

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `AMD-7900-XTX/` uses `q8_0` / `q8_0` KV
cache and runs on upstream `master` with Vulkan. Older `Qwen3.6` guides ran from
`~/Documents/GitHub/llama-cpp-turboquant` (`-DGGML_VULKAN=ON`); build it only if you explicitly
want optional `turbo*` KV cache types.

## Verify Before Running Any Guide

```bash
# 1. Confirm GPU idle state and free port
rocm-smi || amd-smi || true
ss -ltn | grep ':8080' || true

# 2. Confirm Vulkan device index (pass --device if RX 7900 XTX is not first)
cd ~/Documents/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared AMD RX 7900 XTX Vulkan and HIP setup guide)

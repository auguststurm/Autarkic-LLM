# NVIDIA Jetson Orin Nano Super (8 GB Unified) - Machine Setup and Engine Build

One-time setup and engine build instructions for `Jetson-Orin-Nano-Super/`. Every model guide
in this directory links here instead of repeating JetPack or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA Jetson Orin Nano Super (Ampere `sm_87`, ARM64 `aarch64`) |
| **Memory** | 8 GB unified LPDDR5 (~7.3 GiB usable shared between CPU, OS, and GPU) |
| **OS and Backend** | JetPack Linux / CUDA `sm_87` |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Enable MAXN SUPER; keep default `mmap` (omit `--load-mode none`); drop `--ctx-size` on OOM, never bare `--fit on` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Power mode:** Switch to **MAXN SUPER** before benchmarking or serving:
  ```bash
  sudo nvpmodel -m 2 && sudo jetson_clocks
  ```
- **Memory and swap:** Check `free -h` before launching. Enable `zram` if swap is `0`, and monitor memory and thermals live with `jtop`.
- **Keep default `mmap`:** Do **not** pass `--load-mode none` on this 8 GB unified-memory board so JetPack can page weight files safely.
- **No bare `--fit on` for Pi:** If you hit OOM, lower `--ctx-size` (and match Pi `contextWindow`) rather than relying on bare `--fit on`.

## Upstream Master

Primary engine for all new and modern guides. Every primary server command in
`Jetson-Orin-Nano-Super/` uses `q8_0` / `q8_0` KV cache and runs natively on upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`).

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="87" \
  -DGGML_CUDA_F16=ON \
  -DLLAMA_CURL=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/Documents/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="87" \
  -DGGML_CUDA_F16=ON \
  -DLLAMA_CURL=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `"87"` targets Jetson Orin Ampere (`sm_87`). `-DGGML_CUDA_FA_ALL_QUANTS=ON` lengthens compile time on Orin but covers quantized KV + Flash Attention.
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary command in `Jetson-Orin-Nano-Super/` uses `q8_0` / `q8_0`
KV and runs on upstream `master`. Existing guides were originally built in
`~/Documents/GitHub/llama-cpp-turboquant` (`feature/turboquant-kv-cache`); build that fork with
the exact same `sm_87` flags above only if you explicitly test optional `--cache-type-v turbo4`
fallbacks.

## Verify Before Running Any Guide

```bash
# 1. Confirm MAXN SUPER, memory, and free port
free -h
ss -ltn | grep ':8080' || true

# 2. Confirm binary version and Orin CUDA detection
cd ~/Documents/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared Jetson Orin Nano Super JetPack setup and build guide)

# Apple M1 Ultra Mac Studio (64 GB Unified) - Machine Setup and Engine Build

One-time setup and engine build instructions for `M1-Ultra-Studio-64GB/`. Every model guide in
this directory links here instead of repeating macOS Metal or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | Apple M1 Ultra Mac Studio (48-core or 64-core GPU, **800 GB/s** unified memory bandwidth) |
| **Memory** | 64 GB unified memory (~48 GiB default macOS Metal wired ceiling) |
| **OS and Backend** | macOS / Apple Metal (`-DGGML_METAL=ON`) |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Reserve 12 to 16 GiB for macOS and WindowServer; keep default `mmap`; never raise wired limits blindly |

Shared macOS prerequisites (Xcode Command Line Tools, Homebrew `cmake`, `hf` CLI): [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Xcode CLT and tools:** Install Xcode Command Line Tools (`xcode-select --install`), `cmake`, and `git`. Guides with video input (such as Muse Glimmer 1.5) also need `ffmpeg` (`brew install ffmpeg`).
- **Unified memory and display safety:** Keep total `llama-server` footprint at or below **48 GiB** so macOS, WindowServer, browser, and IDE retain **12 to 16 GiB** free. Overfilling wired Metal memory causes display corruption or freezes.
- **Do not raise `iogpu.wired_limit_mb` blindly:** Keep default macOS wired limits and watch Activity Monitor Memory Pressure or `vm_stat`.
- **Keep default `mmap`:** Never pass `--load-mode none` or any CUDA flag on Apple Metal.

## Upstream Master

Primary engine for all standard GGUF guides in `M1-Ultra-Studio-64GB/` (Muse Glimmer 1.5,
Qwen4-35B-A3B, NemoChonk Nano, Inkling 2 Mini). Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively on Apple Metal and does not require `llama-cpp-turboquant`.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/Documents/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server llama-bench
```

**Build notes:**
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- If you already built `~/Documents/GitHub/llama.cpp-muse`, `llama.cpp-nemochonk`, or `llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models ([M1-Ultra-Studio-Bonsai-2-27B.md](M1-Ultra-Studio-Bonsai-2-27B.md)). Keep it in its own directory (`~/Documents/GitHub/llama.cpp-prism`). Requires `prism-b10658` or newer.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server
```

Verify before loading Bonsai 2 weights:

```bash
uname -m
cd ~/Documents/GitHub/llama.cpp-prism/build/bin
./llama-server --version
./llama-server --help | grep -E 'PTQ1|PQ2' || true
```

Prebuilt alternative: [PrismML macOS Apple Silicon](https://github.com/PrismML-Eng/llama.cpp/releases/latest) (`llama-prism-*-bin-macos-arm64.tar.gz`). Prefer source if the archive lags `prism`.

## Verify Before Running Any Guide

```bash
# 1. Check macOS memory pressure and free port
vm_stat | head -10
lsof -iTCP:8080 -sTCP:LISTEN || true

# 2. Confirm binary version and Apple Metal GPU detection
cd ~/Documents/GitHub/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared M1 Ultra Mac Studio 64 GB Metal setup and build guide)

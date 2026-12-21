# Apple M4 Mac Mini (16 GB Unified) - Machine Setup and Engine Build

One-time setup and engine build instructions for `M4-Mac-Mini-16GB/`. Every model guide in this
directory links here instead of repeating macOS Metal or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | Apple M4 Mac Mini (Apple Silicon Metal) |
| **Memory** | 16 GB unified memory (~10 to 12 GiB safe working ceiling) |
| **OS and Backend** | macOS / Apple Metal (`-DGGML_METAL=ON`) |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Reserve 4 to 6 GiB for macOS and WindowServer; keep default `mmap`; never raise wired limits blindly |

Shared macOS prerequisites (Xcode Command Line Tools, Homebrew `cmake`, `hf` CLI): [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Xcode CLT and tools:** Install Xcode Command Line Tools (`xcode-select --install`), `cmake`, and `git`.
- **Strict 16 GB unified memory safety:** Overfilling Metal wired buffers on a 16 GB Mac causes severe display corruption (such as fuchsia screen artifacts) or freezes. Close heavy apps and reserve **4 to 6 GiB** for macOS and WindowServer.
- **Do not raise `iogpu.wired_limit_mb` blindly:** Keep default macOS wired limits and watch Activity Monitor Memory Pressure before changing `--ctx-size` or quant size.
- **Keep default `mmap`:** Never pass `--load-mode none` or any CUDA flag on Apple Metal.

## Upstream Master

Primary engine for all new and modern guides (including [M4-Mac-Mini-Gemma-4-E2B.md](M4-Mac-Mini-Gemma-4-E2B.md)
on `q8_0` / `q8_0` KV). Upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
(`master`) runs `q8_0` / `q8_0` KV cache natively on Apple Metal and does not require
`llama-cpp-turboquant`.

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

## Legacy TurboQuant Fork

Required only for [M4-Mac-Mini-Qwen3.6.md](M4-Mac-Mini-Qwen3.6.md) while that experimental
guide passes `--cache-type-v turbo*`. Use a tip containing the Metal `turbo4` `rnorm` fix
(`b01afefed` / PR `#200` or later).

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone -b feature/turboquant-kv-cache https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server
mkdir -p build/bin/kv-cache
./build/bin/llama-server --help | grep -A2 cache-type-v
```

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

**Last Updated:** 2026-12-20 (extracted shared M4 Mac Mini 16 GB Metal setup and build guide)

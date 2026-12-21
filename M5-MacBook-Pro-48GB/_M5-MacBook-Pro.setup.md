# Apple M5 MacBook Pro (48 GB Unified) - Machine Setup and Engine Build

One-time setup and engine build instructions for `M5-MacBook-Pro-48GB/`. Every model guide in
this directory links here instead of repeating macOS Metal or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | Apple M5 MacBook Pro (Apple Silicon Metal + M5 Neural Accelerators) |
| **Memory** | 48 GB unified memory (~36 GiB default macOS Metal wired ceiling) |
| **OS and Backend** | macOS / Apple Metal (`-DGGML_METAL=ON`) |
| **Default Weights Directory** | `~/Documents/AIML/models` |
| **Default Engine Directory** | `~/Documents/GitHub/` |
| **Safety Rule** | Reserve 10 to 12 GiB for macOS and WindowServer; keep default `mmap`; never raise wired limits blindly |

Shared macOS prerequisites (Xcode Command Line Tools, Homebrew `cmake`, `hf` CLI): [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Xcode CLT and tools:** Install Xcode Command Line Tools (`xcode-select --install`), `cmake`, and `git`. Guides with video input (such as Muse Glimmer 1.5) also need `ffmpeg` (`brew install ffmpeg`).
- **Unified memory and display safety:** Unified memory shares RAM between macOS, WindowServer (display), apps, and Metal GPU buffers. Pushing past the ~36 GiB default wired ceiling causes severe display corruption (such as fuchsia screen artifacts) or freezes. Check Activity Monitor Memory Pressure or `vm_stat` before raising context.
- **Do not raise `iogpu.wired_limit_mb` blindly:** Keep macOS default wired limits and leave **10 to 12 GiB** free for macOS, browser, and IDE.
- **Keep default `mmap`:** Never pass `--load-mode none` or any CUDA flag on Apple Metal.
- **M5 Neural Accelerator escape hatch:** If an experimental Metal tensor kernel shows glitches or slowdowns on M5, relaunch with `GGML_METAL_TENSOR_DISABLE=1` to fall back to standard Metal compute shaders.

## Upstream Master

Primary engine for all new and modern guides (Muse Glimmer 1.5, Qwen4-35B-A3B, Inkling 2 Mini,
Qwen3.6, and Qwen3.8 on `q8_0` / `q8_0` KV). Upstream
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
- If you already built `~/Documents/GitHub/llama.cpp-muse` or `~/Documents/GitHub/llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `M5-MacBook-Pro-48GB/` uses `q8_0` /
`q8_0` KV cache and runs natively on upstream `master`. Older `Qwen3.6` and `Qwen3.8` guides
built [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
(`feature/turboquant-kv-cache`, tip `b01afefed` / PR `#200`+ for Metal `turbo4` `rnorm`); build
it only if you explicitly test optional `turbo*` V fallbacks.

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

**Last Updated:** 2026-12-20 (extracted shared M5 MacBook Pro 48 GB Metal setup and build guide)

# <Hardware Name> (<Memory>) - Machine Setup and Engine Build

One-time setup and engine build instructions for `<Hardware-Dir>/`. Every model guide in this
directory links here instead of repeating OS setup or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | `<GPU or chip model, core count, memory bandwidth>` |
| **Memory** | `<VRAM or unified RAM, usable pool>` |
| **OS and Backend** | `<OS> / <CUDA sm_XX | Metal | Vulkan | HIP>` |
| **Default Weights Directory** | `<weights path>` (respect secondary drives via `--local-dir`) |
| **Default Engine Directory** | `<engine path>` |
| **Safety Rule** | `<primary memory, thermal, or display headroom guardrail>` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- State exact driver, toolkit, compiler, or OS version minimums.
- State single-GPU desktop headroom or multi-GPU isolation rules from
  `.aug/architectures/platform-safety.md`.
- State storage path rules (for example: ext4 only on WSL2, secondary NVMe for multi-GPU hosts).
- Add `#power-limit` here when a card requires a persistent watt cap or thermal unit.
- For dual-OS hardware directories, split into `## Windows WSL2` (`#windows-wsl2`) and
  `## Ubuntu Linux` (`#ubuntu-linux`).

## Upstream Master

Primary engine for all new and modern guides. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Flash Attention and does not require `llama-cpp-turboquant`.

```bash
cd <engine-parent-dir>
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  <exact-backend-flags-for-this-hardware-only>
cmake --build build --config Release -j<cores-cmd> --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd <engine-parent-dir>/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  <exact-backend-flags-for-this-hardware-only>
cmake --build build --config Release -j<cores-cmd> --target llama-server llama-bench
```

<!-- Optional section: include ONLY if this directory has a Ternary Bonsai 2 guide -->
## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models (`Bonsai 2`). Keep it in a separate
directory (`llama.cpp-prism`) so upstream `master` stays untouched.

```bash
cd <engine-parent-dir>
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  <exact-prism-backend-flags>
cmake --build build --config Release -j<cores-cmd> --target llama-server
```

<!-- Optional section: include ONLY if an existing guide in this directory uses turbo2/3/4 KV -->
## Legacy TurboQuant Fork

Optional legacy fork. Upstream `master` handles `q8_0` / `q8_0` KV natively. Build
[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
(`feature/turboquant-kv-cache`) only if an existing guide in this directory explicitly passes
`--cache-type-v turbo2`, `turbo3`, or `turbo4`.

## Verify Before Running Any Guide

```bash
# Confirm binary version and detected accelerator
cd <engine-parent-dir>/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

Run the platform idle and free-port check before launching any model server.

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** YYYY-MM-DD (machine setup template)

# Windows RTX 3090 (24 GB, WSL2) - Machine Setup and Engine Build

One-time setup and engine build instructions for `Win-RTX3090-24GB/`. Every model guide in this
directory links here instead of repeating WSL2, CUDA, or CMake commands.

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA GeForce RTX 3090 (Ampere GA102, 936 GB/s, 350 W TDP) |
| **Memory** | 24 GB GDDR6X (24,576 MiB / 24.0 GiB total) |
| **OS and Backend** | Windows 11 + WSL2 Ubuntu / CUDA `sm_86` |
| **Default Weights Directory** | `~/AIML/models` (native WSL2 ext4, never `/mnt/c/`) |
| **Default Engine Directory** | `~/GitHub/` (native WSL2 ext4) |
| **Safety Rule** | Leave 3.0 to 4.0 GiB VRAM free for Windows desktop; omit `GGML_CUDA_FA_ALL_QUANTS` on `sm_86` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Windows driver and WSL2:** Install WSL2 Ubuntu (`wsl --install` in Admin PowerShell), reboot, and keep the Windows NVIDIA driver current (driver branch R595 / 595.45+ for CUDA 13.2).
- **Never install Linux GPU drivers inside WSL2:** Do **not** install `cuda`, `cuda-drivers`, `nvidia-driver-*`, or `nvidia-cuda-toolkit` inside WSL2 Ubuntu. Those packages overwrite WSL's `libcuda` stub. Install only the `cuda-toolkit-*` package from NVIDIA's `wsl-ubuntu` repository.
- **Native ext4 storage only:** Store models and git clones under `~/` (ext4). Loading a GGUF from `/mnt/c/...` (NTFS over 9P) is slow and can segfault on `mmap`.
- **WSL2 host RAM cap:** Check `free -h` inside WSL2 before loading hybrid CPU/GPU models. Raise `memory=` in `%UserProfile%\.wslconfig` if WSL2 defaults to half of Windows RAM.
- **No silent PCIe spill (WDDM):** In **NVIDIA Control Panel -> Manage 3D Settings -> CUDA - Sysmem Fallback Policy**, select **Prefer No Sysmem Fallback** so VRAM pressure never silently spills across PCIe.
- **Desktop VRAM headroom:** Reserve at least **3.0 to 4.0 GiB** of VRAM for Windows DWM, displays, browser, and IDE.

Install build tools, Hugging Face CLI, and the WSL2 CUDA toolkit once inside Ubuntu:

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl ninja-build \
  python3-full python3-pip python3-pip-whl python3-venv python3-dev

python3 -m venv ~/.hf-cli
~/.hf-cli/bin/python -m pip install -U pip huggingface_hub
mkdir -p ~/.local/bin
ln -sf ~/.hf-cli/bin/hf ~/.local/bin/hf
export PATH="$HOME/.local/bin:$PATH"
hf --help
```

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-13-2
line='export PATH=/usr/local/cuda-13.2/bin${PATH:+:${PATH}}'
grep -qxF "$line" ~/.bashrc || echo "$line" >> ~/.bashrc
export PATH=/usr/local/cuda-13.2/bin${PATH:+:${PATH}}
nvcc --version
nvidia-smi
```

## Upstream Master

Primary engine for all new and modern guides. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Flash Attention and does not require `llama-cpp-turboquant`.

Do **not** pass `-DGGML_CUDA_FA_ALL_QUANTS=ON` on Ampere `sm_86` (it triggers `ptxas` build
failures; `q8_0` / `q8_0` Flash Attention is already built in by default).

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place:

```bash
cd ~/GitHub/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- `"86"` targets Ampere GA102 (RTX 3090). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- If you already built `~/GitHub/llama.cpp-qwen4`, `~/GitHub/llama.cpp-muse`, or `~/GitHub/llama.cpp-inkling`, reuse that checkout and pull instead of cloning duplicates.

## Prism Fork

Required only for `PTQ1_0` and `PQ2_0` ternary models ([Windows-RTX3090-Bonsai-2-27B.md](Windows-RTX3090-Bonsai-2-27B.md)). Keep it in its own directory (`~/GitHub/llama.cpp-prism`). Requires `prism-b10658` or newer.

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git llama.cpp-prism
cd llama.cpp-prism
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server
```

Verify before loading Bonsai 2 weights:

```bash
cd ~/GitHub/llama.cpp-prism/build/bin
./llama-server --version
./llama-server --help | grep -E 'PTQ1|PQ2' || true
```

Prebuilt alternative: [PrismML CUDA 12.8 Linux x64](https://github.com/PrismML-Eng/llama.cpp/releases/latest) (`llama-prism-*-bin-linux-cuda-12.8-x64.tar.gz`). Source build with `"86"` is more reliable.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `Win-RTX3090-24GB/` uses `q8_0` / `q8_0`
KV cache and runs on upstream `master`. The older `Windows-RTX3090-LFM2.5-2.6B.md` guide used
`~/GitHub/llama-cpp-turboquant` (`feature/turboquant-kv-cache`); build it only if you
explicitly want optional `turbo*` KV cache types.

## Verify Before Running Any Guide

```bash
# 1. Confirm GPU VRAM baseline and WSL2 host RAM
nvidia-smi
free -h

# 2. Confirm binary links WSL libcuda and detects RTX 3090
cd ~/GitHub/llama.cpp/build/bin
ldd ./llama-server | grep -E 'cudart|libcuda'
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared Windows RTX 3090 WSL2 setup and build guide)

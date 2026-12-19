# Platform Safety Map

On-demand hardware safety rules per backend and operating system. Load only the section that
matches the target machine. Never copy compile flags or memory flags across backends.

## Single-GPU Desktop Default (Applies Everywhere Unless Headless)

- Assume the target GPU also drives the user's displays, OS compositor, browser, and IDE
  unless the user explicitly confirms a dedicated secondary compute GPU.
- Measure baseline idle usage with the user's normal desktop apps open before sizing context.
- Primary presets must leave real headroom: at least 3.0 to 4.0 GiB free VRAM on 24 GB
  single-GPU desktops (2.5 GiB minimum on 16 GB), 4 to 6 GiB on 16 to 24 GB Apple Silicon
  (8 to 12 GiB on 32 to 64 GB), and 6 to 8 GiB free host RAM for OS and apps.
- If a model cannot fit safely without crippling quantization or starving the display, refuse
  to recommend a fragile preset and suggest a smaller model that runs cleanly.

## Apple Silicon (Metal / macOS)

- Unified memory shares RAM between macOS, WindowServer (display), apps, and Metal GPU buffers.
- Keep generous OS and display headroom: reserve at least 4 to 6 GiB on 16 to 24 GB Macs, and
  at least 8 to 12 GiB on 32 to 64 GB Macs.
- Do not push unified memory near macOS wired GPU limits (`iogpu.wired_limit_mb`). Overfilling
  Metal buffers causes severe display corruption (such as fuchsia screen artifacts) or freezes.
- Never instruct a user to raise `sysctl iogpu.wired_limit_mb` blindly without an explicit
  stability warning and a safe fallback preset.
- Keep default `mmap`. Never pass CUDA flags (`--load-mode none`, `GGML_CUDA_*`,
  `CMAKE_CUDA_ARCHITECTURES`).
- Check memory pressure via Activity Monitor or `vm_stat` before raising `--ctx-size` or quant.

## Windows WSL2 (CUDA)

- WSL2 caps Linux RAM via `%UserProfile%\.wslconfig`. Check `free -h` inside WSL2 before
  sizing models or hybrid CPU offloads.
- Store model weights and engine checkouts on native Linux ext4 (for example `~/AIML/models`
  and `~/GitHub/` or a mounted ext4 NVMe). Avoid `/mnt/c/` (NTFS over 9P is drastically
  slower during model loads).
- Pin exact CUDA architecture per card (`86-real` for RTX 3090 without `FA_ALL_QUANTS`, `89`
  for RTX 4090, `120` for RTX 50-series).
- Leave at least 3.0 to 4.0 GiB VRAM free on 24 GB single-GPU Windows desktops (2.5 GiB minimum
  on 16 GB cards) so dual monitors, browsers, and IDEs never push CUDA into slow Shared GPU
  Memory.

## NVIDIA CUDA (Linux and Multi-GPU)

- Pin `CMAKE_CUDA_ARCHITECTURES` to the exact GPU generation (`86` Ampere, `87` Jetson Orin,
  `89` Ada, `120` Blackwell desktop/workstation, `121` DGX Spark GB10).
- On multi-GPU hosts, always pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none` for
  single-card servers. Never run blanket `pkill` against inference servers (for example
  `pkill llama-server`).
- Check `nvidia-smi` for active processes, power caps, and temperatures before running any
  benchmark. Stop and ask the approver if a GPU is occupied.
- Single-GPU Linux desktop boxes (such as 16 GB cards driving GNOME and VS Code) need at least
  2.0 to 2.5 GiB VRAM free.

## AMD GPUs (Vulkan and HIP / ROCm)

- Treat Vulkan (`-DGGML_VULKAN=ON`) and HIP (`-DGGML_HIP=ON`) as separate builds. Never mix
  CUDA flags onto either build.
- Pin exact `AMDGPU_TARGETS` for HIP builds (for example `gfx1100` on RX 7900 XTX).
- Use Vulkan for standard `llama.cpp` models when that machine's guides use Vulkan; use HIP
  when an engine fork requires HIP kernels (such as PrismML Ternary Bonsai 2).
- Check GPU idle state and VRAM with `rocm-smi` (or `amd-smi`) before testing.

## Edge and ARM64 (Jetson Orin / DGX Spark)

- Jetson Orin Nano Super (8 GB unified): keep default `mmap`, compile for `sm_87`, and size
  context conservatively so JetPack OS services stay responsive. Monitor with `jtop`.
- DGX Spark (128 GB unified, ARM64 GB10): build directly on the Spark with
  `CMAKE_CUDA_ARCHITECTURES="121"`. Do not reuse x86_64 or `sm_120` binaries.

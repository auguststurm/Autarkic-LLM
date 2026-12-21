# RTX PRO 5000 Blackwell (48 GB) - Machine Setup and Engine Build

One-time setup, 270 W blower power cap, and engine build instructions for `RTX-PRO-5000-48GB/`.
Every model guide in this directory links here instead of repeating CUDA, power-cap, or CMake
commands.

| Spec | Value |
| --- | --- |
| **Hardware** | NVIDIA RTX PRO 5000 Blackwell (dual-slot blower, 300 W TDP) |
| **Memory** | 48 GB GDDR7 (48,935 MiB / 47.79 GiB usable) |
| **OS and Backend** | Ubuntu Linux / CUDA `sm_120` (CMake rewrites `120` to `120a`) |
| **Power Cap** | **270 W** persistent systemd unit (VBIOS legal window: 250 to 300 W) |
| **Default Weights Directory** | `/data/AIML/models` (dedicated NVMe via `--local-dir`) |
| **Default Engine Directory** | `/data/AIML/` (legacy checkouts live in `~/Documents/GitHub/`) |
| **Safety Rule** | Pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none`; always pass `-i <pci-bus-id>` to `nvidia-smi -pl` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Prerequisites and Safety Rules

- **Driver and CUDA Toolkit:** Use NVIDIA Open Kernel Modules (driver `570+`; verified on `595.99.02` and `595.112.07`) and CUDA Toolkit `12.8+` (verified on CUDA `13.5`).
- **Multi-GPU isolation:** Always pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none` so other GPUs in the chassis stay untouched. Never run blanket `pkill llama-server`.
- **Shared Blackwell binary:** On a multi-GPU Blackwell host (such as Forge alongside RTX PRO 6000 cards), both cards use compute capability `sm_120` (`120a`) and share the exact same compiled `llama-server` binary.
- **Video input (optional):** Guides with video support (such as Muse Glimmer 1.5) require `ffmpeg` and `ffprobe` on `PATH` (`sudo apt install -y ffmpeg`).

## Power Limit

The RTX PRO 5000 Blackwell is a dual-slot 300 W blower (VBIOS legal range: **250 to 300 W**).
Cap the card at **270 W** with persistence mode enabled so long agentic decodes run cooler and
quieter without losing decode speed.

Always pass `-i <pci-bus-id>` (replace `00000000:21:00.0` with your card's PCI bus ID from
`nvidia-smi`). A bare `nvidia-smi -pl` writes every GPU in the system.

Check your card's PCI bus ID, power window, and temperature sensors first:

```bash
nvidia-smi --query-gpu=index,name,pci.bus_id,power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit --format=csv
nvidia-smi -i 00000000:21:00.0 -q -d TEMPERATURE
```

Apply 270 W immediately (temporary until reboot):

```bash
sudo nvidia-smi -i 00000000:21:00.0 -pm 1
sudo nvidia-smi -i 00000000:21:00.0 -pl 270
```

Make the 270 W cap persistent across reboots (`nvidia-persistenced.service` on Ubuntu defaults to
`--no-persistence-mode` and does not restore `-pl`). Create
`/etc/systemd/system/nvidia-rtx-pro-5000-power.service` (substitute your PCI bus ID):

```ini
[Unit]
Description=Cap RTX PRO 5000 power limit
After=nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -i 00000000:21:00.0 -pm 1
ExecStart=/usr/bin/nvidia-smi -i 00000000:21:00.0 -pl 270
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

Enable and verify the unit:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-rtx-pro-5000-power.service
systemctl is-enabled nvidia-rtx-pro-5000-power.service
nvidia-smi -i 00000000:21:00.0 --query-gpu=persistence_mode,power.limit --format=csv
```

Expect `enabled` and `Enabled, 270.00 W`. After a reboot, confirm with `journalctl -b -u nvidia-rtx-pro-5000-power.service`.

Monitor thermals and throttle reasons during a decode run (use `clocks_throttle_reasons.active`
if an older driver rejects `clocks_event_reasons.active`):

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,persistence_mode,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

**PCIe drop diagnostic (`Xid 79`):** If `nvidia-smi` prints
`Unable to determine the device handle for GPU1: 0000:21:00.0`, the card dropped off the PCIe
bus. Check `journalctl -k -b | grep -E 'NVRM: Xid|fallen off the bus'`. That state requires a
full power cycle to clear; a watt cap alone does not recover it.

## Upstream Master

Primary engine for all new and modern guides. Upstream
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`) runs `q8_0` / `q8_0` KV
cache natively with Blackwell `sm_120a` Flash Attention and does not require
`llama-cpp-turboquant`.

Skip this build if you already compiled a `sm_120` upstream `master` binary on the same machine
(for example from [../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#upstream-master)).

```bash
cd /data/AIML
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Update an existing checkout in place (do not delete `build/` while a server runs from that tree):

```bash
cd /data/AIML/llama.cpp
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

**Build notes:**
- CMake rewrites `"120"` to `120a` (`Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`). `no kernel image` means the `120a` rewrite did not happen; confirm `nvcc --version` is `12.8+`.
- `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`.
- **Existing workstation checkouts:** Newer guides in this directory reuse `/data/AIML/llama.cpp-muse`, and the tested Inkling 2 Mini guide uses `~/Documents/GitHub/llama.cpp-inkling` (`b12843` / `918fe468d`). Keep any existing working checkout or point your `cd` path at one shared `/data/AIML/llama.cpp` checkout.

## Legacy TurboQuant Fork

Optional legacy fork. Every primary server command in `RTX-PRO-5000-48GB/` uses `q8_0` / `q8_0` KV cache and runs on
upstream `master`. The older `RTX-PRO-5000-Qwen3.8.md` guide ran from
`~/Documents/GitHub/llama-cpp-turboquant`. Build that fork only if you explicitly test legacy
`turbo*` KV types; see [../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#legacy-turboquant-fork](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#legacy-turboquant-fork).

## Verify Before Running Any Guide

```bash
# 1. Confirm target GPU is idle and capped at 270 W
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.used,memory.total,temperature.gpu,power.limit --format=csv

# 2. Confirm target port is free
ss -ltn | grep -E ':808[0-9]|:809[0-9]' || true

# 3. Confirm CUDA devices visible to llama-server
cd /data/AIML/llama.cpp/build/bin
./llama-server --version
./llama-server --list-devices
```

## See Also

- Shared Blackwell build notes: [../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md)
- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared RTX PRO 5000 setup, 270 W power cap, and build guide)

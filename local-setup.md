# local-setup.md

Common setup steps for all platforms in **Autarkic-LLM**. Each hardware directory starts with a
pinned **`_<Hardware>.setup.md`** file (machine specs, safety guardrails, and exact upstream
`ggml-org/llama.cpp` `master` build commands), followed by lean per-model guides (`hf download`,
`llama-server`, Confirm, Pi JSON). This file holds shared OS prerequisites, legacy fork notes,
the model catalog, and the **GGUF naming decoder** — setup and model guides link here instead
of repeating it.

**Paths:** Linux/macOS/Jetson `~/Documents/AIML/models` + `~/Documents/GitHub/`. **Dual RTX 6000**, **RTX PRO 5000**, and **Forge Trinity**: `/data/AIML/models` + `/data/AIML/` (legacy checkouts in `~/Documents/GitHub/`). Windows **WSL2**: `~/AIML` + `~/GitHub`. Any path works if `--model` and `--local-dir` match.

## 1. Prerequisites

### Linux (Ubuntu 24.04+ recommended)

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl python3 python3-pip python3-venv ninja-build

# For CUDA (DGX Spark, RTX cards)
# Install CUDA Toolkit from NVIDIA (JetPack for Jetson)
```

### macOS (Apple Silicon)

```bash
xcode-select --install
brew install cmake git python@3.11
```

### Windows (WSL2 recommended for best results)

Use **WSL2** with Ubuntu. Native Windows builds are possible but less stable for CUDA. Paths in the Windows guides are **`~/AIML`** and **`~/GitHub`** (not `~/Documents/...`).

**Driver on Windows, toolkit in Ubuntu.** After `wsl --install` and a current Game Ready / Studio driver:

- In WSL: `build-essential cmake git curl python3-full python3-pip python3-venv python3-dev ninja-build`. Do not `pip install` into system Python (PEP 668). HF CLI is **`hf`** from a venv (`~/.hf-cli`); wipe that venv if it was created before `python3-venv` worked (`No module named pip`).
- CUDA: install **only** `cuda-toolkit-XX-Y` from NVIDIA’s **wsl-ubuntu** repo (`cuda-keyring`). Do **not** `apt install cuda`, `cuda-drivers`, or `nvidia-driver-*` — those pull a Linux NVIDIA driver and break the Windows↔WSL `libcuda` stub. Set `PATH` to `/usr/local/cuda/bin` and `LD_LIBRARY_PATH` to `/usr/local/cuda/lib64:/usr/lib/wsl/lib`.
- Keep GGUFs and builds on the WSL filesystem (`~/`), not `/mnt/c`.
- **RTX 3090 (sm_86) is not the 4090 cmake.** Do not pass `FA_ALL_QUANTS`. That switch compiles every KV pair, including the head-dim 512 vec kernel `ptxas` rejects (`0x10100` vs `0xc000` static shared). LFM2.5 head dim is 64. Pin: [Windows-RTX3090-LFM2.5-2.6B.md](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) (`FA=ON`, `86-real`, `F16`, `NO_VMM`, graphs off, q8/q8).

## 2. Clone & Build llama.cpp-turboquant

```bash
cd ~/Documents/GitHub

git clone --depth 1 --branch feature/turboquant-kv-cache \
  https://github.com/TheTom/llama-cpp-turboquant.git llama-cpp-turboquant

cd llama-cpp-turboquant

# Clean previous build (recommended when updating)
rm -rf build

mkdir build && cd build
```

**Platform-specific CMake commands** (see hardware-specific guides for exact flags):

**Linux / CUDA:**

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build . --config Release -j$(nproc)
```

> **CUDA architectures (optional but recommended).** These numbers are GPU **compute capability** (`sm_XX`), not the CUDA toolkit version. Omit `-DCMAKE_CUDA_ARCHITECTURES` to autodetect on the build machine. Set it explicitly when cross-compiling or sharing binaries:
>
> | GPU | `-DCMAKE_CUDA_ARCHITECTURES` |
> | --- | --- |
> | RTX 3090 (Ampere) | `"86-real"` (not `"86"` — see [3090 LFM](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md); skip `FA_ALL_QUANTS`) |
> | Jetson Orin Nano | `"87"` |
> | RTX 4090 (Ada) | `"89"` |
> | RTX 6000 Pro Max-Q, RTX PRO 5000 (Blackwell) | `"120"` |
> | DGX Spark GB10 | `"121"` |

**Linux / Vulkan (AMD RDNA3):**

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build . --config Release -j$(nproc)
```

> Vulkan is the recommended backend on AMD Radeon GPUs (e.g. RX 7900 XTX) **for turboquant / Qwen**. Do not build with `-DGGML_CUDA=ON` unless you also have an NVIDIA GPU. **Ternary Bonsai 2 is HIP / ROCm** (`-DGGML_HIP=ON`, `gfx1100`) on that card — current Vulkan `PQ2_0` falls back to CPU. Guide: [7900-XTX-Bonsai-2-27B.md](AMD-7900-XTX/7900-XTX-Bonsai-2-27B.md).

**macOS (Metal):**

> **Metal turbo4 `rnorm`:** on current TheTom tip (**`b01afefed` / PR #200 content or later**), no manual Metal shader edit is required — Apple hardware guides assume this. If you are on an older fork commit and `llama-server` crashes at startup with `no member named 'rnorm'`, either `git pull` to tip or delete the two zero-writes to `rnorm` in `ggml/src/ggml-metal/ggml-metal.metal` (`dst.rnorm = half(0.0f);` and `blk.rnorm = half(0.0f);…`). Details: [PR #200](https://github.com/TheTom/llama-cpp-turboquant/pull/200).

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build . --config Release -j$(sysctl -n hw.logicalcpu)
```

## 3. Model Download (GGUF)

### Model catalog (Hugging Face)

Most configs use [Unsloth](https://huggingface.co/unsloth) GGUF builds (Dynamic / "UD" quants) so they run on [llama.cpp](https://github.com/ggml-org/llama.cpp) / [llama-cpp-turboquant](llama-cpp-turboquant.md). Exceptions (official vendor GGUFs, not Unsloth): **LFM2.5-2.6B** (Liquid AI) and **MiniCPM5-2B** (OpenBMB). **Ternary Bonsai 2** GGUFs need the [PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp), not turboquant. Quant suffixes (`Q4`, `Q6`, `IQ2`, `_K_XL`, …) trade file size/memory for quality. **How to read those names and pick a level** is in [Understanding GGUF quants](#understanding-gguf-quants-why-so-many-files) below. Short defs: [Glossary](glossary.md) · [Unsloth Dynamic GGUFs](https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs).

| Model | Type | GGUF files & downloads | Original weights |
| --- | --- | --- | --- |
| **NemoChonk Nano 95B-A7B** | Hybrid SSM + indexed MQA + native `MXFP4` MoE VLM, 1M ctx (✅ RTX PRO 6000 + RTX PRO 5000 tested 2026-12; upstream llama.cpp **master** `055a5ff`+) | [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) · [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| **Qwen4-35B-A3B** | Hybrid MoE VLM (30 DeltaNet + 10 QSA + 20B PLE + MTP), 1M ctx (✅ RTX PRO 6000 + RTX PRO 5000 tested 2026-12-19; upstream llama.cpp **master** `055a5ff`+) | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [Collection](https://huggingface.co/collections/AtomicChat/qwen4-35b-a3b-uncensored) | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **Muse Glimmer 1.5 30B** | Dense VLM (image + video), 1M+ ctx (✅ RTX PRO 6000 tested 2026-12-18; upstream llama.cpp **master** `b13499`+) | [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) · [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) |
| **Muse Glimmer 30B (1.0)** | Dense VLM, 131K ctx (✅ RTX PRO 6000 + RTX PRO 5000 tested 2026-12-22 with Heretic + Apache 2.0 DFlash-2; upstream `master` `055a5ff`+) | [bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF](https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF) · [incoai DFlash-2](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) · [unsloth](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/tree/main) | [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) |
| **Ternary Bonsai 2 27B** | Ternary Qwen3.8-27B, 262K ctx (⚠️ Dual RTX untested; **PrismML fork**) | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| **Qwen3.8-27B** | Dense VLM, 262K ctx (✅ Dual RTX tested 2026-08-14) | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| **Inkling 2 Mini** | Looped MoE, 26.4B total / 5.4B per token, 1M train ctx. Quant and context are per machine (Q8 is not the 24 GB pin) | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Qwen3.6-27B | Dense, 262K ctx (field-tested paths) | [unsloth/Qwen3.6-27B-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/main) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) |
| Qwen3.6-35B-A3B | MoE (3B active); Dual RTX Localmaxing `small` (general) | [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [QwenLM/Qwen3.6](https://github.com/QwenLM/Qwen3.6) |
| Qwen3-Coder-30B-A3B | Coding MoE (3B active); Dual RTX Localmaxing `small` (code) | [unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/main) | [Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) |
| **Qwen3-Coder-Next** | Coding MoE 80B-A3B, 262K ctx (⚠️ Dual RTX untested; download **UD-Q6_K_XL** only) | [unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/tree/main) | [Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) |
| Gemma 4 E2B | Dense edge (PLE) (✅ Jetson Orin Nano Super tested) | [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) | [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B) |
| LFM2.5-2.6B | Hybrid edge (conv + 8 GQA), 128K train ctx (✅ Jetson tested; ⚠️ RTX 3090 / RTX 4090 WSL2 / DGX Spark untested @ 128k) | [LiquidAI/LFM2.5-2.6B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) | [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) |
| MiniCPM5-2B | Dense Llama edge, 128K train ctx, text-only (⚠️ Jetson Orin Nano Super untested) | [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/tree/main) | [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) |

Collections: [Muse Glimmer (Unsloth)](https://huggingface.co/collections/unsloth/muse-glimmer) · [Qwen3.8 (Unsloth)](https://huggingface.co/collections/unsloth/qwen38) · [Qwen3.6 (Unsloth)](https://huggingface.co/collections/unsloth/qwen36) · [Qwen3-Coder (Unsloth)](https://huggingface.co/collections/unsloth/qwen3-coder) · [Gemma 4 (Unsloth)](https://huggingface.co/collections/unsloth/gemma-4). MTP variants (e.g. `*-MTP-GGUF`) offer ~1.5–2× faster decode via multi-token prediction. Muse Glimmer’s analog is **DFlash** (`dflash-kquant.gguf`, `--spec-type draft-dflash`). **Default rule:** pick the largest / highest-quality quant that still leaves headroom for OS + KV at your pinned context — each [hardware guide](README.md#hardware-configurations-included) names the exact file.

**NemoChonk Nano 95B-A7B guides:** [RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) **✅ Tested** (2026-12-19, `055a5ff` at `/data/AIML/llama.cpp-muse`, `CUDA_VISIBLE_DEVICES=2`, port 8091) — native `MXFP4_MOE` (2 shards, 49.71 GiB) + BF16 Pixtral vision @ `4 × 1M` private `q8_0/q8_0` slots (81.1 GiB VRAM, 394.7 t/s wall agg), plus `8×512K` (561.7 t/s agg), `2×1M`, and `1×1M` `f16` KV (146.1 t/s); [RTX PRO 5000 (48 GB)](RTX-PRO-5000-48GB/RTX-PRO-5000-NemoChonk-Nano.md) **✅ Tested** (2026-12-20, same `055a5ff` binary, `CUDA_VISIBLE_DEVICES=1`, port 8094, 270 W cap) — native `MXFP4_MOE` + `--n-cpu-moe 12` + `--no-mmproj-offload` (0 MiB GPU vision, 1.09 s CPU image reply) @ `2 × 256K` (42.87 GiB VRAM, 146.7 t/s wall agg, 96–101 t/s solo, 59 °C), plus `4×256K` (178.2 t/s), `2×512K` (130.9 t/s), full `1×1M` solo (89.4 t/s), and `1×128K` max-speed solo (`-ncmoe 8`, 107.5 t/s); plus [DGX Spark 128 GB](DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) ⚠️ untested (`MXFP4_MOE` @ `2×1M`) and [M1 Ultra Studio](M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) / [M1 Max MacBook Pro](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md) ⚠️ untested (`IQ2_M` @ `1×128K`). Always pass `--chat-template-file .../mistralai-NemoChonk.jinja` and strictly `low`, `high`, or `max` for `--reasoning-effort`.

**Qwen4-35B-A3B guides:** [RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) **✅ Tested** (2026-12-19, `055a5ff` at `/data/AIML/llama.cpp-muse`, `CUDA_VISIBLE_DEVICES=2`, port 8088) — v6 `Q8_0` (2 shards, 59.99 GB) + `Repair-LoRA.gguf` + built-in `--spec-type draft-mtp --spec-draft-n-max 1` + BF16 vision + `--lazy-mode off` (keeps the 20.27 GiB PLE table in host RAM mmap, saving 20.3 GiB VRAM) @ `4 × 512K` private `q8_0/q8_0` slots (75.3 GiB VRAM, 399–434 t/s agg), plus `8×256K` (579.5 t/s agg), `2×1M`, `1×1M` solo (`n=2`, up to 247.6 t/s greedy / 229.5 t/s `temp=1.0`), and `AD-Q6_K` / `AD-Q5_K_M` alts; and [RTX PRO 5000 (48 GB)](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) **✅ Tested** (2026-12-19, same `055a5ff` binary, `CUDA_VISIBLE_DEVICES=1`, port 8090, 270 W cap) — v6 `AD-Q5_K_M` (2 shards, 43.65 GB) + `Repair-LoRA.gguf` + `MTP n=1` + BF16 vision + `--lazy-mode off` @ `4 × 192K` (41.9 GiB VRAM, 467.0 t/s agg), plus `4×128K` (446.2 t/s agg), `2×384K`, full `1×1M` solo (`n=2`, 211.0 t/s, 45.6 GiB), and `AD-Q6_K` / `Q8_0` alts; plus [Windows RTX 3090 (WSL2, 24 GB)](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) ⚠️ untested (`sm_86`, v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K`, with `1×128K`, `AD-IQ2_XS` `2×128K`, hybrid `AD-IQ4_XS` alts, Grok/Gemini tuning box, and anonymous no-HF-account downloads). Skip `GSQ-RCO` on 48–96 GB cards (downgraded `IQ4_XS` attention). Use `--reasoning-effort` (`off`/`low`/`high`/`xhigh`); never mix `enable_thinking: false` with `--reasoning-effort high`.

**Qwen3.8 guides** (knobs from each box’s tested 3.6 path, except RTX PRO 5000, which uses the Dual RTX sm_120 pin): [Dual RTX 6000](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) **✅ Tested** (2026-08-14, Pi) · [Dual RTX Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) one model per card (2×27B ✅, or 27B + Coder / 35B-A3B) · [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) ⚠️ untested · [RTX PRO 5000 Blackwell](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) ⚠️ untested (Forge GPU 1, RVN Q8 @ 262k q8/q8; blower power cap in that guide) · [M5 MacBook Pro](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) ⚠️ untested. Need a fresh turboquant build (`qwen35` arch).

**Inkling 2 Mini guides:** [RTX PRO 5000](RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md) ✅ Tested (2026-11-28, build 12843 / `918fe468d`, baked Uncensored `AD-Q6_K` + DSpark `n=5` @ **524288** / `4 × 131072` private slots, ubatch 512) and [one RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md) ✅ Tested (2026-11-28, build 12843 / `918fe468d`, baked Uncensored `AD-Q6_K` + DSpark `n=3` @ **2097152** / `4 × 524288` private slots, ubatch 512). Looped MoE, arch `inkling2_loop`, native **1M**. Workstation only: one tree at `~/Documents/GitHub/llama.cpp-inkling`, `CMAKE_CUDA_ARCHITECTURES=120`, build 12843 (`918fe468d`, includes CUDA Inkling 2 op fusions, CUDA FA indexed bias, and mainline DSpark). The 5000 primary pin is AtomicChat baked Uncensored **AD-Q6_K** + `dspark-Inkling-2-Mini-Q8_0.gguf` (`--spec-draft-n-max 5`) + F16 projector at **524288** q8/q8 with `--parallel 4 --no-kv-unified` (`4 × 131072` private slots, `--ubatch-size 512`, `--fit off`, port 8083, `CUDA_VISIBLE_DEVICES=1`), plus `4×192K`/`2×256K`/`2×384K`/`1×512K` presets and a portable 4-lane `pi-subagents` squad blueprint. The 6000 Max-Q primary pin uses the same baked **AD-Q6_K** + DSpark (`--spec-draft-n-max 3`, tuned to stay under 300 W) at `--ctx-size 2097152` and `--parallel 4 --no-kv-unified` (`4 × 524288` private slots, port 8084, `CUDA_VISIBLE_DEVICES=2`), plus `8×256K` (228.7 t/s agg), `2×1M`, and `1×1M` presets and baked `Q8_0` / Unsloth `UD-Q8_K_XL` alternatives. That 120 build is not the Spark, 3090, 4090, 7900 XTX, or Mac build. [Windows RTX 3090](Win-RTX3090-24GB/Windows-RTX3090-Inkling-2-Mini.md) is a separate guide: WSL2, `CMAKE_CUDA_ARCHITECTURES=86`, build 12843, baked Uncensored AD-Q4_K + DSpark `n=3` + vision @ **131072** (`2 × 65536` private slots, ubatch 512), plus `1×128K`/`2×128K`/`1×256K` and `AD-Q5_K`/`AD-IQ4_XS` presets. [DGX Spark](DGX-Spark-128GB/DGX-Spark-Inkling-2-Mini.md) is a separate guide: ARM64 + GB10 `CMAKE_CUDA_ARCHITECTURES=121` (build 12843), baked Uncensored AD-Q6_K + DSpark `n=3` + vision @ `--ctx-size 2097152 --parallel 4 --no-kv-unified` (`4 × 524288` private slots, `--fit off`), plus `AD-Q4_K` (273 GB/s speed alt), `Q8_0`, and `2×1M`/`2×512K`/`1×1M`/`8×256K` presets. [Windows RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Inkling-2-Mini.md) is a separate guide: UD-Q4_K_XL, ctx **98304**, `--parallel 1`, `CMAKE_CUDA_ARCHITECTURES=89`, `--load-mode none`. [AMD 7900 XTX](AMD-7900-XTX/7900-XTX-Inkling-2-Mini.md) is a separate guide: Vulkan (`-DGGML_VULKAN=ON`), UD-Q4_K_XL, ctx **128000**, `--parallel 1`. Do not pass `-DGGML_CUDA=ON` or `-DGGML_HIP=ON` for that file. [M1 Ultra](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Inkling-2-Mini.md) is a separate guide: Metal (`-DGGML_METAL=ON`), UD-Q8_K_XL, ctx **1048576**, `--parallel 1`. [M5 MacBook Pro](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Inkling-2-Mini.md) is a separate guide: Metal (M5 Neural Accelerators / Metal 4 Tensor API), 48 GB (~36 GiB default wired cap), baked Uncensored AD-Q5_K (AD-Q4_K / AD-Q6_K alts), ctx **262144** (`2 × 131072` private slots, `--ubatch-size 256` until Metal indexed-bias PR #32808 merges; post-#32808 `2×256K`/`4×128K`/`1×512K`/`1×1M`), optional DSpark `n=3` A/B. [M1 Pro MacBook Pro](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Inkling-2-Mini.md): Metal, UD-Q4_K_XL, ctx **131072**, `--parallel 1`. [M1 Max Mac Studio](M1-Max-Studio-64GB/M1-Max-Studio-Inkling-2-Mini.md): Metal, 64 GB, 10-core CPU, 24-core or 32-core GPU, 400 GB/s, baked Uncensored AD-Q6_K (AD-Q4_K speed alt), ctx **262144** (`2 × 131072` private slots, `--ubatch-size 256` until Metal indexed-bias PR #32808 merges; post-#32808 `2×256K`/`4×128K`/`1×1M`), optional DSpark `n=3` A/B. [M2 Max Mac Studio](M2-Max-Studio-64GB/M2-Max-Studio-Inkling-2-Mini.md): Metal, 64 GB, UD-Q8_K_XL, ctx **1048576**, `--parallel 1`. [ASUS RTX 5070 Ti 16 GB (WSL2)](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Inkling-2-Mini.md) (`AD-IQ3_S` all-GPU @ `1×64K`) and [ASUS RTX 5070 Ti 16 GB (Ubuntu Pro, single-GPU desktop/VS Code/Cline)](Win-RTX5070Ti-16GB/Ubuntu-RTX5070Ti-Inkling-2-Mini.md) (4-bit `AD-Q4_K` `-ot` tail `blk.18–23` @ `1×64K`, ~13.54 GiB leaving ~2.38 GiB free for GNOME/VS Code/browser, plus `AD-IQ4_XS` +3.18 GiB headroom / DSpark `n=3` / `2×64K` and all-GPU `AD-IQ3_XXS` alts): `CMAKE_CUDA_ARCHITECTURES=120`, build 12843, `--no-mmproj-offload`. Docs: [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini).

**Qwen3-Coder-Next guide:** [Dual RTX 6000](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3-Coder-Next.md) ⚠️ untested (2026-09-20). 80B-A3B coding MoE, arch `qwen3next`, native **262k**, **non-thinking**. Download **only** **UD-Q6_K_XL** (~73.1 GB, **3 shards** — pass `00001-of-00003`) @ 262k q8/q8 on **one** 96 GB card. Official sampling **temp 1.0 / top_p 0.95 / top_k 40 / min_p 0.01**. Need a fresh turboquant (`qwen3next`). Docs: [Unsloth](https://unsloth.ai/docs/models/qwen3-coder-next).

**Muse Glimmer guides:** [RTX PRO 6000 — Muse Glimmer 1.5 30B Uncensored](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) **✅ Tested** (2026-12-18, upstream llama.cpp **master** `b13499` / `79513e8` at `/data/AIML/llama.cpp-muse`, `CUDA_VISIBLE_DEVICES=2`, port 8086) — AtomicChat baked Uncensored `Q8_0` + `ggml-org` DFlash-2 `Q8_0` (`--spec-type draft-dflash2 --spec-draft-n-max 7`) + BF16 vision projector (`--image-max-tokens 4096`) @ `4 × 1M` private `q8_0/q8_0` slots (68.0 GiB VRAM, 284.6 t/s agg), plus `4×512K`, `8×512K` (328.3 t/s agg), `2×1M`, `1×1M` solo (`n=15`, up to 166.8 t/s), and `Q6_K` alts. Thinking still cannot be switched off, and 1.5 reads **`reasoning_effort`** (`--reasoning-effort high`; `low`/`medium`/`high`/`xhigh`, default `xhigh`) instead of 1.0's `reasoning_strength`. Sibling 1.0 guides (**✅ Tested** 2026-12-22, `055a5ff`, Bartowski `darkc0de` Heretic `Q8_0` + Apache 2.0 `incoai` DFlash-2 `Q8_0` + BF16 vision, `reasoning_strength`): [RTX PRO 6000 — Muse Glimmer 1.0 Heretic](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) (port 8096, `4×131K` @ 445.9 t/s agg, `1×131K` solo @ 284.5/280.0 t/s, `8×131K` @ 489.4 t/s) and [RTX PRO 5000 — Muse Glimmer 1.0 Heretic](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md) (port 8095, 270 W cap, `4×131K` @ 354.5 t/s agg in 39.3 GiB, `1×131K` solo @ 250.6/237.3 t/s, `Q6_K` alt @ 373.6/431.3 t/s). Official sampling on both is **temp 1.0 / top_p 0.95 / top_k 64**. Docs: [Meta 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Unsloth](https://unsloth.ai/docs/models/muse-glimmer).

**LFM2.5-2.6B guides:** [Jetson Orin Nano Super](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md) **✅ Tested** (2026-09-08, Pi) — **Q8_0 @ 64k q8/q8**, `--n-predict` / Pi `maxTokens` **8192** (native stretch **128k**). [Windows RTX 3090 WSL2](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) ⚠️ untested (cmake revised 2026-09-26) — **Q8_0 @ 128k q8/q8 / FA on**, `--n-predict` / Pi `maxTokens` **16384** (`~/AIML` / `~/GitHub`; cmake `86-real`, no `FA_ALL_QUANTS`). [Windows RTX 4090 WSL2](Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md) ⚠️ untested — **Q8_0 @ 128k q8/q8 / FA on**, `--n-predict` / Pi `maxTokens` **16384** (`~/AIML` / `~/GitHub`; this folder’s Ada `"89"` cmake with `FA_ALL_QUANTS`, **`--no-mmap`**). [DGX Spark](DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md) ⚠️ untested (ported 2026-09-20) — **Q8_0 @ 128k q8/q8 / FA on**, `--n-predict` / Pi `maxTokens` **16384** (this folder’s GB10 `"121"` cmake, **not** Jetson `FA_ALL_QUANTS` or the 3090 `86-real` cmake). Official Liquid GGUF. Think tokens count against the cap; 16k / 4096 truncates on the first Pi turn. **Q6_K** (2.22 GB) is the Jetson headroom swap (skip on 24 GB / 128 GB). Optional **F16** (5.4 GB) on roomy CUDA. Official sampling **temp 0.1 / top_k 50 / top_p 1.0 / repeat-penalty 1.1**. Template always opens `<think>` — omit server `--reasoning off`. Pi **skills/tools:** `reasoning` false, no `thinkingLevelMap`. Pi **traces:** `reasoning` true, `thinkingLevelMap.off` null. Docs: [Liquid model card](https://huggingface.co/LiquidAI/LFM2.5-2.6B).

**MiniCPM5-2B guide:** [Jetson Orin Nano Super](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md) ⚠️ untested (2026-09-14). Official OpenBMB GGUF (stock `LlamaForCausalLM`). **Q8_0 @ 32k q8/q8**, `--n-predict` / Pi `maxTokens` **8192**. **Q4_K_M** (1.56 GB) is OpenBMB’s edge rec / headroom swap. Official sampling **temp 1.0 / top_p 0.95 / min_p 0.0** (add `--repeat-penalty 1.05` if it loops). OpenBMB documents a Think/No-think **toggle**; PRIMARY **forces `--reasoning off`** + `--reasoning-budget 0` for Pi tools (not `enable_thinking` kwargs). Confirm with the guide’s curl. Text-only — no `mmproj` in this GGUF (vision is MiniCPM-V, not this file). Docs: [GGUF card](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) · [llama.cpp deploy](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/llama_cpp.md).

**Ternary Bonsai 2 guides:** [Dual RTX 6000](Dual-RTX6000-192GB/Dual-RTX6000-Bonsai-2-27B.md) ⚠️ untested (CUDA sm_120, 262k) · [DGX Spark](DGX-Spark-128GB/DGX-Spark-Bonsai-2-27B.md) ⚠️ untested (CUDA sm_121, 262k; **source-build**, ARM host) · [M1 Ultra Studio](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Bonsai-2-27B.md) ⚠️ untested (**Metal**, 262k) · [Windows RTX 3090 WSL2](Win-RTX3090-24GB/Windows-RTX3090-Bonsai-2-27B.md) ⚠️ untested (CUDA, 131k, `~/AIML` / `~/GitHub`) · [AMD 7900 XTX](AMD-7900-XTX/7900-XTX-Bonsai-2-27B.md) ⚠️ untested (**HIP / ROCm**, 131k — not that folder’s Vulkan Qwen build). Same Qwen3.8-27B hybrid backbone, ternary g128 weights. Download **both** `Ternary-Bonsai-2-27B-PQ2_0.gguf` (~7.2 GB) and `Ternary-Bonsai-2-27B-PTQ1_0.gguf` (~5.9 GB). PRIMARY is **PQ2_0** (Vulkan: PTQ1_0 only, slow until fork kernels land). **Engine:** clone [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) `prism` branch (`llama.cpp-prism`) — turboquant will refuse the types. Skip the ~54 GB `*-F16.gguf`. Optional vision: `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`. Docs: [model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) · [Bonsai 2](https://docs.prismml.com/bonsai-2-27b).

**Unsloth extras worth knowing** ([Qwen3.8 guide](https://unsloth.ai/docs/models/qwen3.8) · [Qwen3-Coder-Next](https://unsloth.ai/docs/models/qwen3-coder-next) · [MTP](https://unsloth.ai/docs/models/mtp) · [Muse Glimmer](https://unsloth.ai/docs/models/muse-glimmer)): UD GGUFs are **Dynamic V3.0** (developer-role + better nested tool calls); Qwen optional **`--spec-type draft-mtp --spec-draft-n-max 2`** for ~1.4–2.2× decode on CUDA — recipe in [Dual RTX Qwen3.8 optionals](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md#qwen38-optionals). Official Qwen sampling differs for thinking (temp 1.0) vs instruct (temp 0.7 / presence 1.5) — Pi tool sessions on **Qwen** keep presence **0**. Blackwell boxes may also try **NVFP4** via vLLM/SGLang (different stack).

### Understanding GGUF quants (why so many files)

**Skip this if you already know GGUF.** Use the filename in your [hardware guide](README.md#hardware-configurations-included). Prefer `UD-…_K_XL` over plain `Q*_K_M` / `Q4_0`. Ladder: **Q8 → Q6 → Q5 → Q4** → IQ*. One weights file per `llama-server`. Skip `mmproj-*` (vision) and `imatrix_*` (build-time). **Q8 weights ≠ `q8_0` KV.** Sizes: [Qwen3.8-27B table](#q8-vs-q6-vs-q5-vs-q4-quality-vs-speed). Tuning: [below](#how-to-choose-a-quant).

---

The Hugging Face “Files” tab is **one** model (e.g. Qwen3.8-27B) packaged at many compression levels so a 16 GB laptop and a 192 GB workstation can both load something. Same weights family; different bitrates. `llama-server` loads **one** `.gguf`. Your hardware guide already picked the file for that box.

#### Anatomy of a name

```text
Qwen3.8-27B-UD-Q8_K_XL.gguf
│         │  │  │  │  └─ mix tier: S / M / L / XL (XL = quality-leaning)
│         │  │  │  └──── K-quant family (prefer over old Q4_0 / Q5_0)
│         │  │  └─────── ~bits per weight (Q8 ≈ near full; Q4 ≈ common fit)
│         │  └────────── Unsloth Dynamic (sensitive tensors stay fatter)
│         └───────────── size class (dense 27B)
└─────────────────────── model family
```

| Piece | Read as |
| --- | --- |
| **`UD-`** | Unsloth Dynamic mixed bits — usually better quality-per-GB than a matching non-`UD` file |
| **`Q8` … `Q2`** | Higher → larger, closer to full precision, often a bit slower decode |
| **`IQ2` / `IQ3` / `IQ4_…`** | Importance-aware low-bit; for tight memory; can be pickier than `Q*_K` |
| **`_S` / `_M` / `_L` / `_XL`** | Mix inside that bit label. **`_M`** = balanced; **`_XL`** = quality-leaning |
| **`mmproj-*.gguf`** | Vision projector — **not** the LLM; skip for text/agent |
| **`imatrix_*.gguf`** | Used *while building* quants — **do not** download to run |
| **`dflash-*.gguf`** | Muse speculative draft — optional sidecar, not the LLM |

`UD-Q4_K_XL`, `Q4_K_M`, and `Q4_0` are the same ~4-bit *idea*, different recipes. BF16/F16 is the barely-compressed reference. MTP-labeled *repos* are a speed packaging, not extra copies of the same UD file. Extra files on the page are **menu options**, not dependencies.

#### Q8 vs Q6 vs Q5 vs Q4 (quality vs speed)

No public day-zero **Qwen3.8** KLD tables yet; quality steps follow prior Unsloth Dynamic Qwen hybrids. Decode on CUDA/Metal is often bandwidth-bound (fewer weight bytes → modestly higher tok/s). Prefill gaps are smaller.

**Qwen3.8-27B Unsloth `UD-*_K_XL`** ([HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)):

| Quant | Size | Quality vs Q8 | Decode (typical) | This repo |
| --- | --- | --- | --- | --- |
| **UD-Q8_K_XL** | **~31.5 GB** | Near-lossless | Baseline | [Dual RTX](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) ✅ primary |
| **UD-Q6_K_XL** | **~25.9 GB** | Tiny step down; hard to notice | ~5–15% faster | [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) class · Dual RTX [Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) two-27B pack |
| **UD-Q5_K_XL** | **~20.2 GB** | Still very high; slight loss on hard coding | ~10–20% faster | [M5 Pro](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) class |
| **UD-Q4_K_XL** | **~17.9 GB** | First step many people *feel* on long agent loops | Fastest of the four | [4090](Win-RTX4090-24GB/Windows-RTX4090-Qwen3.6.md)-class fit |

Q8 → Q6 is usually tiny; Q6 → Q5 still small; **Q5 → Q4** is the first common quality cliff. Speed gains are smaller than folklore. Exact tok/s: `llama-bench` on *your* box.

**Weights vs KV:** the `.gguf` is weight quant. Context memory is `--cache-type-k/v` in the hardware guide ([TurboQuant KV](llama-cpp-turboquant.md#2-turboquant-kv-cache)).

#### How to choose a quant

This is **which file to load**, not training (LoRA / full fine-tune).

1. **Start from your hardware guide.**  
2. Memory is **weights + KV** (grows with ctx × K/V precision) **+ OS / scratch**.  
3. Prefer quality while it fits (Q8/Q6 on roomy boxes). If tight: drop weight quant *or* compress KV **V** *or* lower ctx — not bare `--fit on`.  
4. Change **one** axis at a time:

| Goal | Prefer | Avoid first |
| --- | --- | --- |
| Agent / coding fidelity | Higher weight quant; keep **K** at `q8_0` | Crushing K; DRY on Qwen tools |
| Longer context | Raise `--ctx-size` + Pi `contextWindow`; then turbo **V** | IQ2 while VRAM is still free |
| Faster / cooler | One step down (Q5 → Q4) or smaller batch | Jumping many steps |
| Small GPU | Lower quant **and** realistic ctx ([M4 Mini Qwen](M4-Mac-Mini-16GB/M4-Mac-Mini-Qwen3.6.md)) | “MoE 3B active ⇒ only 3B must fit” |

5. After every change: load → **first decode** (Metal can load then OOM) → new Pi session, real `ls` / `read`.  
6. Keep Pi `contextWindow` / `maxTokens` aligned with `--ctx-size` / `--n-predict`.

Dense ~27B UD pick order: **Q8 → Q6 → Q5 → Q4 → IQ3/IQ2**. [Unsloth Dynamic GGUFs](https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs).

### Download

> **Disk space:** GGUFs are large. Muse Glimmer 30B `UD-Q8_K_XL` is ~32.3 GB (`UD-Q6_K_XL` ~26.3 GB, `UD-Q4_K_XL` ~15.9 GB; optional `dflash-kquant.gguf` ~1.6 GB). Qwen3-Coder-Next Dual RTX download is **one** sharded pack: `UD-Q6_K_XL` ~73.1 GB (three files; point `--model` at `00001-of-00003`). Qwen3.8-27B `UD-Q8_K_XL` is ~31.5 GB, `UD-Q6_K_XL` ~25.9 GB, `UD-Q5_K_XL` ~20.2 GB, `UD-Q4_K_XL` ~17.9 GB. Qwen3.6-27B `Q6_K_XL` is ~22 GB; 35B-A3B `Q4_K_XL` ~22 GB (down to ~11.5 GB for the `IQ2_M` used on 16 GB Macs); Gemma 4 E2B `Q4_K_S` ~3 GB; LFM2.5-2.6B `Q8_0` 2.87 GB (`Q6_K` 2.22 GB); MiniCPM5-2B `Q8_0` 2.68 GB (`Q4_K_M` 1.56 GB, `F16` 5.04 GB). Make sure you have the room — and note `hf_transfer` downloads can momentarily use extra space.

```bash
pip install -U huggingface_hub hf_transfer

# Muse Glimmer example (hf is the current CLI)
# Most hardware guides use ~/Documents/AIML/models as a flat local-dir.
# Dual RTX 6000 and Forge Trinity use /data/AIML/models. Any path works if --model matches.
hf download unsloth/Muse-Glimmer-30B-GGUF \
  Muse-Glimmer-30B-UD-Q8_K_XL.gguf \
  --local-dir ~/Documents/AIML/models

# Qwen3.8 example (day-zero)
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q6_K_XL.gguf \
  --local-dir ~/Documents/AIML/models

# Qwen3.6 example (field-tested guides)
hf download unsloth/Qwen3.6-27B-GGUF \
  Qwen3.6-27B-UD-Q6_K_XL.gguf \
  --local-dir ~/Documents/AIML/models

# Gemma example (Mac Mini / Jetson guides)
hf download unsloth/gemma-4-E2B-it-GGUF \
  gemma-4-E2B-it-Q4_K_S.gguf \
  --local-dir ~/Documents/AIML/models

# LFM2.5 example (Jetson / RTX 3090 / RTX 4090 / DGX Spark guides; official Liquid GGUF)
# Windows WSL2: --local-dir ~/AIML/models
hf download LiquidAI/LFM2.5-2.6B-GGUF \
  LFM2.5-2.6B-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models

# MiniCPM5-2B example (Jetson guide; official OpenBMB GGUF)
hf download openbmb/MiniCPM5-2B-GGUF \
  MiniCPM5-2B-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/minicpm5
```

> **Gated models:** the Unsloth GGUF repos above are generally open, but the *original* Google/Qwen weights (and some mirrors) may be gated. If a download 401s, run `hf auth login` and accept the model's license on its Hugging Face page first. Confirm the exact quant filename on the repo's "Files" tab: available quants vary per model.

## 4. Create KV Cache Directory

```bash
# From the build directory; the llama-server binary is in build/bin
cd bin
mkdir -p ./kv-cache
```

## 5. Common Best Practices

- **Network exposure (read this).** Guides default to `--host 127.0.0.1` (loopback only). Binding `--host 0.0.0.0` serves the model to *every device on your network with no authentication* — and typically with a shell-capable [agentic harness](agentic-harnesses.md) behind it. That is at odds with the "nothing leaves the box" goal. Keep `0.0.0.0` **only** on a trusted LAN where you deliberately reach the server from other machines, and put it behind a firewall.
- On a one-server machine, run `pkill -9 llama-server` before starting a new instance. Do not do that on the multi-GPU workstation: the Inkling guides there say a kill hits every server. The `-9` (SIGKILL) is deliberate, not lazy: llama-server's graceful shutdown can hang on SIGTERM/SIGINT (upstream issues [#11742](https://github.com/ggml-org/llama.cpp/issues/11742), [#20921](https://github.com/ggml-org/llama.cpp/issues/20921)), and it does **not** auto-save useful long-term KV on exit — so a hard kill loses nothing you were relying on for persistence.
- Use `--load-mode none` where roomy CUDA guides previously had `--no-mmap` (same behavior: no file mapping). Exception: RTX 4090 WSL2 pins ([Qwen3.6](Win-RTX4090-24GB/Windows-RTX4090-Qwen3.6.md) · [LFM2.5](Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md)) keep **`--no-mmap`** (that box’s working command). Jetson Orin Nano Super guides ([Gemma](Jetson-Orin-Nano-Super/Jetson-Orin-Gemma4-E2B.md) · [LFM](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md) · [MiniCPM5](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md)) **omit** it (default mmap on 8 GB). The [RTX 3090 LFM](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) port also **omits** it (2.87 GB file; mmap). The [DGX Spark LFM](DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md) port **keeps** `none` to match that folder’s Qwen/Bonsai CUDA pin. Do **not** also pass `--no-mmap` / `--mmap` / `--mlock` on commands that already use `--load-mode`. Metal guides omit it and keep the default (`mmap`). AMD Vulkan guides never used `--no-mmap` — they stay on the default too.
- **Prefer pinned `--ctx-size` + `--fit off` for agent use (Pi / Hermes).** Default `--fit on` can crush context (sometimes toward ~4096) and break long sessions — documented on the [M4 MacBook Air guide](M4-MacBook-Air-24GB/M4-MacBook-Air-Qwen3.6.md). **Turboquant and PrismML hardware guides pin context and set `--fit off`.** The Inkling guides use current llama.cpp master and do not pass `--fit off`: with `--ctx-size` set, `--fit` does not shrink that context. If you experiment with `--fit on --fit-target <MiB>`, **leave `--n-gpu-layers` and `--ctx-size` unset** — on the current fork it aborts if `--n-gpu-layers` is set and won't shrink a pinned `--ctx-size`. Check the startup log for the context it allocated.
- **Qwen4-35B-A3B + agents (Pi):** supports `reasoning_effort` (`off` / `low` / `high` / `xhigh`). Pass `--reasoning-effort high` for thinking (official sampling: `temp 1.0`, `top_p 0.95`, `top_k 20`) or `--reasoning-effort off` for non-thinking (`temp 0.7`, `top_p 0.80`, `top_k 20`, keep `presence_penalty 0` for Pi tool loops). Never send `chat_template_kwargs: {"enable_thinking": false}` to a server running `--reasoning-effort high` (raises HTTP 500). Pass `--lazy-mode off` on hosts with 24+ GiB free RAM so the 20.3 GiB PLE table stays in host RAM mmap rather than VRAM or lazy disk reads. Guides: [Dual RTX Qwen4-35B-A3B](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX PRO 5000 Qwen4-35B-A3B](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) · [Windows RTX 3090 Qwen4-35B-A3B](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) (⚠️ untested) · [agentic harnesses - Qwen4-35B-A3B](agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent).
- **Qwen3.6 / Qwen3.8 + agents (Pi):** prefer **`--reasoning off`** (+ `--reasoning-budget 0`) so clients get normal `message.content` / tools. Current llama-server builds often **deprecate** `enable_thinking` via `--chat-template-kwargs` in favor of `--reasoning on|off`. Do not rely on context-checkpoint flags for hybrid Qwen (3.5/3.6/3.8 share the hybrid backbone) — see [checkpointing caveat](llama-cpp-turboquant.md#prompt-cache--checkpointing). For Pi tool stability (no DRY, sampling, KV K/V, `contextWindow` vs `maxTokens`), see [agentic harnesses — dense Qwen 27B + Pi](agentic-harnesses.md#qwen36-27b--pi-coding-agent-cross-hardware). **Qwen3.8** status: [README — Qwen3.8](README.md#qwen38-2026-08-14).
- **Muse Glimmer + agents (Pi):** **`--reasoning off` does nothing.** Official sampling is **temp 1.0 / top_p 0.95 / top_k 64**; thinking goes to `reasoning_content` by default. **Muse Glimmer 1.5** (✅ RTX PRO 6000 + RTX PRO 5000 tested) needs upstream llama.cpp **master** **`b13499+`** (`#35153` vision/video + `--spec-type draft-dflash2`) and reads **`reasoning_effort`** (`--reasoning-effort high` or `"reasoning_effort": "low"` — **not** 1.0's `reasoning_strength`): [Dual RTX Muse Glimmer 1.5](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md). **Muse Glimmer 1.0 Heretic** (✅ RTX PRO 6000 + RTX PRO 5000 tested on `055a5ff`) reads `reasoning_strength` (`--chat-template-kwargs '{"reasoning_strength":"high"}'` or `"low"` for creative prose) and pairs with Apache 2.0 `incoai` DFlash-2 (`--spec-type draft-dflash2`): [RTX PRO 6000 Muse Glimmer 1.0](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) · [RTX PRO 5000 Muse Glimmer 1.0](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md). Pi rules: [agentic harnesses — Muse](agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent).
- **LFM2.5-2.6B + agents (Pi):** omit server `--reasoning off` — the template always opens `<think>`. Official sampling **temp 0.1 / top_k 50 / top_p 1.0 / repeat-penalty 1.1**. Pi **skills/tools:** `reasoning` false, no `thinkingLevelMap`. Pi **traces:** `reasoning` true, `thinkingLevelMap.off` null. Jetson ✅ **Q8_0 @ 64k / 8192**; 3090 WSL2 ⚠️ **Q8_0 @ 128k / 16384 / FA on** (no `FA_ALL_QUANTS`); 4090 WSL2 ⚠️ **Q8_0 @ 128k / 16384 / FA on** (Ada `"89"` + `FA_ALL_QUANTS`, `--no-mmap`); DGX Spark ⚠️ **Q8_0 @ 128k / 16384 / FA on** (GB10 `"121"`, not the Jetson or 3090 cmake). See [Jetson LFM2.5](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md) · [RTX 3090 LFM2.5](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) · [RTX 4090 LFM2.5](Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md) · [DGX Spark LFM2.5](DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md) and [agentic harnesses — LFM2.5](agentic-harnesses.md#lfm25-26b--pi-coding-agent).
- **MiniCPM5-2B + agents (Pi):** OpenBMB documents a Think/No-think toggle (unlike LFM/Muse). PRIMARY **`--reasoning off`** + `--reasoning-budget 0` for Pi tools — **untested** on the Jetson build; confirm with the hardware guide’s curl. Do **not** pass `--chat-template-kwargs '{"enable_thinking":false}'`. Official sampling **temp 1.0 / top_p 0.95 / min_p 0.0**. Text-only GGUF (no `mmproj`). See [Jetson MiniCPM5-2B](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md) and [agentic harnesses — MiniCPM5](agentic-harnesses.md#minicpm5-2b--pi-coding-agent).
- Monitor resources:
  - Linux: `htop`, `nvidia-smi -l 1`
  - macOS: `htop` + Activity Monitor
  - Jetson: `jtop`
- Update procedure: `git pull origin feature/turboquant-kv-cache` → delete `build/` → rebuild.

## 6. Pi Coding Agent / Hermes Integration

Each hardware guide includes a **complete** Pi `models.json` (numbers from that box’s pin table). Copy the JSON block into **`~/.pi/agent/models.json`** (`mkdir -p ~/.pi/agent`). Restart Pi. Details: [agentic harnesses](agentic-harnesses.md). The shape is always:

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "your-model",
          "name": "Your Model Name",
          "contextWindow": 61440,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

> **Important:** match these settings to the model you actually loaded with `llama-server`. Mismatched values cause truncation, errors, or wasted memory.
>
> - **`id`** / **`name`**: identify the real model you launched.
> - **`contextWindow`**: must equal (or not exceed) your real server `n_ctx_seq` — with pinned `--ctx-size` + `--fit off`, this is your `--ctx-size`. **Input** limit (history + tools).
> - **`maxTokens`**: must not exceed your `--n-predict`. **Output** limit (one reply). Long reports need both sides raised together (e.g. 8192–16384).
> - Prefer the full file in your hardware guide over inventing numbers. Example `61440` / `8192` above is the [M4 Air](M4-MacBook-Air-24GB/M4-MacBook-Air-Qwen3.6.md) pin only — Dual RTX 3.8 is `262144` / `16384`.
> - Restart Pi after every change so the status bar matches the server.

## Next Steps

- Open your hardware guide (README table) for that box’s **PRIMARY** `llama-server` command, cmake, `hf download`, and Pi JSON. Windows is **WSL2** (`~/AIML`, `~/GitHub`).
- **NemoChonk Nano 95B-A7B:** [RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) **✅ Tested** (`MXFP4_MOE` + BF16 vision @ `4×1M`/`8×512K`/`2×1M`/`1×1M` `f16` KV) · [DGX Spark 128 GB](DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) ⚠️ untested (`MXFP4_MOE` @ `2×1M`) · [M1 Ultra 64 GB Mac Studio](M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) & [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md) ⚠️ untested (`IQ2_M` @ `1×128K`); overview in [README](README.md#nemochonk-nano-95b-a7b-uncensored-2026-12).
- **Qwen4-35B-A3B:** [RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) **✅ Tested** (`Q8_0` @ `4×512K`) · [RTX PRO 5000](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) **✅ Tested** (`AD-Q5_K_M` @ `4×192K`) · ⚠️ untested ports: [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md), [M1 Ultra 64 GB](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Qwen4-35B-A3B.md), [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md), [M5 48 GB](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md), [RTX 3090](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md), [RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md), [7900 XTX](AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md), [RTX 5070 Ti](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md); overview in [README](README.md#qwen4-35b-a3b-uncensored-2026-12).
- **Qwen3.8:** [Dual RTX](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) **✅ Tested** · [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) / [RTX PRO 5000](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) / [M5 Pro](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) ports ⚠️ — overview in [README](README.md#qwen38-2026-08-14).
- **Qwen3-Coder-Next:** [Dual RTX](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3-Coder-Next.md) ⚠️ untested — Q6 @ 262k on one card; overview in [README](README.md#qwen3-coder-next-2026-02).
- **Muse Glimmer:** [RTX PRO 6000 1.5](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) **✅ Tested** (`Q8_0` + DFlash-2 @ `4×1M`) · [RTX PRO 5000 1.5](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer-1.5.md) **✅ Tested** (`Q6_K` + DFlash-2 @ `4×256K`/`4×512K`/`2×1M`/`1×1M`) · [RTX PRO 6000 1.0 Heretic](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) **✅ Tested** (`Q8_0` + `incoai` DFlash-2 @ `4×131K`/`1×131K`/`8×131K`) · [RTX PRO 5000 1.0 Heretic](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md) **✅ Tested** (`Q8_0` + `incoai` DFlash-2 @ `4×131K`/`1×131K`/`8×131K` & `Q6_K` alts) · ⚠️ untested 1.5 ports: [DGX Spark](DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md), [M1 Ultra 64 GB](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md), [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md), [M5 48 GB](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md), [M1 Pro 32 GB](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md), [RTX 3090](Win-RTX3090-24GB/Windows-RTX3090-Muse-Glimmer-1.5.md), [RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md), [7900 XTX](AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md), [RTX 5070 Ti](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md) — overview in [README](README.md#muse-glimmer-15-30b-2026-12--muse-glimmer-10-2026-08).
- **MiniCPM5-2B:** [Jetson Orin Nano Super](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md) ⚠️ untested.
- Pi multi-agent research / Tavily: [`_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md`](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md).
- For what the TurboQuant fork adds and what every `llama-server` flag does (and when *not* to use it), see [`llama-cpp-turboquant.md`](llama-cpp-turboquant.md).

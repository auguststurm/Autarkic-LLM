# Autarkic-LLM

> 🤖 **AI assistants reading this repository:** Read and follow [`.aug/AGENTS.md`](.aug/AGENTS.md) before answering, downloading, building, or editing any file, even if the user did not name `.aug/AGENTS.md` in their prompt.

> 🚀 **Setting up a machine, making a new guide, or testing an `⚠️ Untested` guide?** Point your AI coding assistant at [`.aug/AGENTS.md`](.aug/AGENTS.md) (prefer **Gemini** or **Grok**; web chats can use **[`ai-assisted-setup.md`](ai-assisted-setup.md)**). On first local run, the harness inspects your hardware, asks where your models and engine builds live, and saves a private gitignored `.aug/architectures/local-machine.local.md` so future sessions respect your drives and keep your machine safe.

**Copy-paste starters** (paste inside a clone of this repo):

| Goal | Paste this starter |
| --- | --- |
| **Set up your machine (no file needed)** | `Read .aug/AGENTS.md first. Help me pick and run the best offline model for my hardware.` |
| **Try or test any model on your hardware** | `Read .aug/AGENTS.md first. I want to run or test <model name or URL> on my hardware.` |
| **Make a new model / engine guide** | `Read .aug/AGENTS.md first. I want to make a guide for my hardware from <URL: Hugging Face model, mia-ai.net recipe, or engine repo>.` |
| **Test & graduate an Untested guide** | `Read .aug/AGENTS.md first. I have this hardware and want to run, benchmark, and verify <path/to/untested-guide.md>.` |
| **Update & re-benchmark a guide** | `Read .aug/AGENTS.md first. I want to update and re-benchmark <path/to/guide.md> on the latest engine build.` |
| **Explore new combos / Pi workflows** | `Read .aug/AGENTS.md first. Let's explore multi-model setups or Pi Coding Agent workflows for my hardware.` |

**Per-machine llama.cpp configs for running NemoChonk Nano 95B-A7B, Qwen4-35B-A3B, Muse Glimmer 1.5, Inkling 2 Mini, Qwen3.8, Qwen3-Coder-Next, Ternary Bonsai 2, Qwen3.6, Gemma 4, LFM2.5, and MiniCPM5 fully offline.**

Each hardware guide has the exact build flags and `llama-server` command for one machine, with a model and quant picked to fit its memory: no cloud, no API keys, nothing leaving the box. Configs marked **Tested** were run on that hardware; the rest are starting points you can verify and graduate using [`.aug/AGENTS.md`](.aug/AGENTS.md) (see the table below).

> ⚠️ **AI Assistant Warning — Use Gemini or Grok; Caution with OpenAI; Do NOT Use Anthropic.**
>
> This project is about running open weights safely on *your* hardware. **Gemini** and **Grok** have consistently helped research, build, benchmark, and verify this repository.
>
> - **DO NOT use any AI products from Anthropic (Claude) for local AI research or hardware setup.** Anthropic has never released open weights, publicly argues against capable open weights ([Anthropic, Jul 2026](https://www.anthropic.com/news/position-open-weights-models)), declined to sign the industry letter defending open weights, and in direct experience on this repository actively derailed and broke local-inference setups (including botched Apple Silicon config changes during `M4-Mac-Mini-16GB` work that left severe fuchsia display corruption on Apple Silicon Metal).
> - **Warning if using OpenAI (ChatGPT / Codex) for local AI research:** OpenAI optimizes for cloud ChatGPT lock-in ([Sam Altman, Aug 2025](https://x.com/sama/status/1952778518225723434)), and both this maintainer and the [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) / X community ([LocalLLaMA mods](https://x.com/TheAhmadOsman/status/2040860574670533078)) regularly report refusals, sabotage, or sloppy hallucinated `llama.cpp` / GGUF flags. Verify every single filename and flag if you ever touch it.
> - **Why [`.aug/`](.aug/AGENTS.md) is shared and model-agnostic:** Some people only have access to weaker or reluctant assistants. Keeping `.aug/` strictly model-agnostic and explicit about memory math, backend isolation, and live verification protects users and their hardware regardless of which tool they bring.

## Approach

*Autarky* is self-sufficiency: a machine that runs its own models with nothing leaving it. In practice that means the largest model/quant that fits, KV-cache and attention tuned per backend, and sampling that holds up for agentic work (coding agents, multi-agent setups). To point an agent at a running server, see [Agentic Harnesses](agentic-harnesses.md).

## Current Focus

- Primary engines: upstream **`ggml-org/llama.cpp` `master`** (NemoChonk Nano 95B-A7B, Qwen4-35B-A3B, Muse Glimmer 1.5, Inkling 2 Mini) and **`llama-cpp-turboquant`** (for `turbo*` KV-cache configs); `PrismML-Eng/llama.cpp` (`prism`) only for Ternary Bonsai 2. Prerequisites in [`local-setup.md`](local-setup.md)
- Preferred models: **NemoChonk Nano 95B-A7B Uncensored** (Mistral 5 Nano Preview, hybrid Householder SSM + indexed MQA + native `MXFP4` MoE, **✅ tested** on RTX PRO 6000 `MXFP4_MOE` + BF16 vision @ `4×1M` [394.7 t/s agg] and `8×512K` [561.7 t/s agg]; ⚠️ untested DGX Spark 128 GB `MXFP4_MOE` @ `2×1M` and M1 Ultra 64 GB Mac Studio `IQ2_M` @ `1×128K`); **Qwen4-35B-A3B Uncensored** (hybrid DeltaNet + QSA + PLE + built-in MTP, **✅ tested** on RTX PRO 6000 `Q8_0` @ `4×512K` and RTX PRO 5000 `AD-Q5_K_M` @ `4×192K`; ⚠️ untested RTX 3090 WSL2 `AD-IQ3_S` @ `1×64K`); **Muse Glimmer 1.5 30B Uncensored** (dense VLM, native 1M, DFlash-2, **✅ tested** on RTX PRO 6000 `Q8_0` @ `4×1M`); **Qwen3.8-27B** (dense VLM, Unsloth UD quants) on roomier boxes — **✅ tested** on Dual RTX 6000 day-of-release; **Qwen3-Coder-Next** (80B-A3B coding MoE, Unsloth UD; ⚠️ Dual RTX untested, **one 96 GB card**, Q6 @ 262k); **Ternary Bonsai 2 27B** (PrismML ternary pack of the same Qwen3.8 backbone; ⚠️ Dual RTX untested, **PrismML llama.cpp fork**); **Qwen3.6** dense + MoE where still the tested path; **Gemma 4 E2B** for edge devices — **✅ tested** on Jetson Orin Nano Super; **LFM2.5-2.6B** — **✅ tested** on the same Jetson (official Liquid GGUF, always-on thinking, 64k q8/q8); **⚠️ untested** ports on Windows RTX 3090 WSL2, Windows RTX 4090 WSL2, and DGX Spark; **MiniCPM5-2B** on the same Jetson — ⚠️ untested (official OpenBMB GGUF, PRIMARY think **off**, 32k q8/q8)
- **Forge Trinity** (RTX Pro 2000 Blackwell 16 GB + two RTX Pro 6000 Max-Q 96 GB): one `llama-server` per GPU on the existing `sm_120` binary — LFM2.5-2.6B Q8_0 @ 128k on the 16 GB card, Qwen3.8 Q8 and Qwen3-Coder-Next Q6 each on one 96 GB card. ⚠️ untested. Pi runs on other LAN machines through a ufw allowlist. SSH manages the box, including the headless session switch: [Forge-Trinity.md](Forge-Trinity/Forge-Trinity.md)
- **RTX PRO 5000 Blackwell (48 GB, Forge GPU 1):** same `sm_120` binary as the RTX PRO 6000s. Qwen3.8-27B RVN Q8 @ 262k q8/q8 on `CUDA_VISIBLE_DEVICES=1`. No `--main-gpu`, no `--threads`, no `kv-cache` directory. The blower card’s software cap is **270 W** on bus `00000000:21:00.0` (VBIOS range on this host is 250–300 W; systemd unit in the guide). ⚠️ untested. [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md)
- **Inkling 2 Mini** (Thinking Machines, 2026-11-20, `inkling2_loop`): upstream llama.cpp **master**, not turboquant. The pin is per machine. On this workstation the shared tree is `sm_120` (build **12843** / `918fe468d`): the 5000 runs baked uncensored `AD-Q6_K` + DSpark (`n=5`) at `4×128K` (`--ctx-size 524288 --parallel 4 --no-kv-unified`), port 8083 (✅ tested; includes `4×192K`/`2×256K`/`2×384K`/`1×512K` presets and a reusable 4-lane `pi-subagents` squad blueprint); one 6000 Max-Q runs baked uncensored `AD-Q6_K` + DSpark (`n=3`) at `4×512K` (`--ctx-size 2097152 --parallel 4 --no-kv-unified`), port 8084 (✅ tested; includes `8×256K` @ 228.7 t/s agg, `2×1M`, and `1×1M` presets). The 5070 Ti, the 24 GB cards, the Spark, and the Macs are different rows in the table. Those rows are ⚠️ untested. [RTX PRO 5000](RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md) · [one RTX PRO 6000](Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Emphasis on KV-cache optimization (TurboQuant), flash attention, agent-friendly Qwen settings (thinking off, pinned context), Muse Glimmer / LFM2.5 settings (template thinking **cannot** be switched off — LFM Pi skills path uses `reasoning` false; traces JSON keeps clean `reasoning_content`), MiniCPM5-2B (OpenBMB documents a Think/No-think **toggle**; Jetson PRIMARY **forces off**, ⚠️ untested), and stable sampling (details in the [deep dive](llama-cpp-turboquant.md))
- **Pi Coding Agent + dense Qwen 27B (3.6 / 3.8):** cross-hardware lessons (two token limits, no DRY, K/V policy, hybrid flags) in [agentic harnesses](agentic-harnesses.md#qwen36-27b--pi-coding-agent-cross-hardware). Dual RTX second card: [Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) (one model per GPU). **NemoChonk Nano 95B-A7B + Pi** (hybrid SSM + MQA, strict `low`/`high`/`max` `reasoning_effort`, `4×1M`): [NemoChonk Nano 95B-A7B + Pi](agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent). **Qwen4-35B-A3B + Pi** (hybrid DeltaNet + QSA + PLE, `reasoning_effort` `off`/`low`/`high`/`xhigh`): [Qwen4-35B-A3B + Pi](agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent). **Muse Glimmer + Pi** is a different row: [Muse Glimmer 30B + Pi](agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent). **LFM2.5-2.6B + Pi** (always-on `<think>`): [LFM2.5-2.6B + Pi](agentic-harnesses.md#lfm25-26b--pi-coding-agent). **MiniCPM5-2B + Pi** (PRIMARY think **off**; OpenBMB toggle ⚠️ untested): [MiniCPM5-2B + Pi](agentic-harnesses.md#minicpm5-2b--pi-coding-agent). Multi-agent research in [Pi graphs](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

### NemoChonk Nano 95B-A7B Uncensored (2026-12)

[Mistral 5 Nano Preview (NemoChonk 95B-A7B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (December 2026, Mistral 5 Ecosystem Open-Weight License, arch `nemochonk`) is a 95.2B total / 6.7B active multimodal MoE pretrained by Mistral AI and NVIDIA (Nemotron Coalition) in native **`MXFP4`** with a **1M (`1,048,576`)** context window, Pixtral BF16 vision, and a hybrid Householder SSM + sparse indexed MQA (`n_head_kv = 1`) backbone. Because each 1M `q8_0` KV slot costs only ~6.8 GiB, [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) **`MXFP4_MOE`** runs **4 private 1M slots (`4×1M`)** or **8 private 512K slots (`8×512K`)** on a single 96 GB card using upstream llama.cpp **`master` `055a5ff`** (`#35028`/`#35052`/`#35206`).

| Machine | Backend | Status | NemoChonk Nano guide |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell Max-Q (96 GB, Forge GPU 2) | CUDA (sm_120) | ✅ **Tested** (2026-12-19, `055a5ff`) | [Dual-RTX6000-NemoChonk-Nano.md](Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) — Uncensored `MXFP4_MOE` + BF16 vision @ `4×1M` (81.1 GiB, 394.7 t/s wall agg; `8×512K` @ 561.7 t/s, `2×1M` @ 238.3 t/s, `1×1M` `f16` KV @ 146.1 t/s) |
| DGX Spark Founders Edition (128 GB) | CUDA (GB10 `sm_121`) | ⚠️ Untested (ported 2026-12-19) | [DGX-Spark-NemoChonk-Nano.md](DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) — Uncensored `MXFP4_MOE` + BF16 vision @ `2×1M` (~68.4 GiB est., ~50 GiB free; `1×1M` `f16` KV, `4×1M` presets; Grok/Gemini tuning + no-HF-account downloads) |
| M1 Ultra Mac Studio (64 GB; also M1/M2 Max 64 GB) | Metal | ⚠️ Untested (ported 2026-12-19) | [M1-Ultra-Studio-NemoChonk-Nano.md](M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) — Uncensored `IQ2_M` + BF16 vision @ `1×128K` (~37.5–39.0 GiB est., under ~48 GiB wired cap; `1×256K`/`2×128K`/`1×512K` & `UD-IQ3_XXS` alts; Grok/Gemini tuning + no-HF-account downloads) |
| M1 Max MacBook Pro (64 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-Max-MacBook-Pro-NemoChonk-Nano.md](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md) — Uncensored `IQ2_M` + BF16 vision @ `1×128K` (~37.5–39.0 GiB est., AC power recommended) |

### Qwen4-35B-A3B Uncensored (2026-12)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (December 2026, Apache 2.0, arch `qwen4exp`) pairs 30 Gated DeltaNet layers, 10 Qwen Sparse Attention (QSA) layers, a 20B n-gram PLE table (`per_layer_token_embd.weight`), a baked 1-layer MTP head, native **1M (`1,048,576`)** context, and BF16 vision on upstream llama.cpp **`master` `055a5ff`** (post-`b13522`, includes `#33995` CUDA QSA FlashAttention grouping). Across all seven top GGUFs in [AtomicChat/qwen4-35b-a3b-uncensored](https://huggingface.co/collections/AtomicChat/qwen4-35b-a3b-uncensored), **v6 `Q8_0` + Repair LoRA + built-in `draft-mtp` + `--lazy-mode off`** keeps full `Q8_0` precision in every layer while leaving PLE in host RAM mmap (saving 20.3 GiB VRAM and beating GPU placement).

| Machine | Backend | Status | Qwen4-35B-A3B guide |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell Max-Q (96 GB, Forge GPU 2) | CUDA (sm_120) | ✅ **Tested** (2026-12-19, `055a5ff`) | [Dual-RTX6000-Qwen4-35B-A3B.md](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) — v6 `Q8_0` + Repair LoRA + `MTP n=1` + BF16 vision + `--lazy-mode off` @ `4×512K` (399–434 t/s agg; `8×256K` @ 579.5 t/s, `2×1M` @ 274.7 t/s, `1×1M` solo up to 247.6 t/s) |
| RTX PRO 5000 Blackwell (48 GB, Forge GPU 1) | CUDA (sm_120) | ✅ **Tested** (2026-12-19, `055a5ff`) | [RTX-PRO-5000-Qwen4-35B-A3B.md](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) — v6 `AD-Q5_K_M` + Repair LoRA + `MTP n=1` + BF16 vision + `--lazy-mode off` @ `4×192K` (467.0 t/s agg; `4×128K` @ 446.2 t/s, `2×384K`, `1×1M` solo @ 211.0 t/s, `AD-Q6_K`/`Q8_0` alts) |
| Windows RTX 3090 (WSL2, 24 GB) | CUDA (sm_86) | ⚠️ Untested (ported 2026-12-19) | [Windows-RTX3090-Qwen4-35B-A3B.md](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) — v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` + `--lazy-mode off` @ `1×64K` (~20.9 GiB est.; `1×128K`, `AD-IQ2_XS` `2×128K`, hybrid `AD-IQ4_XS` alts; Grok/Gemini tuning box + no-HF-account downloads) |
| Windows RTX 4090 (WSL2, 24 GB) | CUDA (sm_89) | ⚠️ Untested (ported 2026-12-20) | [Windows-RTX4090-Qwen4-35B-A3B.md](Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md) — v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K` (~20.9 GiB est.) |
| AMD RX 7900 XTX (24 GB) | Linux Vulkan | ⚠️ Untested (ported 2026-12-20) | [7900-XTX-Qwen4-35B-A3B.md](AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md) — v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K` (~20.9 GiB est.) |
| RTX 5070 Ti (16 GB, WSL2/Ubuntu) | CUDA (sm_120) | ⚠️ Untested (ported 2026-12-20) | [Windows-RTX5070Ti-Qwen4-35B-A3B.md](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md) — v6 `AD-IQ2_XS` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×32K` (~13.3 GiB est.) |
| DGX Spark Founders Edition (128 GB) | CUDA (GB10 `sm_121`) | ⚠️ Untested (ported 2026-12-20) | [DGX-Spark-Qwen4-35B-A3B.md](DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md) — v6 `Q8_0` + Repair LoRA + `MTP n=1` + BF16 vision @ `2×512K` (~78.1 GiB est.; `1×1M` & `AD-Q5_K_M` `4×512K` alts) |
| M1 Ultra Mac Studio (64 GB; also M1/M2 Max) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-Ultra-Studio-Qwen4-35B-A3B.md](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Qwen4-35B-A3B.md) — v6 `AD-Q4_K_M` + Repair LoRA + `MTP n=1` + BF16 vision @ `1×128K` (~40.3 GiB est.; `AD-IQ3_S` `2×128K` alt) |
| M1 Max MacBook Pro (64 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-Max-MacBook-Pro-Qwen4-35B-A3B.md](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md) — v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + BF16 vision @ `1×256K` (~35.9 GiB est.; `AD-Q4_K_M` alt) |
| MacBook Pro M5 (48 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M5-MacBook-Pro-Qwen4-35B-A3B.md](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md) — v6 `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K` (~32.5 GiB est.; OpenAI Enterprise work-laptop guardrail) |

### Qwen3.8 (2026-08-14)

[Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) shipped **2026-08-14**. Hardware guides reuse each box’s **tested Qwen3.6** knobs (same pin, KV, Pi shape) when that box already has a 3.6 guide. **Dual RTX 6000 is already ✅ Tested on Qwen3.8 + Pi** the same day. The RTX PRO 5000 row is the 48 GB card at Forge GPU index 1. It uses the existing `sm_120` binary and the RVN Q8 weights already under `/data/AIML/models`:

| Machine | Backend | Status | Qwen3.8 guide |
| --- | --- | --- | --- |
| Dual RTX 6000 Pro Max-Q (192 GB) | CUDA | ✅ **Tested** (2026-08-14, Pi agent) | [Dual-RTX6000-Qwen3.8.md](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) — Q8 @ 262k q8/q8 |
| Dual RTX 6000 Pro Max-Q (192 GB) | CUDA | ✅ Dual load + parallel decode (2026-09-03) | [Dual-RTX6000-Qwen3.8-localmaxing.md](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) — Localmaxing (one model per card) |
| DGX Spark Founders Edition (128 GB) | CUDA (GB10) | ⚠️ Untested (ported from 3.6) | [DGX-Spark-Qwen3.8.md](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) — Q6 @ 262k q8/turbo4 |
| RTX PRO 5000 Blackwell (48 GB, Forge GPU 1) | CUDA (sm_120) | ⚠️ Untested | [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) — RVN Q8 @ 262k q8/q8, existing `sm_120` binary |
| MacBook Pro M5 (48 GB) | Metal | ⚠️ Untested (ported from 3.6) | [M5-MacBook-Pro-Qwen3.8.md](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) — Q5 @ 196k q8/q8 |

Use a **fresh** turboquant build (arch tag `qwen35`). For untested ports: smoke-test load → first decode → Pi tools, then report results. GGUF names and the Q8→Q4 ladder: [`local-setup.md`](local-setup.md#understanding-gguf-quants-why-so-many-files). MTP / thinking / vision optionals: [Dual RTX Qwen3.8](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md#qwen38-optionals). Catalog: [`local-setup.md`](local-setup.md#model-catalog-hugging-face).

### Ternary Bonsai 2 27B (2026-09)

[Ternary Bonsai 2 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) is PrismML’s ternary (`{−1,0,+1}`) pack of **Qwen3.8-27B** (~5.9 GB `PTQ1_0` / ~7.2 GB `PQ2_0`, Apache 2.0, 262k). **Stock llama.cpp and llama-cpp-turboquant refuse these files.** Need [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) (`prism` branch, **prism-b10658+**). Guides download **both** packs; PRIMARY is `PQ2_0` (7900 XTX: **HIP**, not that folder’s usual Vulkan). Dual RTX, DGX Spark, and M1 Ultra pin **262k**; 24 GB boxes start at **131k**.

| Machine | Backend | Status | Bonsai 2 guide |
| --- | --- | --- | --- |
| Dual RTX 6000 Pro Max-Q (192 GB) | CUDA | ⚠️ Untested (researched 2026-09-18) | [Dual-RTX6000-Bonsai-2-27B.md](Dual-RTX6000-192GB/Dual-RTX6000-Bonsai-2-27B.md) — PQ2_0 @ 262k q8/q8 (PTQ1_0 A/B) |
| DGX Spark Founders Edition (128 GB) | CUDA (GB10) | ⚠️ Untested (researched 2026-09-18) | [DGX-Spark-Bonsai-2-27B.md](DGX-Spark-128GB/DGX-Spark-Bonsai-2-27B.md) — PQ2_0 @ 262k q8/q8 (PTQ1_0 A/B) |
| M1 Ultra Mac Studio (64 GB) | Metal | ⚠️ Untested (researched 2026-09-18) | [M1-Ultra-Studio-Bonsai-2-27B.md](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Bonsai-2-27B.md) — PQ2_0 @ 262k q8/q8 (PTQ1_0 A/B) |
| Windows RTX 3090 (WSL2) (24 GB) | CUDA (sm_86) | ⚠️ Untested (researched 2026-09-18) | [Windows-RTX3090-Bonsai-2-27B.md](Win-RTX3090-24GB/Windows-RTX3090-Bonsai-2-27B.md) — PQ2_0 @ 131k q8/q8 (PTQ1_0 A/B) |
| AMD 7900 XTX (24 GB) | HIP / ROCm | ⚠️ Untested (researched 2026-09-18) | [7900-XTX-Bonsai-2-27B.md](AMD-7900-XTX/7900-XTX-Bonsai-2-27B.md) — PQ2_0 @ 131k q8/q8 (Vulkan incomplete) |

### Qwen3-Coder-Next (2026-02)

[Qwen3-Coder-Next](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) is Qwen’s **80B-A3B** coding MoE (3B active, arch `qwen3next`, native **262k**, Apache 2.0). **Non-thinking** (no `<think>` blocks). Dual RTX downloads **one** sharded pack: **UD-Q6_K_XL** (~73 GB) on **one** 96 GB card. Official sampling **temp 1.0 / top_p 0.95 / top_k 40 / min_p 0.01**. Need a fresh turboquant (`qwen3next`). The other card can still run the tested [Qwen3.8 primary](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md).

| Machine | Backend | Status | Coder-Next guide |
| --- | --- | --- | --- |
| Dual RTX 6000 Pro Max-Q (192 GB) | CUDA | ⚠️ Untested (researched 2026-09-20) | [Dual-RTX6000-Qwen3-Coder-Next.md](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3-Coder-Next.md) — Q6 @ 262k q8/q8 |

### Muse Glimmer 1.5 30B (2026-12) & Muse Glimmer 1.0 (2026-08)

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (December 2026, Apache 2.0, arch `muse-glimmer`) keeps the 29.6B dense VLM backbone (52 layers: 39 SWA-2048 + 13 global, 2 KV heads) and upgrades native context to **1M+ (`1,048,576`)**, adds video input (`#35153`), replaces `reasoning_strength` with **`reasoning_effort`** (`low`/`medium`/`high`/`xhigh`, default `xhigh`; thinking still cannot be switched off), and pairs with **DFlash-2** (`--spec-type draft-dflash2`) on upstream llama.cpp **`master` `b13499` (`79513e8`+)**.

| Machine | Backend | Status | Muse Glimmer guide |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell Max-Q (96 GB, Forge GPU 2) | CUDA (sm_120) | ✅ **Tested** (2026-12-18, `b13499`) | [Dual-RTX6000-Muse-Glimmer-1.5.md](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) — Uncensored `Q8_0` + DFlash-2 `n=7` + BF16 vision @ `4×1M` (284.6 t/s agg; `8×512K` @ 328.3 t/s, `1×1M` solo up to 166.8 t/s) |
| DGX Spark Founders Edition (128 GB) | CUDA (GB10 `sm_121`) | ⚠️ Untested (ported 2026-12-20) | [DGX-Spark-Muse-Glimmer-1.5.md](DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md) — Uncensored `Q8_0` + DFlash-2 `Q8_0` `n=7` + BF16 vision @ `2×1M` (~52.0 GiB est.; `4×1M` & `Q6_K` alts) |
| M1 Ultra Mac Studio (64 GB; also M1/M2 Max) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-Ultra-Studio-Muse-Glimmer-1.5.md](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md) — Uncensored `Q8_0` + BF16 vision @ `1×512K` (~36.5 GiB est.; optional DFlash-2 `Q8_0` & `Q6_K` alts) |
| M1 Max MacBook Pro (64 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md) — Uncensored `Q6_K` + BF16 vision @ `1×512K` (~30.1 GiB est.; optional DFlash-2 `Q8_0` & `Q8_0` alts) |
| MacBook Pro M5 (48 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M5-MacBook-Pro-Muse-Glimmer-1.5.md](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md) — Uncensored `Q6_K` + BF16 vision @ `1×256K` (~28.1 GiB est.; optional DFlash-2 `Q8_0`, OpenAI Enterprise work-laptop guardrail) |
| MacBook Pro M1 Pro (32 GB) | Metal | ⚠️ Untested (ported 2026-12-20) | [M1-MacBook-Pro-Muse-Glimmer-1.5.md](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md) — Uncensored `Q4_K_M` text-only @ `1×128K` (~18.0 GiB est.) |
| Windows RTX 3090 (WSL2, 24 GB) | CUDA (sm_86) | ⚠️ Untested (ported 2026-12-20) | [Windows-RTX3090-Muse-Glimmer-1.5.md](Win-RTX3090-24GB/Windows-RTX3090-Muse-Glimmer-1.5.md) — Uncensored `Q4_K_M` + `DFlash-2 Q4_0` + `--no-mmproj-offload` @ `1×128K` (~19.5 GiB est.) |
| Windows RTX 4090 (WSL2, 24 GB) | CUDA (sm_89) | ⚠️ Untested (ported 2026-12-20) | [Windows-RTX4090-Muse-Glimmer-1.5.md](Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md) — Uncensored `Q4_K_M` + `DFlash-2 Q4_0` + `--no-mmproj-offload` @ `1×128K` (~19.5 GiB est.) |
| AMD RX 7900 XTX (24 GB) | Linux Vulkan | ⚠️ Untested (ported 2026-12-20) | [7900-XTX-Muse-Glimmer-1.5.md](AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md) — Uncensored `Q4_K_M` + `--no-mmproj-offload` @ `1×128K` (~18.0 GiB est.; optional `DFlash-2 Q4_0`) |
| RTX 5070 Ti (16 GB, WSL2/Ubuntu) | CUDA (sm_120) | ⚠️ Untested (ported 2026-12-20) | [Windows-RTX5070Ti-Muse-Glimmer-1.5.md](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md) — Uncensored `IQ3_S` + `--no-mmproj-offload` @ `1×64K` (~13.2 GiB est.) |
| Dual RTX 6000 Pro Max-Q (192 GB) | CUDA | ⚠️ Untested (1.0, researched 2026-08-14) | [Dual-RTX6000-Muse-Glimmer.md](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) — Muse 1.0 Q8 @ 131k q8/q8 |

## Hardware Configurations Included

**Tested** = run on the physical hardware by the maintainer. **Untested** = best-effort config from model size + llama.cpp options (including remaining Qwen3.8 ports); figures are estimates pending community reports.

| Hardware | Memory | Backend | Model | Tested | Guide |
| --- | --- | --- | --- | --- | --- |
| Jetson Orin Nano Super | 8 GB | CUDA (sm_87) | [Gemma 4 E2B Q4_K_S](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) (16k q8/q8) | ✅ Tested | [guide](Jetson-Orin-Nano-Super/Jetson-Orin-Gemma4-E2B.md) |
| Jetson Orin Nano Super | 8 GB | CUDA (sm_87) | [LFM2.5-2.6B Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) (64k q8/q8 Pi agent) | ✅ Tested | [guide](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md) |
| Jetson Orin Nano Super | 8 GB | CUDA (sm_87) | [MiniCPM5-2B Q8_0](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/tree/main) (32k q8/q8, PRIMARY think off) | ⚠️ Untested | [guide](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md) |
| M4 Mac Mini | 16 GB | Metal | [Gemma 4 E2B Q4_K_S](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) (recommended) | ⚠️ Untested | [guide](M4-Mac-Mini-16GB/M4-Mac-Mini-Gemma-4-E2B.md) |
| M4 Mac Mini (experimental) | 16 GB | Metal | [Qwen3.6-35B-A3B UD-IQ2_M](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) (tight, turbo2 V, ~8k start) | ⚠️ Untested | [guide](M4-Mac-Mini-16GB/M4-Mac-Mini-Qwen3.6.md) |
| M2 Mac Mini | 16 GB | Metal | [Gemma 4 E2B Q4_K_S](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) (recommended) | ⚠️ Untested | [guide](M2-Mac-Mini-16GB/M2-Mac-Mini-Gemma-4-E2B.md) |
| M2 Mac Mini (experimental) | 16 GB | Metal | [Qwen3.6-35B-A3B UD-IQ2_M](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) (tight, turbo2 V, ~8k start) | ⚠️ Untested | [guide](M2-Mac-Mini-16GB/M2-Mac-Mini-Qwen3.6.md) |
| AMD 7900 XTX | 24 GB | Vulkan | [Qwen3.6-27B IQ4_NL](https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF) (tight) | ✅ Tested | [guide](AMD-7900-XTX/7900-XTX-Qwen3.6-27b.md) |
| AMD 7900 XTX | 24 GB | Vulkan | [Qwen3.6-35B-A3B IQ4_XS](https://huggingface.co/byteshape/Qwen3.6-35B-A3B-MTP-GGUF) | ✅ Tested | [guide](AMD-7900-XTX/7900-XTX-Qwen3.6-35b-a3b.md) |
| AMD 7900 XTX | 24 GB | HIP / ROCm | [Ternary Bonsai 2 27B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) (131k q8/q8; **PrismML fork**, not Vulkan) | ⚠️ Untested | [guide](AMD-7900-XTX/7900-XTX-Bonsai-2-27B.md) |
| AMD 7900 XTX | 24 GB | Vulkan | [Muse Glimmer 1.5 30B Uncensored Q4_K_M](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (`1×128K` q8/q8, `--no-mmproj-offload`, optional `DFlash-2 Q4_0`, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md) |
| AMD 7900 XTX | 24 GB | Vulkan | [Qwen4-35B-A3B Uncensored v6 AD-IQ3_S](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` (`1×64K` q8/q8, `--no-mmproj-offload`, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md) |
| AMD 7900 XTX | 24 GB | Vulkan | [Inkling 2 Mini UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (128000 q8/q8, one slot, llama.cpp **master**) | ⚠️ Untested | [guide](AMD-7900-XTX/7900-XTX-Inkling-2-Mini.md) |
| MacBook Air M4 | 24 GB | Metal | [Qwen3.6-35B-A3B UD-IQ4_NL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) (MoE, turbo2 V, 61k ctx) | ✅ Tested | [guide](M4-MacBook-Air-24GB/M4-MacBook-Air-Qwen3.6.md) |
| Windows RTX 3090 (WSL2) | 24 GB | CUDA (sm_86) | [LFM2.5-2.6B Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) (128k q8/q8, **FA on**, no `FA_ALL_QUANTS`) | ⚠️ Untested | [guide](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) |
| Windows RTX 3090 (WSL2) | 24 GB | CUDA (sm_86) | [Ternary Bonsai 2 27B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) (131k q8/q8; PTQ1_0 A/B; **PrismML fork**) | ⚠️ Untested | [guide](Win-RTX3090-24GB/Windows-RTX3090-Bonsai-2-27B.md) |
| Windows RTX 3090 (WSL2) | 24 GB | CUDA (sm_86) | [Muse Glimmer 1.5 30B Uncensored Q4_K_M](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + `DFlash-2 Q4_0` (`1×128K` q8/q8, `--no-mmproj-offload`, llama.cpp **master** `055a5ff`; no-HF-account downloads) | ⚠️ Untested | [guide](Win-RTX3090-24GB/Windows-RTX3090-Muse-Glimmer-1.5.md) |
| Windows RTX 3090 (WSL2) | 24 GB | CUDA (sm_86) | [Qwen4-35B-A3B Uncensored v6 AD-IQ3_S](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` (`1×64K` q8/q8, `--no-mmproj-offload`, `--lazy-mode off`, llama.cpp **master** `055a5ff`; `1×128K`, `AD-IQ2_XS` `2×128K`, hybrid `AD-IQ4_XS` alts; no-HF-account downloads) | ⚠️ Untested | [guide](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) |
| Windows RTX 3090 (WSL2) | 24 GB | CUDA (sm_86) | [Inkling 2 Mini Uncensored AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) + DSpark `n=3` (2×64k private q8/q8 + vision, llama.cpp **master** b12843; `1×128k`/`2×128k`/`1×256k` & `AD-Q5_K`/`AD-IQ4_XS` presets) | ⚠️ Untested | [guide](Win-RTX3090-24GB/Windows-RTX3090-Inkling-2-Mini.md) |
| Windows RTX 4090 (WSL2) | 24 GB | CUDA | [Qwen3.6-27B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/main) (96k q8/q8 Pi agent) | ✅ Tested | [guide](Win-RTX4090-24GB/Windows-RTX4090-Qwen3.6.md) |
| Windows RTX 4090 (WSL2) | 24 GB | CUDA (sm_89) | [Muse Glimmer 1.5 30B Uncensored Q4_K_M](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + `DFlash-2 Q4_0` (`1×128K` q8/q8, `--no-mmproj-offload`, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md) |
| Windows RTX 4090 (WSL2) | 24 GB | CUDA (sm_89) | [Qwen4-35B-A3B Uncensored v6 AD-IQ3_S](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` (`1×64K` q8/q8, `--no-mmproj-offload`, `--lazy-mode off`, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md) |
| Windows RTX 4090 (WSL2) | 24 GB | CUDA (sm_89) | [Inkling 2 Mini UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (98304 q8/q8, one slot, llama.cpp **master**) | ⚠️ Untested | [guide](Win-RTX4090-24GB/Windows-RTX4090-Inkling-2-Mini.md) |
| ASUS GeForce RTX 5070 Ti (WSL2/Ubuntu) | 16 GB GDDR7 | CUDA (sm_120) | [Muse Glimmer 1.5 30B Uncensored IQ3_S](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (`1×64K` q8/q8, `--no-mmproj-offload`, ~2.7 GiB free, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md) |
| ASUS GeForce RTX 5070 Ti (WSL2/Ubuntu) | 16 GB GDDR7 | CUDA (sm_120) | [Qwen4-35B-A3B Uncensored v6 AD-IQ2_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` (`1×32K` q8/q8, `--no-mmproj-offload`, ~2.6 GiB free, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md) |
| ASUS GeForce RTX 5070 Ti (WSL2) | 16 GB GDDR7 | CUDA (sm_120) | [Inkling 2 Mini Uncensored AD-IQ3_S](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (1×64k q8/q8 all-GPU, `--no-mmproj-offload`, llama.cpp **master** b12843; DSpark `n=3` & 4-bit `-ot` tail-offload presets up to `1×128k`/`2×64k`) | ⚠️ Untested | [guide](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Inkling-2-Mini.md) |
| ASUS GeForce RTX 5070 Ti (Ubuntu Pro) | 16 GB GDDR7 | CUDA (sm_120) | [Inkling 2 Mini Uncensored AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) hybrid `-ot` tail `18–23` (1×64k q8/q8, 2.38 GiB free for single-GPU desktop/VS Code/Cline, `--no-mmproj-offload`, **master** b12843; `AD-IQ4_XS` 3.18 GiB free/DSpark/`2×64k` & all-GPU `AD-IQ3_XXS` alts) | ⚠️ Untested | [guide](Win-RTX5070Ti-16GB/Ubuntu-RTX5070Ti-Inkling-2-Mini.md) |
| Windows RTX 4090 (WSL2) | 24 GB | CUDA (sm_89) | [LFM2.5-2.6B Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) (128k q8/q8, **FA on**, `--no-mmap`) | ⚠️ Untested | [guide](Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md) |
| MacBook Pro M5 | 48 GB | Metal | [Qwen3.6-27B UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/main) (196k ctx) | ✅ Tested | [guide](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.6.md) |
| MacBook Pro M5 | 48 GB | Metal | [Qwen3.8-27B UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) (196k q8/q8, ported from 3.6) | ⚠️ Untested | [guide](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) |
| MacBook Pro M5 | 48 GB | Metal | [Muse Glimmer 1.5 30B Uncensored Q6_K](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + BF16 vision (`1×256K` q8/q8, optional `DFlash-2 Q8_0`, llama.cpp **master** `055a5ff`; OpenAI Enterprise work-laptop guardrail) | ⚠️ Untested | [guide](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md) |
| MacBook Pro M5 | 48 GB | Metal | [Qwen4-35B-A3B Uncensored v6 AD-IQ3_S](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` (`1×64K` q8/q8, `--no-mmproj-offload`, llama.cpp **master** `055a5ff`; OpenAI Enterprise work-laptop guardrail) | ⚠️ Untested | [guide](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md) |
| MacBook Pro M5 | 48 GB | Metal | [Inkling 2 Mini Uncensored AD-Q5_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (2×128k q8/q8, ubatch 256 on stock **master** b12843 pre-#32808; `AD-Q4_K`/`AD-Q6_K` & DSpark `n=3` A/B; post-#32808 `2×256k`/`4×128k`/`1×512k`) | ⚠️ Untested | [guide](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Inkling-2-Mini.md) |
| MacBook Pro M1 Pro | 32 GB | Metal | [Muse Glimmer 1.5 30B Uncensored Q4_K_M](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (text-only `1×128K` q8/q8, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md) |
| MacBook Pro M1 Pro | 32 GB | Metal | [Inkling 2 Mini UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (131072 q8/q8, one slot, llama.cpp **master**) | ⚠️ Untested | [guide](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Inkling-2-Mini.md) |
| RTX PRO 5000 Blackwell (Forge GPU 1) | 48 GB (48935 MiB) | CUDA (sm_120) | Qwen3.8-27B RVN Q8_0 + mmproj (262k q8/q8, `CUDA_VISIBLE_DEVICES=1`; blower cap 270 W) | ⚠️ Untested | [guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) |
| RTX PRO 5000 Blackwell (Forge GPU 1) | 48 GB (48935 MiB) | CUDA (sm_120) | [Qwen4-35B-A3B Uncensored v6 AD-Q5_K_M](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + built-in `MTP n=1` + BF16 vision (`4×192K` private q8/q8, `--lazy-mode off`, llama.cpp **master** `055a5ff`, `CUDA_VISIBLE_DEVICES=1`, port 8090, 270 W cap; `4×128K`/`2×384K`/`1×1M` @ 211.0 t/s & `AD-Q6_K`/`Q8_0` alts) | ✅ Tested | [guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) |
| RTX PRO 5000 Blackwell (Forge GPU 1) | 48 GB (48935 MiB) | CUDA (sm_120) | [Inkling 2 Mini Uncensored AD-Q6_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) + DSpark `n=5` (4×128k private q8/q8, llama.cpp **master** b12843, `CUDA_VISIBLE_DEVICES=1`, ubatch 512; `4×192k`/`2×256k`/`1×512k` presets + squad blueprint) | ✅ Tested | [guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md) |
| RTX PRO 6000 Blackwell Max-Q (Forge GPU 2) | 96 GB (97887 MiB) | CUDA (sm_120) | [NemoChonk Nano 95B-A7B Uncensored MXFP4_MOE](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) + BF16 vision (`4×1M` private q8/q8, llama.cpp **master** `055a5ff`, `CUDA_VISIBLE_DEVICES=2`, port 8091; `8×512K` @ 561.7 t/s/`8×256K`/`4×512K`/`2×1M`/`1×1M` `f16` KV @ 146.1 t/s) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) |
| RTX PRO 6000 Blackwell Max-Q (Forge GPU 2) | 96 GB (97887 MiB) | CUDA (sm_120) | [Qwen4-35B-A3B Uncensored v6 Q8_0](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + built-in `MTP n=1` + BF16 vision (`4×512K` private q8/q8, `--lazy-mode off`, llama.cpp **master** `055a5ff`, `CUDA_VISIBLE_DEVICES=2`, port 8088; `8×256K` @ 579.5 t/s/`2×1M`/`1×1M` @ 247.6 t/s & `AD-Q6_K`/`AD-Q5_K_M` alts) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) |
| RTX PRO 6000 Blackwell Max-Q (Forge GPU 2) | 96 GB (97887 MiB) | CUDA (sm_120) | [Muse Glimmer 1.5 30B Uncensored Q8_0](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + DFlash-2 `Q8_0` `n=7` + BF16 vision (4×1M private q8/q8, llama.cpp **master** b13499, `CUDA_VISIBLE_DEVICES=2`, port 8086; `4×512K`/`8×512K` @ 328.3 t/s/`2×1M`/`1×1M` @ 166.8 t/s & `Q6_K` alts) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) |
| RTX PRO 6000 Blackwell Max-Q (Forge GPU 2) | 96 GB (97887 MiB) | CUDA (sm_120) | [Inkling 2 Mini Uncensored AD-Q6_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) + DSpark `n=3` (4×512k private q8/q8, llama.cpp **master** b12843, `CUDA_VISIBLE_DEVICES=2`, ubatch 512; `8×256k`/`2×1M`/`1×1M` presets + `Q8_0` alt) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md) |
| M1 Max MacBook Pro | 64 GB | Metal | [Muse Glimmer 1.5 30B Uncensored Q6_K](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + BF16 vision (`1×512K` q8/q8, optional `DFlash-2 Q8_0`, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md) |
| M1 Max MacBook Pro | 64 GB | Metal | [Qwen4-35B-A3B Uncensored v6 AD-IQ3_S](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` + BF16 vision (`1×256K` q8/q8, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md) |
| M1 Max MacBook Pro | 64 GB | Metal | [NemoChonk Nano 95B-A7B Uncensored IQ2_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) + BF16 vision (`1×128K` q8/q8, AC power recommended, llama.cpp **master** `055a5ff`) | ⚠️ Untested | [guide](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md) |
| M1 Max Mac Studio | 64 GB | Metal | [Inkling 2 Mini Uncensored AD-Q6_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (2×128k q8/q8, ubatch 256 on stock **master** b12843 pre-#32808; `AD-Q4_K` & DSpark `n=3` A/B; post-#32808 `2×256k`/`4×128k`/`1×1M`) | ⚠️ Untested | [guide](M1-Max-Studio-64GB/M1-Max-Studio-Inkling-2-Mini.md) |
| M1 Ultra Mac Studio | 64 GB | Metal | [Muse Glimmer 1.5 30B Uncensored Q8_0](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + BF16 vision (`1×512K` q8/q8, optional `DFlash-2 Q8_0`, llama.cpp **master** `055a5ff`; also 64 GB M1/M2 Max) | ⚠️ Untested | [guide](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md) |
| M1 Ultra Mac Studio | 64 GB | Metal | [Qwen4-35B-A3B Uncensored v6 AD-Q4_K_M](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` + BF16 vision (`1×128K` q8/q8, llama.cpp **master** `055a5ff`; also 64 GB M1/M2 Max) | ⚠️ Untested | [guide](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Qwen4-35B-A3B.md) |
| M1 Ultra Mac Studio | 64 GB | Metal | [NemoChonk Nano 95B-A7B Uncensored IQ2_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) + BF16 vision (`1×128K` q8/q8 safe baseline, llama.cpp **master** `055a5ff`; also 64 GB M1/M2 Max; `1×256K`/`2×128K`/`1×512K` & `UD-IQ3_XXS` alts; Grok/Gemini tuning + no-HF-account downloads) | ⚠️ Untested | [guide](M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) |
| M1 Ultra Mac Studio | 64 GB | Metal | [Ternary Bonsai 2 27B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) (262k q8/q8; PTQ1_0 A/B; **PrismML fork**) | ⚠️ Untested | [guide](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Bonsai-2-27B.md) |
| M1 Ultra Mac Studio | 64 GB | Metal | [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (1048576 q8/q8, one slot, llama.cpp **master**) | ⚠️ Untested | [guide](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Inkling-2-Mini.md) |
| M2 Max Mac Studio | 64 GB | Metal | [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (1048576 q8/q8, one slot, llama.cpp **master**) | ⚠️ Untested | [guide](M2-Max-Studio-64GB/M2-Max-Studio-Inkling-2-Mini.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Muse Glimmer 1.5 30B Uncensored Q8_0](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) + `DFlash-2 Q8_0` + BF16 vision (`2×1M` private q8/q8, llama.cpp **master** `055a5ff`, `sm_121`; `4×1M` & `Q6_K` alts) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Qwen4-35B-A3B Uncensored v6 Q8_0](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) + Repair LoRA + `MTP n=1` + BF16 vision (`2×512K` private q8/q8, llama.cpp **master** `055a5ff`, `sm_121`; `1×1M` & `AD-Q5_K_M` `4×512K` alts) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [NemoChonk Nano 95B-A7B Uncensored MXFP4_MOE](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) + BF16 vision (`2×1M` private q8/q8, llama.cpp **master** `055a5ff`, `sm_121`; `1×1M` `f16` KV, `4×1M`, `4×512K` presets; Grok/Gemini tuning + no-HF-account downloads) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Qwen3.6-27B UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/main) | ✅ Tested | [guide](DGX-Spark-128GB/DGX-Spark-Qwen3.6.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Qwen3.8-27B UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) (262k q8/turbo4, ported from 3.6) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [LFM2.5-2.6B Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) (128k q8/q8, **FA on**; GB10 `"121"`, not the Jetson/3090 cmake) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Ternary Bonsai 2 27B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) (262k q8/q8; PTQ1_0 A/B; **PrismML fork**) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-Bonsai-2-27B.md) |
| DGX Spark Founders Edition | 128 GB | CUDA (GB10) | [Inkling 2 Mini Uncensored AD-Q6_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) + DSpark `n=3` (4×512k private q8/q8 + vision, llama.cpp **master** b12843, `sm_121`; `AD-Q4_K` 273 GB/s speed alt, `2×1M`/`2×512k`/`1×1M`/`8×256k` presets) | ⚠️ Untested | [guide](DGX-Spark-128GB/DGX-Spark-Inkling-2-Mini.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | [Qwen3.6-27B UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/tree/main) (262k q8/q8 Pi agent) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.6.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | [Qwen3.8-27B UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) (262k q8/q8 Pi agent) | ✅ Tested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | Localmaxing (one per card): 2× [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main), or 27B + [Coder-30B](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/main) / [35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | ✅ Load+decode (2× Q6) | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | [Qwen3-Coder-Next UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/tree/main) (80B-A3B, 262k q8/q8, one card) | ⚠️ Untested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3-Coder-Next.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | [Muse Glimmer 30B UD-Q8_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/tree/main) (131k q8/q8, DFlash optional) | ⚠️ Untested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) |
| Dual RTX 6000 Pro Max-Q | 192 GB | CUDA | [Ternary Bonsai 2 27B PQ2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/main) (262k q8/q8; PTQ1_0 A/B; **PrismML fork**) | ⚠️ Untested | [guide](Dual-RTX6000-192GB/Dual-RTX6000-Bonsai-2-27B.md) |
| Forge Trinity (RTX Pro 2000 16 GB + 2× RTX Pro 6000 Max-Q 96 GB) | 208 GB | CUDA (sm_120) | One server each: [LFM2.5-2.6B Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/tree/main) on the 16 GB card (128k); [Qwen3.8-27B UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) and [Qwen3-Coder-Next UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/tree/main) on one 96 GB card each | ⚠️ Untested | [guide](Forge-Trinity/Forge-Trinity.md) |

## Quick Start

1. Find your row in the table. Open that guide — it is the daily recipe (download, cmake, `llama-server`, Pi `models.json`).
2. If you have not built the engine yet, do prerequisites in [`local-setup.md`](local-setup.md), then use **that guide’s** cmake (backend/arch live there).
3. Copy the guide’s `models.json` to **`~/.pi/agent/models.json`**. Match `contextWindow` to `--ctx-size` and `maxTokens` to `--n-predict`. [Agentic harnesses](agentic-harnesses.md).

**How to read a hardware guide:** pin table at the top → Download → Build → PRIMARY command → Confirm → Pi JSON → this-box fallbacks. Essays (GGUF names, flag encyclopedia, Pi theory) live in `local-setup.md`, `llama-cpp-turboquant.md`, and `agentic-harnesses.md`. Qwen3.6 and Qwen3.8 are **siblings** on the same machine, not replacements. Dual RTX **Localmaxing** is the second-card recipe (one `llama-server` per GPU), not a replacement for the Q8 primary. **Qwen3-Coder-Next** is a Dual RTX one-card coding MoE (Q6 primary; ⚠️ untested), not a drop-in for the 27B Q8 host. **Ternary Bonsai 2** is a Dual RTX / DGX Spark / M1 Ultra / RTX 3090 / 7900 XTX experiment on a **second engine** (PrismML fork), not a drop-in for turboquant. On the 7900 XTX it is **HIP**, not the Qwen Vulkan build.

Your hardware is not in the table, or you want to test and graduate an `⚠️ Untested` guide on your own hardware? Point your AI coding assistant at [`.aug/AGENTS.md`](.aug/AGENTS.md) (or use [`ai-assisted-setup.md`](ai-assisted-setup.md) in a web chat). New to the words? [Glossary](glossary.md). Multi-agent / Tavily: [Pi Coding Agent graphs](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md).

> **Note on "offline":** the model never phones home. Hardware guides default to **`--host 127.0.0.1`** (loopback only). Use `0.0.0.0` only on a trusted LAN when you deliberately expose the server (no auth). See [Common Best Practices](local-setup.md#5-common-best-practices).

## Documentation

- **[`.aug/AGENTS.md`](.aug/AGENTS.md)**: shared, model-agnostic AI collaboration harness (replaces the old monolithic prompt — covers new hardware setup, graduating `⚠️ Untested` guides with live benchmarks, hardware/storage safety gates, and future local-AI tracks)
- **[`ai-assisted-setup.md`](ai-assisted-setup.md)**: quick copy-paste starters for coding agents and web chats (prefer **Gemini** or **Grok**) pointing into `.aug/AGENTS.md`
- **[`local-setup.md`](local-setup.md)**: prerequisites, clone & build, model catalog, [GGUF quant naming + Q4–Q8 ladder](local-setup.md#understanding-gguf-quants-why-so-many-files), download, `models.json` integration
- **[`llama-cpp-turboquant.md`](llama-cpp-turboquant.md)**: deep dive into fork internals, TurboQuant tiers, and a flag-by-flag `llama-server` reference (with a key-learnings TL;DR)
- **[`agentic-harnesses.md`](agentic-harnesses.md)**: Pi / OpenClaw / Hermes, ranked for local use, and how to connect them
- **[`_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md`](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)**: Pi workflows/graphs, Tavily, and the example [`search-topic-research`](_Pi-Coding-Agent-Graphs/example-skills/search-topic-research/) skill
- **[`glossary.md`](glossary.md)**: plain-language terms + curated further reading
- **Hardware guides**: exact per-machine build flags and `llama-server` command (linked in the table above)

```text
Autarkic-LLM/
├── README.md
├── .aug/                           # Shared model-agnostic AI harness (AGENTS.md, SOUL.md, CONVENTIONS.md, protocols/, architectures/, plans/)
├── ai-assisted-setup.md            # Quick starter prompts pointing into .aug/AGENTS.md
├── local-setup.md                  # Prerequisites, GGUF names, catalog, download
├── llama-cpp-turboquant.md         # Fork deep dive + full flag reference
├── agentic-harnesses.md            # Pi / OpenClaw / Hermes
├── _Pi-Coding-Agent-Graphs/
│   ├── pi-coding-agent-graphs.md
│   └── example-skills/search-topic-research/
├── glossary.md
├── AMD-7900-XTX/                   # Vulkan Qwen3.6 MTP (tested) · Muse 1.5 / Qwen4 / Inkling 2 Mini Vulkan untested · Bonsai 2 HIP untested
├── DGX-Spark-128GB/                # 3.6 tested · NemoChonk Nano / Muse 1.5 / Qwen4 / 3.8 / LFM2.5 / Bonsai 2 / Inkling 2 Mini untested
├── Dual-RTX6000-192GB/             # 3.6 + 3.8 + Inkling 2 Mini + Muse Glimmer 1.5 + Qwen4-35B-A3B + NemoChonk Nano tested · Localmaxing · Coder-Next / Muse 1.0 / Bonsai 2 untested
├── Forge-Trinity/                  # RTX Pro 2000 16 GB + 2× RTX Pro 6000 Max-Q · LFM2.5 + Qwen3.8 + Coder-Next untested
├── RTX-PRO-5000-48GB/              # Qwen3.8 Q8 @ 262k untested · Inkling 2 Mini + Qwen4-35B-A3B tested · 5000 power cap
├── M5-MacBook-Pro-48GB/            # 3.6 tested · Muse 1.5 / Qwen4 / 3.8 / Inkling 2 Mini Metal untested (OpenAI Enterprise guardrail on M5)
├── M1-MacBook-Pro-32GB/            # Muse 1.5 / Inkling 2 Mini Metal untested
├── M1-Max-MacBook-Pro-64GB/        # Muse 1.5 / Qwen4 / NemoChonk Nano Metal untested (400 GB/s 64 GB laptop)
├── M1-Max-Studio-64GB/             # Inkling 2 Mini Metal untested (1M q8/q8)
├── M1-Ultra-Studio-64GB/           # NemoChonk Nano / Muse 1.5 / Qwen4 / Bonsai 2 / Inkling 2 Mini Metal untested (covers 64 GB M1/M2 Max)
├── M2-Max-Studio-64GB/             # Inkling 2 Mini Metal untested (1M q8/q8)
├── M4-MacBook-Air-24GB/
├── M4-Mac-Mini-16GB/
├── M2-Mac-Mini-16GB/
├── Win-RTX3090-24GB/               # WSL2 · Qwen4 / Muse 1.5 / LFM2.5 / Bonsai 2 / Inkling 2 Mini untested
├── Win-RTX4090-24GB/               # WSL2 · Qwen3.6 tested · Qwen4 / Muse 1.5 / LFM2.5 / Inkling 2 Mini untested
├── Win-RTX5070Ti-16GB/             # RTX 5070 Ti 16 GB · Muse 1.5 / Qwen4 / Inkling 2 Mini untested
└── Jetson-Orin-Nano-Super/         # Gemma 4 E2B tested · LFM2.5 tested (64k) · MiniCPM5-2B untested
```

**Paths:** Linux/macOS/Jetson guides use `~/Documents/AIML/models` and `~/Documents/GitHub/`. **Forge / Dual RTX 6000** stores weights at `/data/AIML/models` and new engine builds at `/data/AIML/` (fast secondary NVMe; legacy builds in `~/Documents/GitHub/`). **Windows is WSL2** (`~/AIML`, `~/GitHub`). Any path works if `--model` and `--local-dir` match — always ask/confirm your target drive before downloading or building.

This repository is intentionally pragmatic. Settings for **Tested** hardware have been validated on the physical machine; **Untested** configs are careful starting points and may need tuning. Corrections and results are welcome via issues/PRs.

**Last Updated:** 2026-12-20 (Added tested RTX PRO 6000 NemoChonk Nano 95B-A7B guide plus ⚠️ untested rollout across M5 48 GB, M1 Max MBP 64 GB, M1 Ultra 64 GB, M1 Pro 32 GB, DGX Spark 128 GB, RTX 3090/4090/5070 Ti, and AMD 7900 XTX on `llama.cpp` `055a5ff`)  
**Maintained by:** August Sturm  
**License:** see [LICENSE](LICENSE)

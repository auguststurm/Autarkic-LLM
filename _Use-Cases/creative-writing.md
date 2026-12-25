# Creative Writing & Screenwriting — Local Model Rankings & Guide

Creative writing, short stories, episodic scripts, and screenplays reward five traits that differ sharply from coding benchmarks: natural subtext-driven dialogue, low "AI slop" (clichés and melodramatic phrasing), low refusal rates on mature or gritty drama, reliable multi-act continuity, and controllable reasoning (high for outlining, off or low for prose and dialogue).

## Quick Picks (TL;DR)

- **Best Overall Writer (192 GB / 2×96 GB):** **GLM-5.3-Flash** (`Ablit EXL3 4bpw`, TensorFold) — top-15 worldwide on EQ-Bench Creative Writing v3 (`1,975.1` Elo, `16.43` rubric, `3.05` repetition) with thinking off by default.
- **Best Single-GPU Fiction & Script Writer (48–96 GB):** **Muse Glimmer 30B (1.0) Heretic** (`darkc0de Q8_0` + DFlash-2 `Q8_0`) — strong low-slop prose voice (`1,804.6` Elo, `12.35` slop) at 105–280 t/s solo.
- **Best Single-GPU Structural Architect (48–96 GB):** **NemoChonk Nano 95B-A7B Uncensored** (`MXFP4_MOE`) — 95.2B total params and 1M context for multi-act continuity, beat sheets, and constraint tracking.
- **Best Fast Drafter & Budget Choice (16–24 GB+):** **Qwen4-35B-A3B Uncensored** — toggleable thinking (`off` for snappy dialogue, `high` for outlines) and native 1M context.

---

## Ranked Local Models (In This Repository)

Ranked for creative fiction, episodic writing, and film scripts. All single-card models below run on upstream `llama.cpp`; GLM-5.3-Flash runs on TensorFold.

| Rank | Model (Repo Pin) | Size / Active | Native Context | Thinking Off / Low? | Creative Writing Signal | Best Writing Role | Hardware Guides |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| **1** | **GLM-5.3-Flash** (`Mia-AiLab EXL3 4bpw Ablit`) | 320B / 18B MoE | 1M | **Yes** (off by default) | **1,975.1 Elo** EQ-Bench CW v3 (`ox-alpha`, #14/149); **16.43** rubric; **9.83** slop; **3.05** rep; **79.9** Longform | **Best overall writer:** dialogue, subtext, pacing, and full-script drafts | [Dual RTX 6000 (⚠️ Untested)](../Dual-RTX6000-192GB/Dual-RTX6000-GLM-5.3-Flash-TensorFold.md) |
| **2** | **Muse Glimmer 30B (1.0) Heretic** (`bartowski/darkc0de Q8_0` + DFlash-2) | 29.6B dense | 131K *(262K ext)* | **Low** (`reasoning_strength: "low"`) | **1,804.6 Elo** EQ-Bench CW v3 (#30/149); **12.35** low slop; **KL 0.0743** vs. BF16; zero dark-fiction refusals | **Best single-GPU prose & dialogue:** short stories, noir, episodic scenes, trailer scripts | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md) |
| **3** | **NemoChonk Nano 95B-A7B Uncensored** (`MXFP4_MOE`) | 95.2B / 6.7B MoE | 1M | **Low** (`low`/`high`/`max`) | 95B world knowledge; strong multi-act continuity and strict constraint tracking; needs explicit voice direction | **Best single-GPU showrunner / architect:** beat sheets, world bibles, multi-act continuity checks | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-NemoChonk-Nano.md) · [DGX Spark](../DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) · [M1 Ultra](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) |
| **4** | **Qwen4-35B-A3B Uncensored** (v6 `Q8_0` / `AD-Q5_K_M` + Repair LoRA) | 35B / 3B MoE + 20B PLE | 1M | **Yes** (`off`/`low`/`high`/`xhigh`) | Stock **1,660 Elo** ToneBench (drier prose); very fast decode; switches cleanly between outlining and drafting | **Best fast drafter & sub-48 GB all-rounder:** outline at `high`, punch up dialogue at `off` | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) · [RTX 4090](../Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md) · [RTX 3090](../Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) |
| **5** | **Qwen3.8-27B** (`RVN` / `ressl-uncensored Q8_0`) | 27B dense | 262K | **Yes** (`--reasoning off`) | **1,670.1 Elo** EQ-Bench CW v3 (#45/149); **12.12** slop; steady dense voice without MoE routing jitter | **Steady dense fallback:** predictable tone and strong base for writing fine-tunes | [Dual RTX 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) · [RTX PRO 5000](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) · [M5 48 GB](../M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) |
| **6** | **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` / `Q6_K` + DFlash-2) | 29.6B dense | 1M+ | **Low** (`reasoning_effort: "low"`) | Pivoted heavily toward coding and agents; noticeably drier prose than Muse 1.0, but strong vision/video | **Visual & storyboard partner:** feed reference stills or storyboards, not primary fiction voice | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer-1.5.md) · [DGX Spark](../DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md) |
| **7** | **Inkling 2 Mini Uncensored** (`AD-Q6_K` + DSpark) | 26.4B / 3.4B looped MoE | 1M | No (forced loop thinking) | Built for compact coding and math reasoning; phrasing reads stiffer for fiction without a writing LoRA | **Not recommended for primary prose:** reserve for coding/tool tasks | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md) |

---

## Why Each Model Ranks Where It Does

### 1. GLM-5.3-Flash (`Ablit EXL3 4bpw` on 2×96 GB)
- **Why it wins:** At 320B total / 18B active, it sits in a higher world-knowledge and character-psychology tier than every single-card model in the repository. On live EQ-Bench CW v3 (`ox-alpha`), it ranks **#14 out of 149 models** (`1,975.1` Elo, `16.43` rubric, `3.05` repetition) and scores **79.9** on Longform Writing.
- **Quant fidelity:** Mia's calibrated EXL3-4bpw checkpoint measured **0.0903 wiki KL divergence** against official FP8, and the repo recipe sets `DENSE=q8` to protect dense prose layers. Realistic standing after 4bpw + abliteration sits around **~1,930–1,975 Elo**.
- **Runtime advantage:** Thinking defaults to **off**, so scenes draft cleanly without reasoning bleed. Enable `"enable_thinking": true` per request for act breakdowns or continuity audits.
- **Watch-out:** Can slip into melodrama or physical clichés ("jaw working", "knuckles whitening"). Counter this explicitly in your system prompt.

### 2. Muse Glimmer 30B (1.0) Heretic (`darkc0de Q8_0` + DFlash-2)
- **Why it beats Muse 1.5 for writing:** Meta tuned Muse 1.5 aggressively for coding and agent benchmarks, which made its prose noticeably drier. Original **Muse Glimmer 1.0** (`1,804.6` Elo, `12.35` slop) keeps a much stronger literary and noir voice, even edging out higher-slop cloud models on pairwise fiction wins.
- **Why Heretic beats Abliterated:** In live A/B testing on Forge (`Dual-RTX6000-Muse-Glimmer.md`), `bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF` (Heretic v1.4.0, verified **KL `0.0743`**) preserved sharper subtext, higher DFlash-2 draft acceptance, and Meta's clean vanilla chat template (avoiding Zapdev-Labs' injected default persona).
- **Critical template knob:** Muse 1.0 uses `reasoning_strength` (not `reasoning_effort`). Pass `"chat_template_kwargs": {"reasoning_strength": "low"}` for short stories, scenes, and dialogue; use `"high"` for outlining.
- **Speed note:** Speculative DFlash-2 runs at ~218–280 t/s on code, and ~105–127 t/s on high-entropy creative prose (still very fast for live drafting).

### 3. NemoChonk Nano 95B-A7B Uncensored (`MXFP4_MOE`)
- **Why it ranks #3:** With 95.2B total parameters and native 1M context, NemoChonk Nano tracks complex plots, character bibles, timelines, and continuity rules better than 27B–35B models on a single GPU.
- **Tradeoff:** Prose defaults to a clean, technical register unless you supply style samples or a strict voice brief. Best paired as the **story architect / script doctor** while Muse 1.0 or GLM-5.3-Flash writes final dialogue.

### 4. Qwen4-35B-A3B Uncensored & 5. Qwen3.8-27B
- **Qwen4-35B-A3B:** Biggest practical strength is **true toggleable thinking** (`--reasoning-effort off` for rapid dialogue passes, `high` for structural planning) plus 200+ t/s solo speed and broad availability down to 16–24 GB cards. Stock prose runs drier than Muse 1.0.
- **Qwen3.8-27B:** Dense 27B at `Q8_0` avoids MoE routing jitter, scores **1,670.1 Elo** (`12.12` slop) on EQ-Bench CW v3, and serves as the base model for top community creative-writing fine-tunes.

---

## Best Pick by Memory Tier

| Available Memory | Best Local Creative Writing Pick | Repo Guide |
| --- | --- | --- |
| **192 GB (2×96 GB)** | **GLM-5.3-Flash** (`Ablit EXL3 4bpw`, TensorFold) | [Dual-RTX6000-GLM-5.3-Flash-TensorFold.md](../Dual-RTX6000-192GB/Dual-RTX6000-GLM-5.3-Flash-TensorFold.md) |
| **96–128 GB (Single Card / Spark)** | **Muse Glimmer 30B (1.0) Heretic** (`Q8_0` + DFlash-2) for prose · **NemoChonk Nano** (`MXFP4_MOE`) for 1M arcs | [RTX PRO 6000 Muse 1.0](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) · [RTX PRO 6000 NemoChonk](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) · [DGX Spark NemoChonk](../DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) |
| **48 GB (RTX PRO 5000 / M5 48 GB)** | **Muse Glimmer 30B (1.0) Heretic** (`Q8_0` or `Q6_K`) · **NemoChonk Nano** (`-ncmoe 12`) for 1M outlines | [RTX PRO 5000 Muse 1.0](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md) · [RTX PRO 5000 NemoChonk](../RTX-PRO-5000-48GB/RTX-PRO-5000-NemoChonk-Nano.md) · [M5 48 GB Qwen3.8](../M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) |
| **64 GB Unified (Mac Studio / MBP)** | **Qwen4-35B-A3B** (`AD-Q4_K_M`) or **Muse Glimmer 1.5** (`Q8_0`/`Q6_K`) *(Muse 1.0 `Q8_0` also fits ~36 GiB using the Muse 1.5 setup)* | [M1 Ultra Qwen4](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-Qwen4-35B-A3B.md) · [M1 Ultra Muse 1.5](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md) · [M1 Max MBP Qwen4](../M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md) |
| **24 GB (RTX 3090 / 4090 / 7900 XTX / M4 Air)** | **Qwen4-35B-A3B** (`AD-IQ3_S`, thinking off) or **Muse Glimmer 1.5** (`Q4_K_M`) | [RTX 4090 Qwen4](../Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md) · [RTX 3090 Qwen4](../Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) · [7900 XTX Qwen4](../AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md) · [M4 Air Qwen3.6](../M4-MacBook-Air-24GB/M4-MacBook-Air-Qwen3.6.md) |
| **16 GB (RTX 5070 Ti)** | **Qwen4-35B-A3B** (`AD-IQ2_XS`) or **Muse Glimmer 1.5** (`IQ3_S`) | [RTX 5070 Ti Qwen4](../Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md) · [RTX 5070 Ti Muse 1.5](../Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md) |

---

## Specialized Hugging Face Models to Consider

Models not yet benchmarked in this repo's hardware guides that outperform general single-card models specifically on literary prose:

| Model / Repo | Base & License | Footprint (GGUF) | Why Consider It | Honest Tradeoff |
| --- | --- | --- | --- | --- |
| **[`HemmingwayAI/Hemmingway-1`](https://huggingface.co/HemmingwayAI/Hemmingway-1)** ([GGUF](https://huggingface.co/mradermacher/Hemmingway-1-GGUF)) & **[`HemmingwayAI/Hemmingway-1.5`](https://huggingface.co/HemmingwayAI/Hemmingway-1.5)** ([GGUF](https://huggingface.co/mradermacher/Hemmingway-1.5-i1-GGUF)) | Qwen3.8-27B fine-tune · `CC-BY-NC-4.0` | ~28 GB (`Q8_0`) / ~22 GB (`Q6_K`), fits 48 GB easily | `Hemmingway-1` ranked **#20 on EQ-Bench CW v3** (**1,908.6 Elo**, ultra-low **7.74 slop**) — over 100 Elo ahead of Muse 1.0 on a single 48 GB GPU. `Hemmingway-1.5` further reduces AI-sounding prose. | **Text-only** (drops Qwen3.8 vision), **non-commercial license (`CC-BY-NC-4.0`)**, and not tuned for coding/MCP agent tool calls. Pure prose specialist. |
| **[`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)** *(full flagship)* | Z.AI flagship | Multi-node / >192 GB | Ranked **#7 on EQ-Bench CW v3** (**2,077.8 Elo**, **8.42 slop**). | Too large for a single 192 GB workstation at high precision; `GLM-5.3-Flash` gets ~95% of the writing quality inside 2×96 GB. |

---

## Supporting Practices & Tuning for Creative Writing

1. **Separate outlining from drafting (two-pass workflow):**
   - **Pass 1 (Structure):** Use high reasoning (`NemoChonk Nano`, `GLM-5.3-Flash` with `enable_thinking: true`, or `Muse 1.0` at `reasoning_strength: "high"`) to lock beat sheets, character motives, and continuity.
   - **Pass 2 (Scenes & Dialogue):** Drop thinking to **off** (`GLM-5.3-Flash`, `Qwen4`) or **`low`** (`Muse 1.0`). Heavy chain-of-thought during scene drafting often produces over-explained, clinical dialogue.
2. **Keep sampling natural and avoid DRY on tool loops:**
   - For pure prose passes, keep official model sampling (`temp 1.0`, `top_p 0.95`, `top_k 64` for Muse 1.0; `temp 0.7–0.9`, `min_p 0.05–0.1` for Qwen/GLM).
   - Never enable `--dry-multiplier` if the same server drives Pi or MCP tool calls.
3. **Kill "AI slop" in the system prompt:**
   - Explicitly ban summary-emotion dialogue (characters explaining their feelings out loud) and tired physical tics ("jaw clenched", "knuckles whitened", "let out a breath they didn't know they were holding").
   - Require camera-visible action lines, distinct sentence length per character, and silence/subtext where a character avoids answering directly.
4. **Act as the showrunner:**
   - Supply the ugly human contradiction, specific regret, or unexpected ending yourself. Let the local model generate fast alternate takes and scene beats, then cut 20–30% of its tidiest lines.

---

## Benchmark Context: How to Read EQ-Bench Creative Writing v3

**EQ-Bench Creative Writing v3** tests short fiction across **96 generated stories** (32 prompts × 3 runs at `temp 0.7`, `min_p 0.1`), scoring both a 15-dimension rubric and pairwise head-to-head Glicko-2 Elo (capped at 4,000 characters, A/B and B/A order swapped). Lower **Slop** and **Repetition** scores are better.

Reference snapshot (live `eqbench.com` leaderboard, 149 models, checked 2026-12-22):

| Live Rank | Model | Type | Elo | Rubric | Slop ↓ | Repetition ↓ |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| #1 | `gpt-6-astra` | Cloud reference | 2,174.8 | 15.94 | 8.41 | 3.54 |
| #7 | `GLM-5.3` | Open weight (flagship) | 2,077.8 | 16.44 | 8.42 | 3.23 |
| #10 | `grok-4.7` | Cloud reference | 2,017.0 | 15.95 | 8.47 | 3.52 |
| **#14** | **`GLM-5.3-Flash` (`ox-alpha`)** | **Local (2×96 GB)** | **1,975.1** | **16.43** | **9.83** | **3.05** |
| #20 | `Hemmingway-1` | Local specialist (48 GB, NC) | 1,908.6 | — | 7.74 | — |
| **#30** | **`Muse-Glimmer-30B` (1.0)** | **Local (48–96 GB)** | **1,804.6** | **13.72** | **12.35** | **3.96** |
| **#45** | **`Qwen3.8-27B`** | **Local (48–96 GB)** | **1,670.1** | **12.96** | **12.12** | **4.19** |

**Caveat:** CW v3 measures short-form prose under 4,000 characters, not 110-page screenplay structure. That is why combining a high-Elo prose voice (`GLM-5.3-Flash` or `Muse 1.0 Heretic`) with a strong 1M-context structural model (`NemoChonk Nano` or `GLM-5.3-Flash` thinking mode) outperforms any single-pass prompt.

**Last Updated:** 2026-12-24 (Initial Creative Writing rankings compiled from live 2026-12-22 EQ-Bench CW v3 data and Forge benchmarks)

# Model Strengths & Quick Use-Case Blips

Running local models fast is now a solved engineering problem across most modern GPUs and Apple Silicon. The harder — and more important — question is **why** you should launch one model instead of another for a given job.

This file captures every repository model's "home turf" plus compact, verified blips for additional use cases that do not yet have full standalone guides. When a topic grows deep enough, graduate its section into its own ranked guide inside `_Use-Cases/` (like [creative-writing.md](creative-writing.md) and [image-processing.md](image-processing.md)).

---

## Every Repo Model's "Home Turf" (At a Glance)

| Model | Memory Sweet Spot | Primary "Home Turf" (Why You Launch It) | Standout Edge |
| --- | --- | --- | --- |
| **GLM-5.3-Flash** (`Ablit EXL3 4bpw`) | 192 GB (2×96 GB) | **Flagship creative writing, scripts, & deep multi-turn work** | 320B / 18B MoE; **#14 EQ-Bench CW v3 (`1,975.1` Elo)**; thinking off by default; strong coding (`34.3` Terminal-Bench 4.1). |
| **Muse Glimmer 30B (1.0) Heretic** (`Q8_0`) | 48–96 GB | **Single-GPU fiction, episodic scripts, & low-slop prose** | **1,804.6 Elo** (`12.35` low slop) on EQ-Bench CW v3; retains stronger literary voice than coding-tuned Muse 1.5; `DFlash-2` up to 280 t/s solo. |
| **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` / `Q6_K`) | 24–96 GB | **Best all-around vision, video, documents, & coding agent** | ~1.8B ViT-G/14 Perception Encoder (`4,096` visual tokens); leads **MMMU Pro (`80%`)**, **VideoMME v2 (`66.0%`)**, **Chartography (`78.0%`)**, **OSWorld (`32.1`)**, **Terminal-Bench 4.1 (`34.9`)**, native 1M+. |
| **NemoChonk Nano 95B-A7B Uncensored** (`MXFP4_MOE`) | 48–128 GB | **Security auditing, 95B world knowledge, & `4×1M` agent squads** | Leads **CWE-Bench-AA (`68.3`)**, **DeepsecBench-AA (`41.6`)**, **AutomationBench-AA (`70.2`)**; 50-language 262K vocab; `4×1M` or `8×512K` on 96 GB. |
| **Qwen4-35B-A3B Uncensored** (`Q8_0` / `AD-Q5_K_M`) | 16–96 GB | **Fastest batch extractor, grounding VLM, & sub-48 GB all-rounder** | **467–580 t/s** aggregate across 4–8 slots; toggleable thinking (`off`/`low`/`high`/`xhigh`); native 2D bounding boxes; scales down to 16 GB VRAM. |
| **Inkling 2 Mini Uncensored** (`AD-Q6_K`) | 16–96 GB | **UI/screenshot grounding & compact looped coding** | Leads the repo on **ScreenSpot Pro (`76.5%` / `87.7%` w/ Python)**; 26.4B / 3.4B looped architecture with lossless `DSpark` acceleration. |
| **Qwen3.8-27B** (`Q8_0`) | 48–96 GB | **Steady dense photo perception, web-UI vision, & base for writing fine-tunes** | Dense 27B without MoE jitter; **85.9% RealWorldQA**, **62.9% Vision2Web**; base for `Hemmingway-1` / `1.5`. |
| **Qwen3-Coder-Next** (`80B-A3B Q6`) | 96 GB | **Non-thinking high-speed code completion & refactors** | Dedicated 80B / 3B active coding MoE with no `<think>` overhead. |
| **Ternary Bonsai 2 27B** (`PQ2_0` / `PTQ1_0`) | 24–64 GB | **Ultra-compact 27B intelligence in ~6–7 GB of weights** | PrismML ternary pack of Qwen3.8-27B for memory-constrained setups. |
| **LFM2.5-2.6B / Gemma 4 E2B / MiniCPM5-2B** | 8–16 GB | **Always-on edge, Jetson, desktop sidecar, & local prompt routing** | Fits in 3–8 GB VRAM (Jetson Orin Nano Super, RTX PRO 2000, Mac Mini) for 24/7 low-power triage. |

---

## Use-Case Quick Blips (Seed Notes for Future Guides)

### 1. Coding Agents & Multi-Agent Software Engineering
- **Top repo picks:** **Muse Glimmer 1.5 30B**, **NemoChonk Nano 95B-A7B**, **Qwen4-35B-A3B**, **GLM-5.3-Flash** (2×96 GB).
- **Why they win:** Multi-agent coding (`pi-subagents` / Pi graphs) rewards tool-call discipline, concise reasoning traces, and high parallel slot throughput. Muse 1.5 leads **Terminal-Bench 4.1 (`34.9`)** with short reasoning traces; NemoChonk Nano leads **AutomationBench-AA (`70.2`)** and fits `4×1M` / `8×512K` slots on one 96 GB card; Qwen4-35B-A3B delivers the highest raw squad throughput (**467 t/s** on RTX PRO 5000, **579.5 t/s** on RTX PRO 6000) and toggles thinking off for quick edits.
- **Key habit:** Pin per-slot `contextWindow = --ctx-size / --parallel` in `~/.pi/agent/models.json` and never enable DRY sampling on agent/tool loops (see [agentic-harnesses.md](../agentic-harnesses.md)).

### 2. Video Analysis, Storyboarding & Film Pre-Production
- **Top repo picks:** **Muse Glimmer 1.5 30B**, **Qwen4-35B-A3B**, **Qwen3.8-27B**.
- **Why they win:** Checking rough cuts, shot continuity, camera pacing, and storyboard-to-script alignment requires temporal vision across frames. **Muse Glimmer 1.5** supports native video input (requires `ffmpeg` and `ffprobe` on `PATH`) through its ~1.8B ViT-G Perception Encoder and leads the repo on **VideoMME v2 (`66.0%`)**, ahead of **Qwen4-35B-A3B (`62.8%`)** and **Qwen3.8-27B (`61.1%`)**.
- **Best combo:** Analyze reference clips or rough renders with **Muse 1.5**, then send beat notes to **Muse 1.0 Heretic** or **GLM-5.3-Flash** for dialogue rewrites (see [creative-writing.md](creative-writing.md)).

### 3. GUI Automation, Computer Use & Screenshot Agents
- **Top repo picks:** **Inkling 2 Mini**, **Muse Glimmer 1.5 30B**, **Qwen3.8-27B**.
- **Why they win:** Clicking small buttons, reading dense desktop/browser interfaces, and auditing web frontends depend on pixel-accurate UI grounding rather than poetic description. **Inkling 2 Mini** leads the repo on **ScreenSpot Pro (`76.5%` original / `87.7%` with Python)**; **Muse Glimmer 1.5** leads **OSWorld v2.1 (`32.1`)** and scores `83.9%` on ScreenSpot Pro with Python; **Qwen3.8-27B** posts **62.9% on Vision2Web** for screenshot-to-frontend work.
- **Key habit:** Keep temperature low (`0.0–0.2`) when outputting coordinates or DOM actions.

### 4. Defensive Security, Code Auditing & Vulnerability Triage
- **Top repo picks:** **NemoChonk Nano 95B-A7B Uncensored**, **GLM-5.3-Flash Ablit**, **Qwen4-35B-A3B Uncensored**.
- **Why they win:** Cloud APIs frequently refuse security analysis or cannot legally ingest private source code, firewall configs, and scanner dumps. On Mistral's defensive-security evaluations, **NemoChonk Nano 95B-A7B** leads cleanly at **68.3 on CWE-Bench-AA** and **41.6 on DeepsecBench-AA (F2)** — outperforming even 320B `GLM-5.3-Flash` (`55.8` / `19.9`) while running locally with uncensored weights and up to 1M context.
- **Key habit:** Run with `--reasoning-effort high` or `max` so the model traces taint paths and false positives before writing a patch.

### 5. Deep Research, Long-Document Synthesis & PDF / Chart Analysis
- **Top repo picks:** **Muse Glimmer 1.5 30B**, **NemoChonk Nano 95B-A7B**, **Qwen4-35B-A3B**.
- **Why they win:** Reviewing full scientific papers, legal contracts, financial filings, and chart-heavy slide decks privately offline requires 512K–1M context plus strong visual-chart reasoning. **Muse Glimmer 1.5** leads **Chartography (`29.8%` / `78.0%` w/ Python)**, **GDP.pdf (`26.8`)**, and **HLE Diamond (`24.7`)**; **NemoChonk Nano** brings 95.2B total params, **18.1 on Terminal-Bench-Science**, and `4×1M` parallel research lanes; **Qwen4-35B-A3B** fits full `1×1M` solo even on a single 48 GB card at **211 t/s**.
- **Key habit:** Pair with multi-agent research graphs in [_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md) to split synthesis across parallel slots.

### 6. Private Data Extraction, Structured JSON & Batch Processing
- **Top repo picks:** **Qwen4-35B-A3B Uncensored**, **Muse Glimmer 1.5 30B**, **Inkling 2 Mini**.
- **Why they win:** Turning thousands of private receipts, invoices, medical/tax PDFs, server logs, or scraped records into strict JSON/CSV schemas rewards raw parallel throughput and zero reasoning overhead. **Qwen4-35B-A3B** with `--reasoning-effort off` + BF16 vision runs **467 t/s** (`4×192K` on 48 GB) to **579.5 t/s** (`8×256K` on 96 GB) with nothing leaving the LAN.
- **Key habit:** Use `--reasoning-effort off`, `temperature: 0.0–0.1`, and JSON-schema / grammar constraints for deterministic extraction.

### 7. Always-On Edge, Local Routers & Low-Power Assistants
- **Top repo picks:** **LFM2.5-2.6B** (`Q8_0`), **Gemma 4 E2B**, **MiniCPM5-2B**, **Ternary Bonsai 2 27B**.
- **Why they win:** Not every prompt justifies waking a 270–300 W workstation GPU. Tiny 2B–3B models run 24/7 in 3–8 GB on a [Jetson Orin Nano Super](../Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md), a 16 GB desktop sidecar card (like the RTX PRO 2000 in [Forge-Trinity.md](../Forge-Trinity/Forge-Trinity.md)), or a 16 GB Mac Mini — handling local voice/smart-home commands, inbox triage, quick summaries, or routing hard tasks to bigger 48–96 GB servers.
- **Key habit:** Keep one small model pinned permanently on your desktop GPU or edge box as an instant zero-latency helper.

### 8. Private Multilingual Translation & Localization
- **Top repo picks:** **Muse Glimmer 1.5 30B**, **NemoChonk Nano 95B-A7B**, **Qwen4-35B-A3B** / **Qwen3.8-27B**.
- **Why they win:** Translating confidential contracts, film subtitles, or cross-language research locally requires strong non-English coverage without mangling idiom or layout. **Muse Glimmer 1.5** posts **84.0 (en) / 73.0 (non-en)** on Omnilingual GAIA; **NemoChonk Nano** uses a 262K-token vocabulary trained natively across ~50 languages; **Qwen4** and **Qwen3.8** excel across CJK and major European languages.
- **Key habit:** Provide a short glossary of proper nouns and desired tone/register in the system prompt so terminology stays locked across long documents.

---

## Existing Deep-Dive Guides

- [Creative Writing & Screenwriting](creative-writing.md) — full EQ-Bench CW v3 rankings, Heretic vs. Abliterated notes, memory tiers, and writing workflows.
- [Image Processing & Description](image-processing.md) — full vision-encoder rankings, specialized Hugging Face region/grounding models (`DAM-3B`, `Molmo3-8B`, `JoyCaption`), and high-accuracy prompting.

**Last Updated:** 2026-12-25 (Added model "home turf" overview and quick-reference blips for 8 additional local AI use cases)

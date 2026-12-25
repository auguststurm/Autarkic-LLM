# Local AI Use Cases — Why & Which Model to Run

Hardware guides in this repository answer **how** to run a model safely on your machine. The ranked guides in `_Use-Cases/` answer **why** to pick one model over another for a specific job, plus the sampling, prompting, and workflow habits that deliver top quality locally.

## Available Use-Case Guides

| Use Case | Top Repo Pick (Overall) | Top Single-GPU Pick (48–96 GB) | Specialized HF Additions | Guide |
| --- | --- | --- | --- | --- |
| **Model Strengths & Quick Blips** | At-a-glance "home turf" for every repo model + quick notes on 8 more use cases (coding, video, GUI, security, research, batch JSON, edge, translation) | — | — | [model-strengths.md](model-strengths.md) |
| **Creative Writing & Screenwriting** | **GLM-5.3-Flash** (`EXL3 4bpw Ablit`, 2×96 GB, `1,975.1` EQ-Bench CW v3 Elo) | **Muse Glimmer 30B (1.0) Heretic** (`Q8_0` + DFlash-2, `1,804.6` Elo, low slop) | [`HemmingwayAI/Hemmingway-1`](https://huggingface.co/HemmingwayAI/Hemmingway-1) & [`HemmingwayAI/Hemmingway-1.5`](https://huggingface.co/HemmingwayAI/Hemmingway-1.5), [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) | [creative-writing.md](creative-writing.md) |
| **Image Processing & Description** | **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` + 1.8B ViT-G BF16 `mmproj`, `80%` MMMU Pro) | **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` or `Q6_K`) · Runner-up: **Qwen4-35B-A3B** | [`nvidia/DAM-3B-Self-Contained`](https://huggingface.co/nvidia/DAM-3B-Self-Contained) (region masks), [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) (pointing/3D/segmentation), [`fancyfeast/llama-joycaption-beta-one-hf-llava`](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava) | [image-processing.md](image-processing.md) |

## Planned Future Guides

Seed notes for these topics already live in [model-strengths.md](model-strengths.md). Graduate any topic into its own full guide here as you test deeper workflows:

- `coding-agents.md` — Pi Coding Agent, multi-agent squads, tool reliability, and long-repo refactors
- `video-and-film.md` — native video frame analysis, continuity review, and storyboarding
- `gui-and-computer-use.md` — UI/screenshot grounding (`ScreenSpot Pro`, `OSWorld`) and browser/desktop agents
- `security-auditing.md` — offline CWE hunting, scanner triage, and private code audits
- `deep-research.md` — long-context synthesis, multi-document PDFs/charts, and citation discipline
- `data-extraction-and-batch.md` — high-throughput local OCR and structured JSON/CSV pipelines
- `edge-and-always-on.md` — 8 GB to 16 GB devices (Jetson, RTX PRO 2000 sidecar, Mac Mini)

## Structure of Each Use-Case Guide

Every guide in `_Use-Cases/` follows the same layout so comparisons stay consistent:

1. **Quick Picks (TL;DR)** — immediate recommendation by goal.
2. **Ranked Local Models (In This Repository)** — ordered table with architecture, verified benchmark signals, strengths, tradeoffs, and hardware guide links.
3. **Why Each Model Ranks Where It Does** — deep dive per model with template and runtime notes.
4. **Best Pick by Memory Tier** — links to matching guides from 16 GB up to 192 GB+.
5. **Specialized Hugging Face Models to Consider** — strong niche models outside the main repo guides, with exact repo IDs, VRAM needs, and honest tradeoffs.
6. **Supporting Practices & Tuning** — sampling, reasoning controls, and prompt workflows for peak accuracy or voice.
7. **Benchmark Context** — how to read the numbers without getting misled by single scores.

**Last Updated:** 2026-12-25 (Added `model-strengths.md` overview and quick blips for 8 additional use cases)

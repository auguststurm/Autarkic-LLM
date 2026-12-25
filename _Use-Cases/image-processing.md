# Image Processing & Description — Local Model Rankings & Guide

Accurate image description — identifying people, places, objects, clothing, lighting, text, and specific **parts of an image** without hallucinating — depends on three hardware-level factors: the **size and resolution of the vision encoder** (how many visual tokens the model sees per image), **projector precision** (`BF16` / `F16` vs. quantized `Q8_0`), and **refusal behavior** (uncensored weights avoid false refusals on real photos of people).

## Quick Picks (TL;DR)

- **Best Overall Local Image Describer (48–96 GB):** **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` + 3.6 GiB BF16 `mmproj`, `--image-max-tokens 4096`) — largest vision encoder in this repo (~1.8B ViT-G/14) and highest multimodal benchmark scores.
- **Best Fast Grounding & Bounding-Box VLM (16–96 GB):** **Qwen4-35B-A3B Uncensored** (BF16 `mmproj`) — native 2D coordinate grounding, toggleable thinking, and 200+ t/s solo speed.
- **Best Encyclopedic World Knowledge for Places & Landmarks (48–96 GB):** **NemoChonk Nano 95B-A7B Uncensored** (`MXFP4_MOE` + 3.2 GiB BF16 Pixtral `mmproj`).
- **Best Hugging Face Specialist for *Parts of Images* (Masks/Boxes/Points):** **[`nvidia/DAM-3B-Self-Contained`](https://huggingface.co/nvidia/DAM-3B-Self-Contained)** (Describe Anything Model, ~8 GB BF16) paired with **[`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B)** for pointing and referring segmentation.

---

## Ranked Local Models (In This Repository)

All six models below include vision projectors (`mmproj`) and run on upstream `llama.cpp` `master`.

| Rank | Model (Repo Pin) | Vision Encoder / `mmproj` | Verified Multimodal Signals | Best Image Role | Hardware Guides |
| ---: | --- | --- | --- | --- | --- |
| **1** | **Muse Glimmer 1.5 30B Uncensored** (`Q8_0` or `Q6_K`) | **~1.8B ViT-G/14 Perception Encoder**, **3.59 GiB BF16 `mmproj`**, up to `4,096` visual tokens/image | **80% MMMU Pro** · **66.0% VideoMME v2** · **29.8% / 78.0% Chartography** (beats all other repo VLMs head-to-head); uncensored | **Best overall high-detail photo, scene, and video describer** | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer-1.5.md) · [DGX Spark](../DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md) · [M1 Ultra](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md) |
| **2a** | **Qwen4-35B-A3B Uncensored** (v6 `Q8_0` / `AD-Q5_K_M`) | **0.84 GiB (861 MB) BF16 `mmproj`** | **76% MMMU Pro** · **70.0% ScreenSpot Pro** · **62.8% VideoMME v2**; native 2D bounding-box grounding; toggleable thinking; uncensored | **Best fast batch captioner and bounding-box region locator** | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) · [RTX 4090](../Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md) · [RTX 3090](../Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md) |
| **2b** | **Qwen3.8-27B** (`Q8_0` + BF16 `mmproj` on uncensored build, or `Q8_0` `mmproj` on RVN) | **889 MB BF16 `mmproj`** (`ressl-uncensored`) or 601 MB `Q8_0` `mmproj` | **85.9% RealWorldQA** (strong real-world photo perception) · **76% MMMU Pro** · **65.7% BabyVision**; native 2D coordinate grounding | **Strong dense alternative for real-world photos and spatial QA** | [Dual RTX 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) · [RTX PRO 5000](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) · [M5 48 GB](../M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md) |
| **3** | **NemoChonk Nano 95B-A7B Uncensored** (`MXFP4_MOE`) | **3.14 GiB BF16 Pixtral `mmproj`** | 95.2B total params (deepest world knowledge); large Pixtral BF16 vision encoder; uncensored | **Best for identifying specific places, landmarks, brands, vehicles, and specialized tools** | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-NemoChonk-Nano.md) · [DGX Spark](../DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) · [M1 Ultra](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) |
| **4** | **Inkling 2 Mini Uncensored** (`AD-Q6_K`) | **0.60 GiB (639 MB) F16 `mmproj`** | **76.5% / 87.7% ScreenSpot Pro** (top UI/element grounding score in this repo) · **75% MMMU Pro** | **Best for screenshots, UI layouts, diagrams, and pinpointing tiny screen elements** | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md) · [RTX 5070 Ti](../Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Inkling-2-Mini.md) |
| **5** | **Muse Glimmer 30B (1.0) Heretic** (`Q8_0`) | **3.58 GiB BF16 `mmproj`**, up to `4,096` visual tokens/image | **74% MMMU Pro** · **52.3% VideoMME v2**; uncensored | **Creative/stylistic image narration** (trails Muse 1.5 on factual visual accuracy) | [RTX PRO 6000 (✅ Tested)](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) · [RTX PRO 5000 (✅ Tested)](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md) |

---

## Why Each Model Ranks Where It Does

### 1. Muse Glimmer 1.5 30B Uncensored (`Q8_0` + BF16 `mmproj`)
- **Why it wins:** Its **~1.8B-parameter ViT-G/14 Perception Encoder** (50 layers, 1536 width, patch size 14, up to **4,096 visual tokens per image**) is significantly larger than the vision towers on Qwen4-35B-A3B (`0.84 GiB`) and Inkling 2 Mini (`0.60 GiB`). More visual capacity directly improves recognition of small details: faces, expressions, garments, signage, and background objects.
- **48 GB precision tip:** For dedicated image description (1–2 streams instead of 4×256K coding agents), run **`Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf`** (27.58 GiB) + **BF16 `mmproj`** (3.59 GiB) at `--ctx-size 65536 --parallel 1` (~35 GiB VRAM total). You get full 8-bit weights and >12 GiB headroom for high-res image prefill.

### 2. Qwen4-35B-A3B Uncensored & Qwen3.8-27B
- **Why Qwen stands out for parts of images:** Qwen VL models natively understand and emit **2D bounding boxes (`[x1, y1, x2, y2]`)**. You can ask them to detect every person or object first, then describe each box systematically.
- **Qwen4 vs. Qwen3.8:** Qwen4-35B-A3B is much faster (200+ t/s solo), fits down to 16–24 GB cards, and lets you switch thinking off (`--reasoning-effort off`) for high-throughput batch captioning. Dense Qwen3.8-27B (`Q8_0` + BF16 `mmproj`) posts **85.9% RealWorldQA**, making it a strong second opinion on tricky real-world photos.

### 3. NemoChonk Nano 95B-A7B Uncensored (`MXFP4_MOE`)
- **Why it earns a spot:** General vision accuracy is half vision encoder and half **world knowledge**. With 95.2B total parameters and a **3.14 GiB BF16 Pixtral projector**, NemoChonk Nano often recognizes specific landmarks, architectural styles, uniforms, camera gear, and vehicle models that 27B–35B models misclassify.
- **48 GB tip:** The coding-squad guide keeps `mmproj` on CPU (`--no-mmproj-offload`) to fit `2×256K` slots. For dedicated single-stream image description (`--ctx-size 32768 --parallel 1`), drop `--no-mmproj-offload` to keep the BF16 Pixtral encoder on GPU.

### 4. Inkling 2 Mini Uncensored
- **Niche win:** Scores **76.5% / 87.7% on ScreenSpot Pro**, beating Muse 1.5 (`72.6% / 83.9%`) and Qwen4 (`70.0% / 71.4%`). Pick it when "parts of images" means software UI, dense dashboards, schematics, or buttons rather than photography.

---

## Best Pick by Memory Tier

| Available Memory | Best Local Image Description Pick | Repo Guide |
| --- | --- | --- |
| **96–128 GB (RTX PRO 6000 / DGX Spark)** | **Muse Glimmer 1.5 30B** (`Q8_0` + BF16 `mmproj`) · **NemoChonk Nano** (`MXFP4_MOE` + GPU BF16 Pixtral) for landmarks | [RTX PRO 6000 Muse 1.5](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md) · [RTX PRO 6000 NemoChonk](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md) · [DGX Spark Muse 1.5](../DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md) |
| **48 GB (RTX PRO 5000 / M5 48 GB)** | **Muse Glimmer 1.5 30B** (`Q8_0` solo or `Q6_K` multi-slot, BF16 `mmproj`) · **Qwen4-35B-A3B** for fast grounding | [RTX PRO 5000 Muse 1.5](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer-1.5.md) · [RTX PRO 5000 Qwen4](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) · [M5 48 GB Muse 1.5](../M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md) |
| **64 GB Unified (Mac Studio / MBP)** | **Muse Glimmer 1.5 30B** (`Q8_0` / `Q6_K` + BF16 `mmproj`) | [M1 Ultra Muse 1.5](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md) · [M1 Max MBP Muse 1.5](../M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md) |
| **24 GB (RTX 3090 / 4090 / 7900 XTX)** | **Muse Glimmer 1.5 30B** (`Q4_K_M` + CPU BF16 `mmproj`) or **Qwen4-35B-A3B** (`AD-IQ3_S`) | [RTX 4090 Muse 1.5](../Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md) · [RTX 3090 Muse 1.5](../Win-RTX3090-24GB/Windows-RTX3090-Muse-Glimmer-1.5.md) · [7900 XTX Muse 1.5](../AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md) |
| **16 GB (RTX 5070 Ti)** | **Qwen4-35B-A3B** (`AD-IQ2_XS`) or **Muse Glimmer 1.5** (`IQ3_S`) + `--no-mmproj-offload` *(or native BF16 `DAM-3B` / `Molmo3-8B` below)* | [RTX 5070 Ti Muse 1.5](../Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md) · [RTX 5070 Ti Qwen4](../Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md) |

---

## Specialized Hugging Face Models to Consider

For **whole-image general understanding**, your late-2026 **Muse Glimmer 1.5**, **Qwen4-35B-A3B**, and **NemoChonk Nano** already sit at the top of open-weight 48 GB VLMs. *(Note: [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) is another strong dense ~30B general VLM, but it carries stricter safety refusals on photos of people.)*

Where Hugging Face **does** offer clearly stronger tools is **localized part-of-image description, pointing, and dataset-style captioning**:

| Model / Repo | License & Engine | VRAM (BF16 / Quant) | Why It Beats General VLMs in Its Niche | Honest Tradeoff |
| --- | --- | --- | --- | --- |
| **[`nvidia/DAM-3B-Self-Contained`](https://huggingface.co/nvidia/DAM-3B-Self-Contained)** *(base: [`nvidia/DAM-3B`](https://huggingface.co/nvidia/DAM-3B))* | NVIDIA non-commercial / research (`license: other`) · PyTorch `transformers` | ~7–8 GB (BF16) | **Purpose-built for describing *parts of images*.** Takes an image plus a **mask, bounding box, or point** and uses a focal prompt + localized vision backbone to write rich, grounded descriptions of *only* that person, object, or region without losing global context. | Not a `llama.cpp` GGUF; smaller 3B language backbone means less encyclopedic world knowledge than 30B–95B models. |
| **[`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B)** *(Dec 2026)* | **Apache 2.0** · PyTorch (`transformers >= 5.26`) or `vLLM` | ~18 GB (BF16) | **SOTA open-weight pointing, counting, 3D geometry, and referring segmentation** (`86.8 F1` on PixMoPoints-Eval2; SOTA RefCOCO segmentation). Pinpoints exact people/objects in crowded scenes with a native pointing/segmentation head. | Not a `llama.cpp` GGUF yet; requires PyTorch 2.10+ / `transformers >= 5.26` or `vLLM`. |
| **[`fancyfeast/llama-joycaption-beta-one-hf-llava`](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava)** | Llama 3 · **GGUF ready** ([GGUF](https://huggingface.co/mradermacher/llama-joycaption-beta-one-hf-llava-GGUF) + [mmproj](https://huggingface.co/concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf)) | ~10 GB (`Q8_0`) | Explicitly fine-tuned to output exhaustive, uncensored photographic/art captions (pose, clothing, framing, lighting, style, background) for image-generation datasets (Flux/SD/video). | Older May 2025 8B Llama-3 + SigLIP2 backbone: weaker factual accuracy, OCR, world knowledge, and hallucination resistance than Muse 1.5 or Qwen4. |
| **[`nvidia/Flora-Captioner`](https://huggingface.co/nvidia/Flora-Captioner)** *(Oct 2026)* | Apache 2.0 · Qwen3.5-27B fine-tune (`transformers`) | ~56 GB BF16 / ~28 GB Q8 | Specialized for robotics hand-object manipulation video captioning (Isaac GR00T pipeline). | **Skip for general photos** — only useful for robotics action-interval annotation. |

---

## Supporting Practices & Tuning for Maximum Accuracy

1. **Drop temperature to `0.1–0.2`:**
   - Coding and chat guides default to `--temp 1.0`. High temperature causes VLMs to guess plausible-sounding details (fabric patterns, brand names, tiny text) that are not actually in the image. Pass `"temperature": 0.1` (or `0.2`) per API request for factual description.
2. **Keep full visual resolution and BF16 projectors:**
   - Pass `--image-max-tokens 4096` on Muse Glimmer 1.5 and avoid downscaling images before sending them to the server.
   - Keep `mmproj` in `BF16` or `F16` whenever VRAM allows — quantizing the vision projector degrades fine texture and OCR accuracy faster than quantizing LLM weights.
3. **Use the Two-Image "Full Scene + High-Res Crop" trick for parts of images:**
   - Both **Muse Glimmer 1.5** and **Qwen4-35B-A3B** accept multiple images in one turn. Send **(Image 1)** the full scene (for lighting, scale, and context) and **(Image 2)** a clean high-resolution crop of the target person, object, or area.
   - Instruct the model to describe *only* Image 2 using Image 1 strictly for context.
4. **Enforce an anti-hallucination prompt structure:**
   - Ask for structured sections (`Subject`, `Appearance / Materials`, `Position & Spatial Relations`, `Text / Markings`, `Lighting & Setting`, `Uncertain / Obscured Details`).
   - Add one strict rule: *"If a detail is too small, blurry, or occluded to confirm with certainty, write `not clearly visible` instead of guessing."*
5. **Best two-stage pipeline on a 48 GB card:**
   - Use **`allenai/Molmo3-8B`** (to locate/segment exact people or objects) or **`nvidia/DAM-3B-Self-Contained`** (to generate mask-focused region captions), then pass the full image + crops/notes to **`Muse Glimmer 1.5 30B Q8_0`** (or **`NemoChonk Nano`** for landmark/entity identification) for final high-accuracy verification.

---

## Benchmark Context: What Each Vision Metric Tells You

| Benchmark | What It Actually Measures | Why It Matters Here |
| --- | --- | --- |
| **MMMU Pro** | Multi-discipline visual reasoning and complex diagram/image comprehension | Strong indicator of overall VLM intelligence and resistance to superficial guessing (`Muse 1.5`: **80%**, `Qwen4` / `Qwen3.8`: **76%**). |
| **RealWorldQA** | Everyday real-world photographs (objects, spatial relations, counts, signs) | Directly mirrors describing real people, places, and things (`Qwen3.8-27B`: **85.9%**). |
| **ScreenSpot Pro** | Pinpointing small elements inside high-resolution screenshots and UIs | Measures fine-grained spatial localization (`Inkling 2 Mini`: **76.5% / 87.7%**, `Muse 1.5`: **72.6% / 83.9%**, `Qwen4`: **70.0%**). |
| **PixMoPoints / RefCOCO** | Exact point localization and referring segmentation masks | Measures whether a model can isolate one exact person or item in a crowded scene (`Molmo3-8B`: **86.8 F1**). |
| **DLC-Bench** | Detailed localized captioning of masked image regions | Measures part-of-image description accuracy without losing global context (`nvidia/DAM-3B` primary benchmark). |

**Last Updated:** 2026-12-24 (Initial Image Processing & Description rankings verified against Hugging Face model cards and Forge RTX PRO 5000 / 6000 guides)

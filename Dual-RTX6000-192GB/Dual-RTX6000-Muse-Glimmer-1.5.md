# RTX PRO 6000 Blackwell Max-Q (96 GB) — Muse Glimmer 1.5 30B Uncensored

> ✅ **Tested** on GPU 2 (2026-12-18, upstream `llama.cpp` `master` **`b13499`** / `79513e8`). Primary command (**baked Uncensored `Q8_0` + DFlash-2 `Q8_0` `n=7` + BF16 vision**, **`4 × 1M`**) and presets up to **`8 × 512K`** (**328.3 t/s** aggregate) and **`1 × 1M`** solo (**166.8 t/s** greedy / **146.9 t/s** `temp=1.0` at `n=15`) loaded, decoded, and passed live `reasoning_effort` (`low`/`medium`/`high`), OpenAI `ls` tool calls, and BF16 image recognition cleanly at **37–40 °C** (300 W Max-Q default limit).

This guide targets **one** RTX PRO 6000 Blackwell Max-Q Workstation Edition on Forge: GPU index **2**, **97,887 MiB (95.6 GiB)**, compute capability **12.0**, bus `00000000:C1:00.0`, VBIOS `98.02.6A.00.03`, default/active power limit **300 W** (legal range 250–325 W — no custom power-cap unit needed). Port **8086**, alias `muse-glimmer-1.5-gpu2`.

To mirror on the second 6000 (index **3**, bus `00000000:E1:00.0`, same 97,887 MiB), use the same command with `CUDA_VISIBLE_DEVICES=3`, `--port 8087`, and `--alias muse-glimmer-1.5-gpu3`. Index 0 is the 16 GB desktop card; index 1 is the RTX PRO 5000 (port 8083); ports 8084–8085 are Inkling 2 Mini. Stop any server currently using GPU 2 first. Before starting, `ss -ltn | grep -E ':8086\b'` should print nothing and `nvidia-smi -i 00000000:C1:00.0` should show GPU 2 idle (~23 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf` (29.61 GB decimal, **27.58 GiB**) |
| **Drafter (DFlash-2)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.96 GB decimal, **2.76 GiB**), `--spec-type draft-dflash2 --spec-draft-n-max 7` |
| **Projector (Vision/Video)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (3.85 GB decimal, **3.59 GiB**), `--image-max-tokens 4096` |
| **Streams / Context (Primary)** | `--ctx-size 4194304`, `--parallel 4 --no-kv-unified` → **4 private slots × 1,048,576 (1M)** (**69,588 MiB / 68.0 GiB** VRAM, **27.6 GiB** headroom on 95.6 GiB; see [Stream Presets](#parallel-stream-presets) for `4×512K`, `8×512K`, `2×1M`, `1×1M`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking counts against this cap) |
| **Sampling** | temp **1.0** · top_p **0.95** · top_k **64** |
| **Thinking** | **Cannot be switched off.** `--reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`b13499`** (`79513e8`, CUDA 13.5, `sm_120a`) |

## What Changes vs. Muse Glimmer 1.0

Muse Glimmer 1.5 keeps the same 29.6B dense backbone (52 layers, `[Local, Local, Local, Global]` repeating: 39 SWA-2048 layers + 13 global layers, GQA 32Q / 2KV, head_dim 128), but changes four concrete details — do not copy flags from [Dual-RTX6000-Muse-Glimmer.md](Dual-RTX6000-Muse-Glimmer.md):

1. **`reasoning_effort` replaces `reasoning_strength`:** The 1.5 chat template reads `reasoning_effort` (`low`, `medium`, `high`, `xhigh`; default `xhigh`) and maps it internally to `Reasoning strength: 8 / 32 / 256 / 512`. Pass `--reasoning-effort high` on `llama-server` (or `"reasoning_effort": "low"` / `"chat_template_kwargs": {"reasoning_effort": "low"}` per request). Thinking still **cannot** be switched off (`--reasoning off` is a no-op).
2. **Native 1M+ context fits `4 × 1M` on one 96 GB card:** GGUF `context_length` is natively **1,048,576** (no `--override-kv` hack needed). Because only 13 of 52 layers are global and each has just 2 KV heads, `q8_0/q8_0` KV adds only ~8.0 GiB per full 1M slot — and the 5-layer DFlash-2 drafter uses SWA-2048 on all 5 layers, so its KV stays tiny regardless of context length. Four simultaneous full-1M slots use **68.0 GiB** with **27.6 GiB** free.
3. **Upstream `llama.cpp` `master` + `draft-dflash2` + 1.5 `mmproj`:** Requires upstream `master` **`b13499` (`79513e8`)** or newer (PR [#35153](https://github.com/ggml-org/llama.cpp/pull/35153) `b4db4ebf88c5` for 1.5 vision/video `ij` position encoding + `draft-dflash2` speculative decoding). **Do not use `llama-cpp-turboquant`** or the 1.0 `mmproj` / 1.0 `draft-dflash` drafter. Always use the **BF16** projector on CUDA (AtomicChat measured repeated characters with the F16 projector on GPU unless offloaded to CPU via `--no-mmproj-offload`).
4. **DFlash-2 `n_max` depends on concurrency:** For solo `1 × 1M` (`--parallel 1`), `--spec-draft-n-max 15` gives peak decode (**166.8 t/s** greedy / **146.9 t/s** `temp=1.0`, ~**3.0–3.4×** over vanilla `Q8_0`). Under multi-stream concurrency (`--parallel 4` / `8`), **`--spec-draft-n-max 7`** beats both `n=3` and `n=15` (**270.9 vs. 242.7 / 239.3 t/s** on `4 × 512K`, **284.6 t/s** on `4 × 1M`, **328.3 t/s** on `8 × 512K`).

## Measured on This Card (GPU 2, RTX PRO 6000 Max-Q @ 300 W)

Tested 2026-12-18 on upstream `llama.cpp` `master` **`b13499`** (`79513e8`), `CUDA_VISIBLE_DEVICES=2`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision projector loaded (`--image-max-tokens 4096`):

### Raw `llama-bench` (no DFlash-2, `pp512` / `tg128`, `-fa 1 -ngl 99 -r 3`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Quality vs original BF16 (AtomicChat eval) |
| --- | ---: | ---: | ---: | --- |
| **`Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf`** | **27.57 GiB** | **3,822.3** | **50.77** | Top-1 `95.729%` · Mean KL `0.01688` (baked uncensored) |
| `Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf` | 21.28 GiB | 2,917.6 | 59.74 | Top-1 `95.723%` · Mean KL `0.01803` (baked uncensored) |

### Live `llama-server` — Single-Stream DFlash-2 Sweep (`524288` ctx, Rust SPSC prompt + BF16 vision projector)

| Configuration | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | --- |
| **`Uncensored-Q8_0` + DFlash-2 `Q8_0` (`n=15`)** ✅ **Fastest Solo** | 40,432 MiB (39.5 GiB) | **166.8 t/s** *(24.9% acc, 3.37×)* | **146.9 t/s** *(21.9% acc, 2.97×)* | 306.9 W / 37 °C |
| `Uncensored-Q8_0` + DFlash-2 `Q4_0` (`n=15`) ✅ | 39,112 MiB (38.2 GiB) | 162.5 t/s *(23.5% acc)* | **147.0 t/s** *(20.8% acc)* | 305.9 W / 37 °C |
| `Uncensored-Q8_0` + DFlash-2 `Q8_0` (`n=11`) | 40,432 MiB (39.5 GiB) | 159.7 t/s *(31.4% acc)* | 120.2 t/s *(21.3% acc)* | 305.8 W / 37 °C |
| **`Uncensored-Q8_0` + DFlash-2 `Q8_0` (`n=7`)** ✅ **Best All-Round** | 40,432 MiB (39.5 GiB) | **158.6 t/s** *(44.6% acc)* | 127.9 t/s *(33.9% acc)* | 304.8 W / 37 °C |
| `Uncensored-Q8_0` + DFlash-2 `Q4_0` (`n=7`) | 39,112 MiB (38.2 GiB) | 150.1 t/s *(41.2% acc)* | 141.1 t/s *(38.1% acc)* | 305.0 W / 37 °C |
| `Uncensored-Q8_0` + DFlash-2 `Q8_0` (`n=3`) | 40,432 MiB (39.5 GiB) | 108.4 t/s *(67.4% acc)* | 94.1 t/s *(53.8% acc)* | 302.6 W / 38 °C |
| `Uncensored-Q8_0` (no DFlash-2) | 37,310 MiB (36.4 GiB) | 49.5 t/s | 49.4 t/s | 306.7 W / 37 °C |
| `Uncensored-Q6_K` + DFlash-2 `Q8_0` (`n=7`) ✅ | 34,310 MiB (33.5 GiB) | **165.4 t/s** *(42.6% acc)* | 139.3 t/s *(33.5% acc)* | 305.3 W / 38 °C |
| `Uncensored-Q6_K` + DFlash-2 `Q8_0` (`n=15`) ✅ | 34,310 MiB (33.5 GiB) | 155.8 t/s *(22.4% acc)* | **146.6 t/s** *(20.6% acc)* | 303.1 W / 38 °C |
| `Uncensored-Q6_K` + DFlash-2 `Q4_0` (`n=15`) | 32,990 MiB (32.2 GiB) | 156.9 t/s *(21.9% acc)* | 116.2 t/s *(14.3% acc)* | 305.1 W / 38 °C |
| `Uncensored-Q6_K` (no DFlash-2) | 31,188 MiB (30.5 GiB) | 58.3 t/s | 58.3 t/s | 300.9 W / 38 °C |

### Live `llama-server` — Concurrent Streams (`DFlash-2 Q8_0`, `temp=1.0`, `--no-kv-unified`)

| Profile | Weights | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **4-Lane Native 1M (Primary)** ✅ | `Q8_0` | `--ctx-size 4194304 --parallel 4 --no-kv-unified` (`n=7`) | **1,048,576** (1M) | **69,588 MiB (68.0 GiB)** | **74.5–86.1 t/s** each | **284.6 t/s** *(38 °C)* |
| **8-Lane 512K Swarm** ✅ | `Q8_0` | `--ctx-size 4194304 --parallel 8 --no-kv-unified` (`n=7`) | **524,288** (512K) | **69,484 MiB (67.9 GiB)** | **43.2–61.6 t/s** each | **328.3 t/s** *(39 °C)* |
| **4-Lane 512K Squad** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` (`n=7`) | **524,288** (512K) | **52,882 MiB (51.6 GiB)** | **70.5–87.7 t/s** each | **270.9 t/s** *(242.7 @ `n=3`, 239.3 @ `n=15`)* |
| *4-Lane 512K (no DFlash-2 baseline)* | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | 524,288 (512K) | 49,610 MiB (48.4 GiB) | 41.2–41.3 t/s each | 160.8 t/s *(38 °C)* |
| **8-Lane 256K Swarm** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` (`n=7`) | **262,144** (256K) | **53,034 MiB (51.8 GiB)** | **39.8–72.9 t/s** each | **303.9 t/s** *(39 °C)* |
| **2-Lane Native 1M** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 2 --no-kv-unified` (`n=7`) | **1,048,576** (1M) | **53,192 MiB (51.9 GiB)** | **118.2–131.9 t/s** each | **225.3 t/s** *(38 °C)* |
| **1-Lane Native 1M Solo** ✅ | `Q8_0` | `--ctx-size 1048576 --parallel 1` (`n=15`) | **1,048,576** (1M) | **44,994 MiB (43.9 GiB)** | **112–167 t/s** | 112–167 t/s *(38 °C)* |
| **4-Lane Native 1M (`Q6_K` alt)** ✅ | `Q6_K` | `--ctx-size 4194304 --parallel 4 --no-kv-unified` (`n=7`) | **1,048,576** (1M) | **63,466 MiB (62.0 GiB)** | **69.5–82.8 t/s** each | **267.5 t/s** *(39 °C)* |
| **4-Lane 512K (`Q6_K` alt)** ✅ | `Q6_K` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` (`n=7`) | **524,288** (512K) | **46,760 MiB (45.7 GiB)** | **75.0–77.6 t/s** each | **285.7 t/s** *(40 °C)* |
| **8-Lane 512K (`Q6_K` alt)** ✅ | `Q6_K` | `--ctx-size 4194304 --parallel 8 --no-kv-unified` (`n=7`) | **524,288** (512K) | **63,360 MiB (61.9 GiB)** | **41.2–62.8 t/s** each | **313.3 t/s** *(40 °C)* |
| **1-Lane Native 1M (`Q6_K` alt)** ✅ | `Q6_K` | `--ctx-size 1048576 --parallel 1` (`n=15`) | **1,048,576** (1M) | **38,872 MiB (38.0 GiB)** | **121–165 t/s** | 121–165 t/s *(38 °C)* |

*(Live functional verification on Primary `Q8_0` `4 × 1M`: `reasoning_effort` scaled cleanly from `low` [82 chars] → `medium` [242 chars] → `high` [454 chars] with exact answers and `finish_reason: stop`, both via `chat_template_kwargs` and top-level OpenAI `reasoning_effort`; live OpenAI `ls` tool call emitted clean `finish_reason: tool_calls`, separated `reasoning_content`, and valid JSON `{"path":"/data/AIML/models"}`; BF16 vision identified a synthetic red/blue split PNG accurately on the first try with zero repetition.)*

## Weights

All files below live under `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` on this workstation.

1. **Primary — Baked Uncensored `Q8_0` + BF16 Vision Projector** from [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (27.58 GiB + 3.59 GiB projector). Bakes a rank-1 refusal-direction ablation across all 105 residual-stream writes (all 52 blocks + token embedding) with zero runtime LoRA penalty, highest prompt prefill (**3,822 t/s**), highest `4 × 1M` (**284.6 t/s**) and `8 × 512K` (**328.3 t/s**) aggregate throughput, and **27.6 GiB** VRAM free even at `4 × 1M`.
2. **Drafter — DFlash-2 `Q8_0` (or `Q4_0`)** from [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) (`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.76 GiB; `Q4_0` is 1.47 GiB). AtomicChat's repo does not bundle a drafter, but Meta's DFlash-2 assistant matches the exact architecture and vocab (`block_size=16`, `n_extract=5`) and delivers **~3×** solo speedup and **+68–77%** 4-lane aggregate speedup with lossless speculative verification.
3. **Optional — Baked Uncensored `Q6_K`** from the same AtomicChat repo (21.30 GiB). Nearly identical Top-1 agreement to `Q8_0` (`95.723%` vs. `95.729%`), faster unassisted decode (**59.7 vs. 50.8 t/s**), and saves **6.0 GiB** VRAM across every preset.
4. **Optional — Censored Official Weights:** [AtomicChat/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF), [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF), [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (includes `UD-Q4_K_XL` / `NVFP4` conversions of Meta's QAD checkpoints), or [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). AtomicChat also provides `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` (8.6 MB) to apply the edit at runtime to any standard GGUF via `--lora` (slower than baked weights). Original BF16 reference: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

```bash
mkdir -p /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# Primary: AtomicChat baked uncensored Q8_0 + BF16 vision projector
# (Add Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf if you also want the 21.3 GiB alt)
hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# DFlash-2 speculative drafter (2.96 GB Q8_0; add Q4_0 if you want the 1.57 GB alt)
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

## Build

Separate upstream `sm_120` tree on the fast secondary NVMe (`/data/AIML/llama.cpp-muse`) so the tested Inkling `12843` tree (`~/Documents/GitHub/llama.cpp-inkling`) stays untouched and new builds stay off the system drive. Requires **upstream `master` `b13499` (`79513e8`) or newer** (includes PR [#35153](https://github.com/ggml-org/llama.cpp/pull/35153) `b4db4ebf88c5` for Muse Glimmer 1.5 `ij` vision/video, `draft-dflash2`, and `#35118` strided attention output gate).

```bash
cd /data/AIML
gh repo clone ggml-org/llama.cpp llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd /data/AIML/llama.cpp-muse
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

CMake rewrites `"120"` to `120a` (`Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`) and compiles FlashAttention kernels for `f16`, `bf16`, `q8_0`, `q4_0`, and `f8_e4m3`. Built on this workstation with CUDA 13.5 (`nvcc` 13.5.79, GCC 15.2.0) and driver `595.112.07`. The same `/data/AIML/llama.cpp-muse` tree also runs [Qwen4-35B-A3B](Dual-RTX6000-Qwen4-35B-A3B.md) once updated to `055a5ff`+. Video inputs additionally require `ffmpeg` and `ffprobe` on `PATH`.

## Server

Check `nvidia-smi` first. If the target 6000 Max-Q is no longer index 2, change `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` — that kills every server on this multi-GPU workstation.

### Primary — 4-Lane Native 1M Squad: Baked Uncensored `Q8_0` + DFlash-2 `Q8_0` `n=7` (`4 × 1M`)

Gives every lane of a 4-agent squad Muse Glimmer 1.5's full **1,048,576 private context** in **68.0 GiB VRAM** (`69,588 MiB`, **27.6 GiB** free), **284.6 t/s aggregate** (**74.5–86.1 t/s** per stream), and **~128–159 t/s** during single-lane phases — running at **38 °C** with BF16 vision active.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=2 ./llama-server \
  --model /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  --model-draft /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --n-gpu-layers-draft all \
  --mmproj /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-gpu2 \
  --host 127.0.0.1 --port 8086 \
  --ctx-size 4194304 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --n-predict 32768
```

*(Second 6000 mirror: change `CUDA_VISIBLE_DEVICES=2` → `3`, `--port 8086` → `8087`, and `--alias muse-glimmer-1.5-gpu2` → `muse-glimmer-1.5-gpu3`.)*

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel` (and `--spec-draft-n-max` for solo), and match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` / `n-max` with | Pi `contextWindow` | VRAM (`Q8_0` + DFlash-2 `Q8_0`) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane Native 1M (Primary)** | `--ctx-size 4194304 --parallel 4 --no-kv-unified --spec-draft-n-max 7` | **`1048576`** | 68.0 GiB (`69,588 MiB`) | 4-lane `pi-subagents` squads where every agent gets full **1M** private context (**284.6 t/s** agg) |
| **4-Lane 512K Squad** | `--ctx-size 2097152 --parallel 4 --no-kv-unified --spec-draft-n-max 7` | **`524288`** | 51.6 GiB (`52,882 MiB`) | Lean 4-lane squads with **44.0 GiB** free (**270.9 t/s** agg) |
| **8-Lane 512K Swarm** | `--ctx-size 4194304 --parallel 8 --no-kv-unified --spec-draft-n-max 7` | **`524288`** | 67.9 GiB (`69,484 MiB`) | Two concurrent 4-lane squads or 8 parallel agents (**328.3 t/s** agg, 512K each) |
| **8-Lane 256K Swarm** | `--ctx-size 2097152 --parallel 8 --no-kv-unified --spec-draft-n-max 7` | **`262144`** | 51.8 GiB (`53,034 MiB`) | High-fan-out swarm with extra VRAM margin (**303.9 t/s** agg) |
| **2-Lane Native 1M** | `--ctx-size 2097152 --parallel 2 --no-kv-unified --spec-draft-n-max 7` | **`1048576`** | 51.9 GiB (`53,192 MiB`) | 2 parallel full-1M agents at **118–132 t/s** each (**225.3 t/s** agg) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 15` *(drop `--no-kv-unified`)* | **`1048576`** | 43.9 GiB (`44,994 MiB`) | Single interactive Pi session at peak solo speed (up to **166.8 t/s** greedy / **146.9 t/s** `temp=1.0`, **51.7 GiB** free) |

### Alternative Weights & Stacks (Same Port 8086 & Alias)

- **Baked Uncensored `Q6_K` + DFlash-2 `Q8_0` (`n=7`):** swap `--model` to `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf`. Tested across `4 × 1M` (**62.0 GiB**, 267.5 t/s agg), `4 × 512K` (**45.7 GiB**, **285.7 t/s** agg), `8 × 512K` (**61.9 GiB**, 313.3 t/s agg), and `1 × 1M` (**38.0 GiB**, 121–165 t/s).
- **Lighter Drafter (`DFlash-2 Q4_0`):** swap `--model-draft` to `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (saves ~1.29 GiB VRAM; matched `DFlash-2 Q8_0` at **147.0 t/s** solo `temp=1.0` with `n=15`).
- **Text-only:** drop `--mmproj` and `--image-max-tokens 4096` (~3.6 GiB saved). **Without DFlash-2:** drop `--model-draft`, `--spec-type`, `--spec-draft-n-max`, and `--n-gpu-layers-draft` (~3.1 GiB saved; 49.4 t/s solo / 160.8 t/s 4-lane).
- **Standard (censored) GGUF + LoRA:** pass a standard GGUF from `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` (or `ggml-org` / `unsloth`) plus `--lora /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf`. Baked files are strongly preferred for speed.
- **Native NVFP4 on Blackwell (non-GGUF):** Meta also ships QAD-trained `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` for **SGLang** (`PR #59492`) and **vLLM** (`PR #75696`) using native Blackwell NVFP4 Tensor Cores (and `meta-models/muse-inference`). Those run outside GGUF/`llama.cpp`.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2` | GPU 2, RTX PRO 6000 Blackwell Max-Q, 97,887 MiB (95.6 GiB), CC 12.0, bus `00000000:C1:00.0`, 300 W default limit. Index 0 is the desktop 2000; index 1 is the 5000; index 3 (`00000000:E1:00.0`) is the second 6000 |
| `--split-mode none` | Prevents accidental layer splitting across the other GPUs if the mask is dropped |
| `--fit off` | Keeps `--ctx-size` pinned across all private slots |
| `--n-gpu-layers all` / `--n-gpu-layers-draft all` | Keeps all 52 target layers and all 5 DFlash-2 drafter layers resident on GPU 2 |
| `--spec-type draft-dflash2 --spec-draft-n-max 7` | DFlash-2 (`block_size=16`, `n_extract=5`, SWA-2048 drafter). `n=7` wins 4-stream and 8-stream aggregate throughput (`270.9–328.3 t/s`) while staying fast solo (`128–159 t/s`). Raise to `n=15` for dedicated `--parallel 1` solo runs (`147–167 t/s`) |
| `--mmproj ...-BF16.gguf --image-max-tokens 4096` | 1.5 perception encoder (`~1.8B` ViT-G/14, `ij` position encoding + video support). Use **BF16** on CUDA; F16 on GPU can emit repeated tokens unless `--no-mmproj-offload` is set |
| `--ctx-size 4194304 --parallel 4 --no-kv-unified` | Divides 4M total KV into **4 private slots of 1,048,576** (`n_ctx_slot = n_ctx / parallel`). `--no-kv-unified` prevents one long stream from evicting sibling streams |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | 13 global layers × 2 KV heads at `q8_0/q8_0` cost only ~8.0 GiB per 1M tokens (39 SWA-2048 layers + 5 SWA-2048 drafter layers add minimal fixed overhead). Do **not** pass `--swa-full` |
| `--jinja --reasoning-effort high` | Embedded Muse 1.5 template (required for ATEM tool calls and `reasoning_content` split). `high` is the balanced coding/agent default (`low` / `medium` / `high` / `xhigh`; template default if omitted is `xhigh`). **`--reasoning off` is a no-op** |
| `--temp 1.0 --top-p 0.95 --top-k 64` | Official Meta sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)); never stop on `<|eom|>` |
| `--n-predict 32768` | Thinking tokens count against the output cap. Keeps long `high`/`xhigh` coding turns from hitting `finish_reason: length` mid-thought with empty `content` |

## Confirm

Expected startup lines on `b13499` (`79513e8`) for the Primary `4 × 1M` command (~2.6 s load time):

```text
srv    load_model: loading model '/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf'
common_speculative_init_result: loading draft model '/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 1048576, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'
common_speculative_impl_draft_dflash: - n_max=7, n_min=0, p_min=0.00
common_speculative_impl_draft_dflash: - block_size=16, mask_token_id=201818, n_extract=5
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8086
```

Verify reasoning split and `reasoning_effort` override:

```bash
curl -s --noproxy '*' http://127.0.0.1:8086/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-gpu2",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content  :', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 2 under load:

```bash
nvidia-smi -i 00000000:C1:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expect `~69,588 MiB` (68.0 GiB) on `Q8_0` `4 × 1M`, `37–40 °C`, and `~290–305 W / 300.00 W` under sustained multi-stream decode.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`1048576`** for the Primary `4 × 1M` command (`524288` for `4×512K` or `8×512K`, `262144` for `8×256K`, `1048576` for `2×1M` or `1×1M`). Never set `contextWindow` to the combined total `4194304`. Save to `~/.pi/agent/models.json` and restart Pi.

*(For the second 6000 on GPU 3, change port `8086` → `8087` and `id` → `muse-glimmer-1.5-gpu3`.)*

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8086/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "muse-glimmer-1.5-gpu2",
          "name": "Muse Glimmer 1.5 30B Uncensored Q8_0 + DFlash-2 n=7 (4x1M q8/q8) - RTX PRO 6000",
          "contextWindow": 1048576,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

`PI_CODING_AGENT_DIR` isolates Pi models, settings, and sessions inside a project folder:

```bash
mkdir -p .pi/agent
```

Write the JSON above to `.pi/agent/models.json` and write `.pi/agent/settings.json` (run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents` once if not yet installed):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "muse-glimmer-1.5-gpu2",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-gpu2",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

```bash
PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi
```

This card runs the same 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — with every specialist lane receiving a full **1M-token private window** at **75–86 t/s per lane** (or **8 parallel 512K lanes** at **328.3 t/s aggregate** on the `8 × 512K` preset).

## See Also

- Model repos: [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) · [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) · [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
- Sibling RTX PRO 6000 guides: [Dual-RTX6000-Qwen4-35B-A3B.md](Dual-RTX6000-Qwen4-35B-A3B.md) · [Dual-RTX6000-Inkling-2-Mini.md](Dual-RTX6000-Inkling-2-Mini.md) · [Dual-RTX6000-Muse-Glimmer.md](Dual-RTX6000-Muse-Glimmer.md) (1.0) · [Dual-RTX6000-Qwen3.8.md](Dual-RTX6000-Qwen3.8.md)
- Pi harness rules & multi-agent workflows: [agentic-harnesses.md — Muse](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent) · [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-12-18 (upstream `llama.cpp` `b13499` / `79513e8`: baked Uncensored `Q8_0` + DFlash-2 `Q8_0` `n=7` + BF16 vision, Primary `4 × 1M` squad mode + `4×512K` / `8×512K` / `8×256K` / `2×1M` / `1×1M` presets & `Q6_K` alts, tested on GPU 2)

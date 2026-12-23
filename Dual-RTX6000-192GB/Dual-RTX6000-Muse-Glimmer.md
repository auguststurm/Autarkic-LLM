# RTX PRO 6000 Blackwell Max-Q (96 GB) - Muse Glimmer 30B (1.0) Heretic

> ✅ **Tested** on GPU 2 (2026-12-22, upstream `llama.cpp` `master` **`055a5ff`**). Primary command (**Bartowski imatrix `darkc0de` Heretic `Q8_0` + Apache 2.0 `incoai` DFlash-2 `Q8_0` `n=7` + BF16 vision**, **`4 × 131K`**) ran at **39.5 GiB** VRAM (**445.9 t/s** wall aggregate, **128.0 to 142.1 t/s** per stream, **38 °C**, **56.1 GiB** free). Verified presets reach **284.5 t/s** greedy / **280.0 t/s** `temp=1.0` at **`1 × 131K`** solo (`n=15`, **5.7×** over vanilla `Q8_0`), **489.4 t/s** at **`8 × 131K`** (43.9 GiB), and **406.5 t/s** at **`4 × 262K`** extended (43.6 GiB). Live checks passed `reasoning_strength` (`low`/`medium`/`high`), executable Python codegen, multi-step OpenAI tool calls, BF16 vision, and dark-fiction creative writing without refusals.

This guide targets **one** RTX PRO 6000 Blackwell Max-Q Workstation Edition on Forge: GPU index **2**, **97,887 MiB (95.6 GiB)**, compute capability **12.0**, bus `00000000:C1:00.0`, default power limit **300 W** (range 250 to 325 W). Port **8096**, alias `muse-glimmer-gpu2`.

To mirror on the second 6000 (index **3**, bus `00000000:E1:00.0`, same 97,887 MiB), change `CUDA_VISIBLE_DEVICES=2` to `3`, `--port 8096` to `8097`, and `--alias muse-glimmer-gpu2` to `muse-glimmer-gpu3`. Index 0 is the 16 GB desktop GPU; index 1 is the RTX PRO 5000 (port 8095 serves Muse 1.0 on GPU 1). If GPU 2 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8096\b'` returns nothing and `nvidia-smi -i 00000000:C1:00.0` shows GPU 2 idle (~23 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf` (29.61 GB decimal, **27.58 GiB**; Apache 2.0, Heretic v1.4.0, KL `0.0743`, Bartowski imatrix) |
| **Drafter (DFlash-2)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf` (2.96 GB decimal, **2.76 GiB**; Apache 2.0 `incoai`), `--spec-type draft-dflash2 --spec-draft-n-max 7` (`n=15` for solo) |
| **Projector (Vision)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf` (3.85 GB decimal, **3.58 GiB**), `--image-max-tokens 4096` |
| **Streams / Context (Primary)** | `--ctx-size 524288`, `--parallel 4 --no-kv-unified` -> **4 private slots × 131,072 (131K)** (**40,494 MiB / 39.5 GiB** VRAM, **56.1 GiB** free; see [Parallel Stream Presets](#parallel-stream-presets) for `1×131K`, `2×131K`, `8×131K`, and `4×262K` extended) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Meta defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --chat-template-kwargs '{"reasoning_strength":"high"}'` (`low` / `medium` / `high` / `xhigh`; use `low` for creative fiction and dialogue) |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (CUDA 13.5, `sm_120a`) |

## Why Muse 1.0 Heretic `Q8_0` + DFlash-2 Wins

Muse Glimmer 1.0 (`meta-models/Muse-Glimmer-30B`, August 2026, Apache 2.0) scored **1,804.6 Elo** (`12.35` low slop) on EQ-Bench Creative Writing v3, retaining stronger prose voice than coding-tuned Muse Glimmer 1.5. Live A/B testing on GPU 2 set four key choices:

1. **Heretic (`bartowski/darkc0de`) beat `Zapdev-Labs` Abliterated on prose, template cleanliness, and speed:** Both builds wrote gritty crime-noir and dark moral fiction with zero refusals. `darkc0de` Heretic v1.4.0 (published **KL divergence `0.0743`** vs. original BF16) produced sharper subtext and fewer continuity slips, keeps Meta's clean vanilla chat template (Zapdev-Labs injects a 2,300-char robotic "Operator Sovereignty" persona whenever no system prompt is sent), and achieved higher draft acceptance.
2. **Apache 2.0 `incoai` DFlash-2 beat DFlash 1.0 and delivers up to 5.7× speedup:** `Muse-Glimmer-30B-DFlash2-Q8_0.gguf` jumped single-stream `Q8_0` from **49.5 t/s** to **284.5 t/s** greedy / **280.0 t/s** `temp=1.0` (`n=15`) and pushed `4 × 131K` from **149.0 t/s** to **445.9 t/s** (`n=7`, 72.8% acceptance), outpacing Zapdev's DFlash 1.0 drafter on both models.
3. **`Q8_0` beats `Q6_K_L` and `Q6_K` on precision, prefill, and `4 × 131K` throughput:** Because 131K `q8_0/q8_0` KV costs only ~1.1 GiB per slot (39 SWA-2048 + 13 global 2-KV-head layers), full `Q8_0` + DFlash-2 + BF16 vision fits `4 × 131K` in **39.5 GiB** (56.1 GiB free), runs **+29% faster prompt prefill** (`3,897` vs. `3,029 t/s`), and beats both 6-bit quants at `1 × 131K` `temp=1.0` (**280.0** vs. `263.8`/`245.3 t/s`) and `4 × 131K` (**445.9** vs. `409.6`/`385.4 t/s`).
4. **Use `reasoning_strength`, not `reasoning_effort`:** Muse 1.0's template reads `reasoning_strength` (`low`, `medium`, `high`, `xhigh`). Keep `high` for agents and outlining, and send `"chat_template_kwargs": {"reasoning_strength": "low"}` for creative short stories and dialogue passes.

## Measured on This Card (GPU 2, RTX PRO 6000 Max-Q @ 300 W)

Tested 2026-12-22 on upstream `llama.cpp` `master` **`055a5ff`**, `CUDA_VISIBLE_DEVICES=2`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision projector loaded (`--image-max-tokens 4096`):

### Raw `llama-bench` (no drafter, `-p 512 -n 128 -ngl 99 -fa 1 -sm none -r 3`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf`** | **27.57 GiB** | **3,896.94 ± 160.30** | 50.80 ± 0.05 | Primary; KL `0.0743`, fastest prefill + highest DFlash-2 acc |
| `darkc0de_Muse-Glimmer-30B-heretic-Q6_K_L.gguf` | 22.40 GiB | 3,028.65 ± 44.97 | 58.74 ± 0.06 | `Q8_0` embed/output; peak `8×131K` alt (`557.3 t/s`) |
| `darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf` | 21.79 GiB | 3,030.54 ± 49.19 | **59.21 ± 0.08** | Smallest 6-bit alt |
| *`Muse-Glimmer-30B-Abliterated-Q8_0.gguf` (Zapdev A/B)* | 27.57 GiB | 3,847.51 ± 107.35 | 50.83 ± 0.02 | Lower prose coherence + hidden default persona in template |

### Live `llama-server` - Single-Stream DFlash-2 Sweep (`1 × 131K`, BF16 vision loaded)

| Configuration | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | --- |
| **`Heretic Q8_0` + `DFlash2 Q8_0` (`n=15`)** ✅ **Fastest Solo (`temp=1.0`)** | **37,238 MiB (36.4 GiB)** | **284.5 t/s** *(49.0% acc, 5.7×)* | **280.0 t/s** *(46.5% acc, 5.7×)* | 305.6 W / 38 °C |
| `Heretic Q8_0` + `DFlash2 Q4_K_M` (`n=15`) ✅ | 35,986 MiB (35.1 GiB) | **303.6 t/s** *(51.6% acc)* | 235.1 t/s *(36.8% acc)* | 296.6 W / 38 °C |
| `Heretic Q8_0` + `DFlash2 Q8_0` (`n=11`) | 37,238 MiB (36.4 GiB) | 260.3 t/s *(59.3% acc)* | 212.3 t/s *(44.8% acc)* | 305.5 W / 38 °C |
| **`Heretic Q8_0` + `DFlash2 Q8_0` (`n=7`)** ✅ **Best All-Round** | **37,238 MiB (36.4 GiB)** | 208.8 t/s *(65.9% acc)* | 217.8 t/s *(67.5% acc)* | 302.4 W / 38 °C |
| `Heretic Q8_0` + `DFlash2 Q4_K_M` (`n=7`) | 35,986 MiB (35.1 GiB) | 226.2 t/s *(71.0% acc)* | 243.2 t/s *(75.1% acc)* | 300.6 W / 37 °C |
| `Heretic Q8_0` + `DFlash2 Q8_0` (`n=3`) | 37,234 MiB (36.4 GiB) | 123.9 t/s *(82.7% acc)* | 122.4 t/s *(80.0% acc)* | 301.3 W / 38 °C |
| `Heretic Q8_0` (no drafter baseline) | 33,856 MiB (33.1 GiB) | 49.5 t/s | 49.5 t/s | 302.3 W / 38 °C |
| `Heretic Q6_K_L` + `DFlash2 Q8_0` (`n=15`) | 31,948 MiB (31.2 GiB) | 262.8 t/s *(42.7% acc)* | 263.8 t/s *(41.5% acc)* | 305.0 W / 38 °C |
| `Heretic Q6_K` + `DFlash2 Q8_0` (`n=15`) | 31,638 MiB (30.9 GiB) | 288.3 t/s *(48.6% acc)* | 245.3 t/s *(37.9% acc)* | 304.6 W / 38 °C |

### Live `llama-server` - Concurrent Streams (`DFlash2 Q8_0`, `temp=1.0`, `--no-kv-unified`, BF16 vision)

| Profile | Weights | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed (Wall / Sum) |
| --- | --- | --- | ---: | ---: | --- | --- |
| **4-Lane 131K Squad (Primary)** ✅ | `Q8_0` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`n=7`) | **131,072** (131K) | **40,494 MiB (39.5 GiB)** | **128.0 to 142.1 t/s** | **445.9 / 548.7 t/s** *(72.8% acc, 38 °C)* |
| *4-Lane 131K (`n=15`)* ✅ | `Q8_0` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`n=15`) | 131,072 (131K) | 40,494 MiB (39.5 GiB) | 134.0 to 155.5 t/s | **454.3 / 576.6 t/s** *(44.6% acc, 39 °C)* |
| *4-Lane 131K (`n=3`)* ✅ | `Q8_0` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`n=3`) | 131,072 (131K) | 40,494 MiB (39.5 GiB) | 80.0 to 92.5 t/s | 265.6 / 344.4 t/s *(79.6% acc, 39 °C)* |
| *4-Lane 131K (no drafter)* ✅ | `Q8_0` | `--ctx-size 524288 --parallel 4 --no-kv-unified` | 131,072 (131K) | 37,056 MiB (36.2 GiB) | 39.1 to 41.5 t/s | 149.0 / 159.1 t/s *(39 °C)* |
| **8-Lane 131K Swarm** ✅ | `Q8_0` | `--ctx-size 1048576 --parallel 8 --no-kv-unified` (`n=7`) | **131,072** (131K) | **44,954 MiB (43.9 GiB)** | **73.1 to 88.4 t/s** | **489.4 / 628.3 t/s** *(66.2% acc, 39 °C)* |
| **2-Lane 131K Dual** ✅ | `Q8_0` | `--ctx-size 262144 --parallel 2 --no-kv-unified` (`n=7`) | **131,072** (131K) | **38,262 MiB (37.4 GiB)** | **156.9 to 183.6 t/s** | **308.4 / 340.4 t/s** *(65.8% acc, 38 °C)* |
| **4-Lane 262K Extended** ✅ | `Q8_0` | `--ctx-size 1048576 --parallel 4 --no-kv-unified` + `--override-kv` | **262,144** (262K) | **44,670 MiB (43.6 GiB)** | **112.5 to 134.9 t/s** | **406.5 / 479.4 t/s** *(65.5% acc, 39 °C)* |
| `4-Lane 131K (Q6_K_L alt)` ✅ | `Q6_K_L` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`n=7`) | 131,072 (131K) | 35,202 MiB (34.4 GiB) | 107.2 to 130.9 t/s | 409.6 / 478.0 t/s *(64.5% acc, 39 °C)* |
| `8-Lane 131K (Q6_K_L alt)` ✅ | `Q6_K_L` | `--ctx-size 1048576 --parallel 8 --no-kv-unified` (`n=7`) | 131,072 (131K) | 39,664 MiB (38.7 GiB) | 74.4 to 88.6 t/s | **557.3 / 664.3 t/s** *(67.3% acc, 39 °C)* |
| `4-Lane 131K (Q6_K alt)` ✅ | `Q6_K` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`n=7`) | 131,072 (131K) | 34,894 MiB (34.1 GiB) | 106.2 to 127.7 t/s | 385.4 / 473.6 t/s *(62.7% acc, 39 °C)* |
| `8-Lane 131K (Q6_K alt)` ✅ | `Q6_K` | `--ctx-size 1048576 --parallel 8 --no-kv-unified` (`n=7`) | 131,072 (131K) | 39,354 MiB (38.4 GiB) | 69.2 to 81.6 t/s | 483.2 / 605.1 t/s *(61.6% acc, 40 °C)* |

*(Warm load time: **2.8 to 3.2 s**. Runs briefly touched `0x0000000000000004` [300 W Max-Q SW power cap] with zero thermal throttling at 37 to 40 °C. Creative-prose tokens run at ~105 to 127 t/s solo vs. 218 to 285 t/s on structured code due to lower speculative acceptance on high-entropy prose.)*

*(Live quality gate passed on Primary `Q8_0` `4 × 131K`: `reasoning_strength` scaled cleanly across `low` [93 reasoning chars] -> `medium` [112 chars] -> `high` [216 chars], returning exact `1591` with `finish_reason: stop`; generated Python Kahn's topological sort with cycle detection compiled and passed all assertions at **216.4 t/s**; multi-step OpenAI `list_dir` tool call emitted exact JSON `{"path":"/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 vision identified a synthetic 256×256 split red/blue PNG accurately: `"The image shows red on the left side and blue on the right side."`)*

## Weights (No Hugging Face Account Needed)

Store all files under `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF` (shared with [RTX-PRO-5000-Muse-Glimmer.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md)). Both repos are public and ungated (create a free optional HF token only if you hit anonymous rate limits):

1. **Primary - Bartowski `darkc0de` Heretic `Q8_0` + BF16 Vision Projector** from [bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF](https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF) (**27.58 GiB** + **3.58 GiB**). Full 8-bit weights, reproducible Heretic v1.4.0 (`KL 0.0743`), Apache 2.0.
2. **Drafter - `incoai` DFlash-2 `Q8_0`** from [incoai/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) (**2.76 GiB**, Apache 2.0; optional `Q4_K_M` is **1.53 GiB**).
3. **Optional - Censored Official Weights:** [unsloth/Muse-Glimmer-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF) or [AtomicChat/Muse-Glimmer-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-30B-GGUF).

### Method A - `hf download` (recommended)

```bash
mkdir -p /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF

hf download bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF \
  darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf \
  mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF

hf download incoai/Muse-Glimmer-30B-DFlash2-GGUF \
  Muse-Glimmer-30B-DFlash2-Q8_0.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF
```

### Method B - Zero-install `curl` fallback (auto-resumes)

```bash
mkdir -p /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF
cd /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF

curl -L -C - -o darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf \
  "https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF/resolve/main/darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf"
curl -L -C - -o mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  "https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF/resolve/main/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf"
curl -L -C - -o Muse-Glimmer-30B-DFlash2-Q8_0.gguf \
  "https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF/resolve/main/Muse-Glimmer-30B-DFlash2-Q8_0.gguf"
```

## Build

Follow [_Dual-RTX6000.setup.md#upstream-master](_Dual-RTX6000.setup.md#upstream-master) (reuses `/data/AIML/llama.cpp-muse`). Requires upstream `master` **`055a5ff`** (or `b13499+`) for `muse-glimmer` + `draft-dflash2`. Verified on CUDA 13.5 (`nvcc` 13.5.79, GCC 15.2.0) and driver `595.112.07`.

## Server

Check `nvidia-smi` first. If the target RTX PRO 6000 Max-Q is not index 2, update `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 4-Lane 131K Squad: Heretic `Q8_0` + DFlash-2 `Q8_0` (`n=7`) + BF16 Vision (`4 × 131K`)

Allocates **4 private 131,072-token slots** in **39.5 GiB VRAM** (`40,494 MiB`, **56.1 GiB** free), delivering **445.9 t/s wall aggregate** (**128 to 142 t/s** per stream) at **38 °C**. For creative short stories and episodic scripts, pass `"chat_template_kwargs": {"reasoning_strength": "low"}` per request (or swap `high` to `low` below).

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=2 ./llama-server \
  --model /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf \
  --model-draft /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --mmproj /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-gpu2 \
  --host 127.0.0.1 --port 8096 \
  --ctx-size 524288 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --chat-template-kwargs '{"reasoning_strength":"high"}' \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --n-predict 32768
```

*(Second 6000 mirror: change `CUDA_VISIBLE_DEVICES=2` -> `3`, `--port 8096` -> `8097`, and `--alias muse-glimmer-gpu2` -> `muse-glimmer-gpu3`.)*

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, `--spec-draft-n-max`, or optional `--override-kv`, then match Pi `models.json` `"contextWindow"` to per-slot `n_ctx_slot`:

| Preset | Changes from Primary | Pi `contextWindow` | VRAM (`Q8_0` + DFlash-2) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane 131K Squad (Primary)** | As shown above | **`131072`** | 39.5 GiB (`40,494 MiB`) | 4 parallel agents or writers-room lanes (**445.9 t/s** agg, 56.1 GiB free) |
| **1-Lane 131K Solo (`n=15`)** | `--ctx-size 131072 --parallel 1 --spec-draft-n-max 15` *(drop `--no-kv-unified`)* | **`131072`** | 36.4 GiB (`37,238 MiB`) | Peak single-session speed (**284.5** greedy / **280.0 t/s** `temp=1.0`) |
| **2-Lane 131K Dual** | `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | 37.4 GiB (`38,262 MiB`) | 2 fast parallel sessions at **157 to 184 t/s** each (**308.4 t/s** agg) |
| **8-Lane 131K Swarm** | `--ctx-size 1048576 --parallel 8 --no-kv-unified` | **`131072`** | 43.9 GiB (`44,954 MiB`) | 8 concurrent native-131K lanes (**489.4 t/s** agg; `Q6_K_L` hits **557.3 t/s**) |
| **4-Lane 262K Extended** | `--ctx-size 1048576 --parallel 4 --no-kv-unified --override-kv muse-glimmer.context_length=int:262144,dflash.context_length=int:262144` | **`262144`** | 43.6 GiB (`44,670 MiB`) | Extended 262K context per lane (**406.5 t/s** agg; quality beyond native 131K is less documented) |

## Confirm

Expected startup lines on `055a5ff` for the Primary `4 × 131K` command (~3.2 s warm load):

```text
common_speculative_init_result: loading draft model '/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 131072, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'
common_speculative_impl_draft_dflash: - n_max=7, n_min=0, p_min=0.00
common_speculative_impl_draft_dflash: - block_size=16, mask_token_id=201818, n_extract=5
srv  server_run_i: model loaded
```

Verify reasoning split (`low` vs. `medium` vs. `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-gpu2",
       "chat_template_kwargs":{"reasoning_strength":"low"},
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 2 under load:

```bash
nvidia-smi -i 00000000:C1:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit --format=csv
```

Expect `~40,494 MiB` (39.5 GiB) on Primary `4 × 131K`, `37 to 39 °C`, and `~295 to 305 W / 300.00 W`.

## Pi `models.json`

Match `id` to `--alias` (`muse-glimmer-gpu2`) and `contextWindow` to per-slot `n_ctx_slot` (**`131072`** for Primary `4×131K`; `262144` for `4×262K` extended). Save to `~/.pi/agent/models.json` and restart Pi.

*(For the second 6000 on GPU 3, change port `8096` -> `8097` and `id` -> `muse-glimmer-gpu3`.)*

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8096/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "muse-glimmer-gpu2",
          "name": "Muse Glimmer 30B (1.0) Heretic Q8_0 + DFlash-2 (4x131K q8/q8) - RTX PRO 6000",
          "contextWindow": 131072,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

```bash
mkdir -p .pi/agent
```

Save the JSON above to `.pi/agent/models.json` and the block below to `.pi/agent/settings.json`:

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "muse-glimmer-gpu2",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-gpu2",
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

## See Also

- Machine setup and engine build: [_Dual-RTX6000.setup.md](_Dual-RTX6000.setup.md)
- Sibling 48 GB guide: [RTX-PRO-5000-Muse-Glimmer.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md)
- Muse Glimmer 1.5 (1M+ coding/video): [Dual-RTX6000-Muse-Glimmer-1.5.md](Dual-RTX6000-Muse-Glimmer-1.5.md)
- Model repos: [bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF](https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF) · [incoai/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) · [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-22 (graduated to ✅ Tested on GPU 2 with upstream `llama.cpp` `master` `055a5ff`: Bartowski `darkc0de` Heretic `Q8_0` + Apache 2.0 `incoai` DFlash-2 `Q8_0` + BF16 vision, Primary `4 × 131K` [39.5 GiB, 445.9 t/s agg], `1 × 131K` solo `n=15` [284.5 / 280.0 t/s], `8 × 131K` [489.4 t/s], `4 × 262K` extended [406.5 t/s], and `Q6_K_L` / `Q6_K` alts)

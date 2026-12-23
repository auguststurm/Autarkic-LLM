# RTX PRO 5000 Blackwell (48 GB) - Muse Glimmer 30B (1.0) Heretic

> ✅ **Tested** on GPU 1 (2026-12-22, upstream `llama.cpp` `master` **`055a5ff`**, 270 W blower power cap). Primary command (**Bartowski imatrix `darkc0de` Heretic `Q8_0` + Apache 2.0 `incoai` DFlash-2 `Q8_0` `n=7` + BF16 vision**, **`4 × 131K`**) ran at **39.3 GiB** VRAM (**354.5 t/s** wall aggregate, **101.1 to 112.5 t/s** per stream, **72 °C**, **8.5 GiB** free). Verified presets reach **250.6 t/s** greedy / **237.3 t/s** `temp=1.0` at **`1 × 131K`** solo (`n=15`, **6.0×** over vanilla `Q8_0`), **380.7 t/s** at **`8 × 131K`** (43.7 GiB), and **334.5 t/s** at **`4 × 262K`** extended (43.4 GiB), plus a **`Q6_K`** headroom/speed alt hitting **373.6 t/s** at `4 × 131K` (33.8 GiB, 14.0 GiB free) and **431.3 t/s** at `8 × 131K` (38.2 GiB). Live checks passed `reasoning_strength` (`low`/`medium`/`high`), executable Python codegen, multi-step OpenAI tool calls, and BF16 vision.

This guide targets **one** RTX PRO 5000 Blackwell on Forge: GPU index **1**, **48,935 MiB (47.8 GiB)**, compute capability **12.0**, bus `00000000:21:00.0`, blower software power limit **270 W** (VBIOS range 250 to 300 W; systemd unit in [_RTX-PRO-5000.setup.md](_RTX-PRO-5000.setup.md#power-limit)). Port **8095**, alias `muse-glimmer-gpu1`.

Index 0 is the 16 GB desktop GPU; indices 2 and 3 are the two 96 GB RTX PRO 6000 Max-Q cards. On GPU 1, ports 8083, 8090, 8093, and 8094 serve Inkling 2 Mini, Qwen4-35B-A3B, Muse Glimmer 1.5, and NemoChonk Nano. If GPU 1 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8095\b'` returns nothing and `nvidia-smi -i 00000000:21:00.0` shows GPU 1 idle (~21 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf` (29.61 GB decimal, **27.58 GiB**; Apache 2.0, Heretic v1.4.0, KL `0.0743`, Bartowski imatrix; speed/headroom alt: `Q6_K` **21.81 GiB**) |
| **Drafter (DFlash-2)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf` (2.96 GB decimal, **2.76 GiB**; Apache 2.0 `incoai`), `--spec-type draft-dflash2 --spec-draft-n-max 7` (`n=15` for solo) |
| **Projector (Vision)** | `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf` (3.85 GB decimal, **3.58 GiB**), `--image-max-tokens 4096` |
| **Streams / Context (Primary)** | `--ctx-size 524288`, `--parallel 4 --no-kv-unified` -> **4 private slots × 131,072 (131K)** (**40,240 MiB / 39.3 GiB** VRAM, **8.5 GiB** free; see [Parallel Stream Presets](#parallel-stream-presets) for `1×131K`, `2×131K`, `8×131K`, `4×262K`, and `Q6_K`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Meta defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --chat-template-kwargs '{"reasoning_strength":"high"}'` (`low` / `medium` / `high` / `xhigh`; use `low` for creative short stories and dialogue) |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (CUDA 13.5, `sm_120a`) |

## Why `Q8_0` Wins on 48 GB (With `Q6_K` as Speed Alt)

We benchmarked `Q8_0` (27.58 GiB), `Q6_K_L` (22.41 GiB), and `Q6_K` (21.81 GiB) live on GPU 1 with Apache 2.0 `incoai` DFlash-2 and BF16 vision:

1. **Full `Q8_0` fits every native preset on 48 GB with comfortable margin:** Unlike Muse Glimmer 1.5 (where 1M slots require `Q6_K` on 48 GB), Muse 1.0's native 131K slot costs only ~1.1 GiB of `q8_0/q8_0` KV. Full `Q8_0` + DFlash-2 `Q8_0` + BF16 vision runs **`4 × 131K`** in **39.3 GiB** (**8.5 GiB** free), **`8 × 131K`** in **43.7 GiB**, and **`4 × 262K`** extended in **43.4 GiB**.
2. **`Q8_0` wins prefill, solo greedy speed, and blower thermals:** On GPU 1's 270 W cap, `Q8_0` delivers **+31% faster prompt prefill** (`2,970` vs. `2,266 t/s`), edges `Q6_K` on solo greedy decode (**250.6** vs. `246.8 t/s`), runs **7 °C cooler** at `4 × 131K` (**72 °C** vs. `79 °C`), preserves lossless 8-bit prose nuance, and shares the exact same `.gguf` file with the RTX PRO 6000 guide.
3. **When to pick `Q6_K` instead (verified speed & headroom alt):** Choose `Q6_K` (21.81 GiB) when you want **+5.5 GiB** extra VRAM headroom (**14.0 GiB** free at `4 × 131K`, **373.6 t/s**) or peak 8-lane throughput (**431.3 t/s** vs. `380.7 t/s` on `Q8_0`), plus **240.5 t/s** solo `temp=1.0`. Live quality checks on GPU 1 confirmed `Q6_K` matches `Q8_0` across `reasoning_strength`, Python codegen (**186.4 t/s**), OpenAI tool calls, BF16 vision, and neo-noir creative prose with zero refusals.
4. **Shared `sm_120a` build:** Reuses `/data/AIML/llama.cpp-muse` (`055a5ff`) with zero rebuilds.

## Measured on This Card (GPU 1, RTX PRO 5000 @ 270 W Blower Cap)

Tested 2026-12-22 on upstream `llama.cpp` `master` **`055a5ff`**, `CUDA_VISIBLE_DEVICES=1`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision projector loaded (`--image-max-tokens 4096`):

### Raw `llama-bench` (no drafter, `-p 512 -n 128 -ngl 99 -fa 1 -sm none -r 3`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf`** | **27.57 GiB** | **2,970.38 ± 59.75** | 40.35 ± 0.02 | Primary; full 8-bit precision, fastest prefill, coolest blower temps |
| `darkc0de_Muse-Glimmer-30B-heretic-Q6_K_L.gguf` | 22.40 GiB | 2,284.94 ± 20.93 | 48.20 ± 0.03 | `Q8_0` embed/output |
| `darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf` | 21.79 GiB | 2,265.69 ± 26.24 | **48.71 ± 0.05** | Best 6-bit multi-stream & headroom alt |

### Live `llama-server` - Solo and Concurrent Presets (`temp=1.0`, BF16 vision loaded)

| Profile | Weights / Drafter | Flags | Private Context / Stream | Peak VRAM | Per-Stream Speed | Aggregate Speed | Peak Power / Temp |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **4-Lane 131K Squad (Primary)** ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 524288 --parallel 4 --no-kv-unified` | **131,072** (131K) | **40,240 MiB (39.3 GiB)** | **101.1 to 112.5 t/s** | **354.5 t/s** *(67.4% acc)* | 270.9 W / 72 °C |
| **1-Lane 131K Solo (`n=15`)** ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=15`) | `--ctx-size 131072 --parallel 1` | **131,072** (131K) | **36,988 MiB (36.1 GiB)** | **237.3 t/s** *(250.6 greedy)* | 237.3 t/s *(48.1% acc)* | 275.2 W / 67 °C |
| *1-Lane 131K Solo (`n=7`)* ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 131072 --parallel 1` | 131,072 (131K) | 36,988 MiB (36.1 GiB) | 175.5 t/s *(182.0 greedy)* | 175.5 t/s *(67.3% acc)* | 274.2 W / 66 °C |
| *1-Lane 131K Solo (`DF2 Q4 n=15`)* ✅ | `Q8_0` + `DFlash2 Q4_K_M` (`n=15`) | `--ctx-size 131072 --parallel 1` | 131,072 (131K) | 35,736 MiB (34.9 GiB) | 176.0 t/s *(258.8 greedy)* | 176.0 t/s *(32.7% acc)* | 272.2 W / 69 °C |
| *1-Lane 131K Solo (no drafter)* ✅ | `Q8_0` | `--ctx-size 131072 --parallel 1` | 131,072 (131K) | 33,608 MiB (32.8 GiB) | 39.5 t/s *(39.5 greedy)* | 39.5 t/s | 275.9 W / 64 °C |
| **2-Lane 131K Dual** ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 262144 --parallel 2 --no-kv-unified` | **131,072** (131K) | **38,014 MiB (37.1 GiB)** | **148.5 to 150.0 t/s** | **267.2 t/s** *(70.5% acc)* | 272.9 W / 70 °C |
| **8-Lane 131K Swarm** ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 8 --no-kv-unified` | **131,072** (131K) | **44,702 MiB (43.7 GiB)** | **53.7 to 70.3 t/s** | **380.7 t/s** *(62.0% acc)* | 275.5 W / 77 °C |
| **4-Lane 262K Extended** ✅ | `Q8_0` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 4 --no-kv-unified` + `--override-kv` | **262,144** (262K) | **44,416 MiB (43.4 GiB)** | **92.8 to 105.9 t/s** | **334.5 t/s** *(62.9% acc)* | 270.6 W / 77 °C |
| **4-Lane 131K (`Q6_K` alt)** ✅ | `Q6_K` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 524288 --parallel 4 --no-kv-unified` | **131,072** (131K) | **34,638 MiB (33.8 GiB)** | **106.5 to 116.5 t/s** | **373.6 t/s** *(70.7% acc)* | 271.7 W / 79 °C |
| **8-Lane 131K (`Q6_K` alt)** ✅ | `Q6_K` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 8 --no-kv-unified` | **131,072** (131K) | **39,102 MiB (38.2 GiB)** | **59.2 to 68.0 t/s** | **431.3 t/s** *(64.3% acc)* | 270.7 W / 81 °C |
| **1-Lane 131K Solo (`Q6_K` alt)** ✅ | `Q6_K` + `DFlash2 Q8_0` (`n=15`) | `--ctx-size 131072 --parallel 1` | **131,072** (131K) | **31,388 MiB (30.7 GiB)** | **240.5 t/s** *(246.8 greedy)* | 240.5 t/s *(44.8% acc)* | 272.3 W / 78 °C |
| `4-Lane 131K (Q6_K_L alt)` ✅ | `Q6_K_L` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 524288 --parallel 4 --no-kv-unified` | 131,072 (131K) | 34,952 MiB (34.1 GiB) | 101.7 to 116.0 t/s | 358.7 t/s *(69.2% acc)* | 273.2 W / 74 °C |
| `8-Lane 131K (Q6_K_L alt)` ✅ | `Q6_K_L` + `DFlash2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 8 --no-kv-unified` | 131,072 (131K) | 39,412 MiB (38.5 GiB) | 56.0 to 68.9 t/s | 392.7 t/s *(63.8% acc)* | 275.3 W / 77 °C |

*(Warm load time: **2.4 to 3.6 s**. All runs stayed cleanly inside the 270 W blower cap with zero thermal throttling at 64 to 81 °C.)*

*(Live quality gate passed on both `Q8_0` and `Q6_K` at `4 × 131K`: `reasoning_strength` scaled cleanly across `low` [93 reasoning chars] -> `medium` [112 chars] -> `high` [219 chars], returning exact `1591` with `finish_reason: stop`; generated Python Kahn's topological sort compiled and passed all assertions at **168.5 t/s** [`Q8_0`] and **186.4 t/s** [`Q6_K`]; multi-step OpenAI `list_dir` tool call emitted exact JSON `{"path":"/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 vision identified a synthetic 256×256 split red/blue PNG accurately: `"The image shows red on the left side and blue on the right side."`; neo-noir dark-fiction prose check passed on both quants with zero refusals.)*

## Weights (No Hugging Face Account Needed)

Store all files under `/data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF` (shared with [Dual-RTX6000-Muse-Glimmer.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md)). Both repos are public and ungated:

### Method A - `hf download` (recommended)

```bash
mkdir -p /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF

# Primary: Bartowski darkc0de Heretic Q8_0 (27.58 GiB) + BF16 vision projector (3.58 GiB)
# (Add darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf if you want the 21.81 GiB speed/headroom alt)
hf download bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF \
  darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf \
  mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF

# Drafter: Apache 2.0 incoai DFlash-2 Q8_0 (2.76 GiB)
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
# Optional speed/headroom alt (21.81 GiB):
# curl -L -C - -o darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf \
#   "https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF/resolve/main/darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf"
curl -L -C - -o mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  "https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF/resolve/main/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf"
curl -L -C - -o Muse-Glimmer-30B-DFlash2-Q8_0.gguf \
  "https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF/resolve/main/Muse-Glimmer-30B-DFlash2-Q8_0.gguf"
```

## Build

Follow [_RTX-PRO-5000.setup.md#upstream-master](_RTX-PRO-5000.setup.md#upstream-master) (reuses `/data/AIML/llama.cpp-muse`, upstream `master` `055a5ff`+).

## Server

Check `nvidia-smi -i 00000000:21:00.0` first. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 4-Lane 131K Squad: Heretic `Q8_0` + DFlash-2 `Q8_0` (`n=7`) + BF16 Vision (`4 × 131K`)

Allocates **4 private 131,072-token slots** in **39.3 GiB VRAM** (`40,240 MiB`, **8.5 GiB** free), delivering **354.5 t/s wall aggregate** (**101 to 113 t/s** per stream) at **72 °C**. For creative short stories and episodic scripts, pass `"chat_template_kwargs": {"reasoning_strength": "low"}` per request (or swap `high` to `low` below).

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=1 ./llama-server \
  --model /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/darkc0de_Muse-Glimmer-30B-heretic-Q8_0.gguf \
  --model-draft /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/Muse-Glimmer-30B-DFlash2-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --mmproj /data/AIML/models/Muse-Glimmer-30B-Heretic-GGUF/mmproj-darkc0de_Muse-Glimmer-30B-heretic-bf16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-gpu1 \
  --host 127.0.0.1 --port 8095 \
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

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, `--spec-draft-n-max`, or optional `--model` / `--override-kv`, then match Pi `models.json` `"contextWindow"` to per-slot `n_ctx_slot`:

| Preset | Changes from Primary | Pi `contextWindow` | VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane 131K Squad (Primary)** | As shown above | **`131072`** | 39.3 GiB (`40,240 MiB`) | Full 8-bit quality across 4 lanes (**354.5 t/s** agg, 8.5 GiB free, 72 °C) |
| **1-Lane 131K Solo (`n=15`)** | `--ctx-size 131072 --parallel 1 --spec-draft-n-max 15` *(drop `--no-kv-unified`)* | **`131072`** | 36.1 GiB (`36,988 MiB`) | Fastest solo interactive session (**250.6** greedy / **237.3 t/s** `temp=1.0`) |
| **2-Lane 131K Dual** | `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | 37.1 GiB (`38,014 MiB`) | 2 fast parallel sessions at **149 to 150 t/s** each (**267.2 t/s** agg) |
| **8-Lane 131K Swarm** | `--ctx-size 1048576 --parallel 8 --no-kv-unified` | **`131072`** | 43.7 GiB (`44,702 MiB`) | 8 concurrent native-131K lanes on `Q8_0` (**380.7 t/s** agg, 4.1 GiB free) |
| **4-Lane 262K Extended** | `--ctx-size 1048576 --parallel 4 --no-kv-unified --override-kv muse-glimmer.context_length=int:262144,dflash.context_length=int:262144` | **`262144`** | 43.4 GiB (`44,416 MiB`) | Extended 262K slots (**334.5 t/s** agg, 4.4 GiB free) |
| **4-Lane 131K (`Q6_K` alt)** | Swap `--model` to `darkc0de_Muse-Glimmer-30B-heretic-Q6_K.gguf` (21.81 GiB) | **`131072`** | 33.8 GiB (`34,638 MiB`) | Verified speed & headroom alt: **14.0 GiB** free (**373.6 t/s** agg; `8×131K` hits **431.3 t/s** in 38.2 GiB; `1×131K` solo `n=15` hits **240.5 t/s** `temp=1.0`) |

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
curl -s --noproxy '*' http://127.0.0.1:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-gpu1",
       "chat_template_kwargs":{"reasoning_strength":"low"},
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 1 thermals and power under load:

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit --format=csv
```

Expect `~40,240 MiB` (39.3 GiB) on Primary `4 × 131K`, `67 to 77 °C`, and `~270 W / 270.00 W`.

## Pi `models.json`

Match `id` to `--alias` (`muse-glimmer-gpu1`) and `contextWindow` to per-slot `n_ctx_slot` (**`131072`** for Primary `4×131K`; `262144` for `4×262K` extended). Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8095/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "muse-glimmer-gpu1",
          "name": "Muse Glimmer 30B (1.0) Heretic Q8_0 + DFlash-2 (4x131K q8/q8) - RTX PRO 5000",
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
  "defaultModel": "muse-glimmer-gpu1",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-gpu1",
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

- Machine setup and engine build: [_RTX-PRO-5000.setup.md](_RTX-PRO-5000.setup.md)
- Sibling 96 GB guide: [Dual-RTX6000-Muse-Glimmer.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md)
- Muse Glimmer 1.5 (1M+ coding/video): [RTX-PRO-5000-Muse-Glimmer-1.5.md](RTX-PRO-5000-Muse-Glimmer-1.5.md)
- Model repos: [bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF](https://huggingface.co/bartowski/darkc0de_Muse-Glimmer-30B-heretic-GGUF) · [incoai/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) · [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-22 (tested on GPU 1, 270 W blower cap, upstream `llama.cpp` `master` `055a5ff`: Bartowski `darkc0de` Heretic `Q8_0` + Apache 2.0 `incoai` DFlash-2 `Q8_0` + BF16 vision, Primary `4 × 131K` [39.3 GiB, 354.5 t/s agg], `1 × 131K` solo `n=15` [250.6 / 237.3 t/s], `8 × 131K` [380.7 t/s], `4 × 262K` extended [334.5 t/s], and `Q6_K` / `Q6_K_L` alts)

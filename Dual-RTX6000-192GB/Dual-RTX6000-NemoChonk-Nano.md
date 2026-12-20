# RTX PRO 6000 Blackwell Max-Q (96 GB) - NemoChonk Nano 95B-A7B Uncensored

> ✅ **Tested** on GPU 2 (2026-12-19, upstream `llama.cpp` `master` **`055a5ff`**, includes `#35028`, `#35052`, `#35070`, and `#35206` NemoChonk recurrent rollback). Primary command (**`MXFP4_MOE` native precision + BF16 vision**, **`4 × 1M`**) ran at **81.1 GiB** VRAM (**394.7 t/s** wall aggregate, **102.1 to 103.0 t/s** per stream, **37 °C**, 14.5 GiB free). Verified presets reach **561.7 t/s** wall aggregate at **`8 × 512K`** (80.3 GiB), **238.3 t/s** at **`2 × 1M`** (68.4 GiB), and **146.1 t/s** at **`1 × 1M`** solo with `f16` KV (66.7 GiB). Live checks passed `reasoning_effort` (`low`/`high`/`max`), multi-step OpenAI tool calls, executable Python generation, and BF16 image recognition.

This guide targets **one** RTX PRO 6000 Blackwell Max-Q Workstation Edition on Forge: GPU index **2**, **97,887 MiB (95.6 GiB)**, compute capability **12.0**, bus `00000000:C1:00.0`, default power limit **300 W** (range 250 to 325 W). Port **8091**, alias `nemochonk-nano-gpu2`.

To mirror on the second 6000 (index **3**, bus `00000000:E1:00.0`, same 97,887 MiB), change `CUDA_VISIBLE_DEVICES=2` to `3`, `--port 8091` to `8092`, and `--alias nemochonk-nano-gpu2` to `nemochonk-nano-gpu3`. Index 0 is the 16 GB desktop GPU; index 1 is the RTX PRO 5000 (ports 8083 and 8090); ports 8084 to 8089 serve Inkling 2 Mini, Muse Glimmer 1.5, and Qwen4-35B-A3B. If GPU 2 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8091\b'` returns nothing and `nvidia-smi -i 00000000:C1:00.0` shows GPU 2 idle (~23 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf` (+ shard 2; 53.38 GB decimal, **49.71 GiB** native `MXFP4` MoE) |
| **Projector (Vision)** | `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3.38 GB decimal, **3.14 GiB** Pixtral BF16) |
| **Speculation (MTP)** | None on AtomicChat Uncensored builds (no MTP head included; standard `ggml-org` and `unsloth` builds ship a 3.29 GiB MTP sidecar for `--spec-type draft-mtp`) |
| **Streams / Context (Primary)** | `--ctx-size 4194304`, `--parallel 4 --no-kv-unified` -> **4 private slots × 1,048,576 (1M)** (**83,066 MiB / 81.1 GiB** VRAM, **14.5 GiB** free; see [Parallel Stream Presets](#parallel-stream-presets) for `8×512K`, `8×256K`, `4×512K`, `2×1M`, and `1×1M` `f16` KV) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`); optional `f16` / `f16` for solo `1×1M` (+4.7 GiB, +2 t/s) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Mistral 5 Nano defaults: temp **1.0**, top_p **1.0**, min_p **0.005** |
| **Thinking** | `--jinja --chat-template-file /data/AIML/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja --reasoning-effort high`. Valid values: **`low`**, **`high`**, **`max`** only |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (CUDA 13.5, `sm_120a`) |

## Why `MXFP4_MOE` Fits 4 Million Tokens on One Card

Mistral 5 Nano Preview (**NemoChonk 95B-A7B**, jointly pretrained by Mistral AI and NVIDIA through the Nemotron Coalition) combines 95.2B total parameters (6.7B active) with four traits that shine on a 96 GB Blackwell card:

1. **Native `MXFP4` precision with zero extra compression loss:** Mistral pretrained and released NemoChonk Nano in native `MXFP4` (58.98 GiB original checkpoint). AtomicChat's `MXFP4_MOE` GGUF keeps routed experts in native `MXFP4` (**49.71 GiB** total across two shards), leaving **~43 GiB** of VRAM free on one RTX PRO 6000 even with the 3.14 GiB BF16 Pixtral vision projector loaded.
2. **Tiny KV footprint enables `4 × 1M` and `8 × 512K`:** NemoChonk uses a hybrid Householder SSM (recurrent) plus sparse indexed Multi-Query Attention (`n_head_kv = 1`) architecture with 3-stream Hyper-Connections. At `q8_0/q8_0` KV, each extra **1M tokens** of context costs only **~6.8 GiB** of VRAM. Four private 1M slots (`4,194,304` total) fit in **81.1 GiB** (**14.5 GiB** headroom) with zero speed loss versus `4 × 512K`.
3. **Strict `reasoning_effort` values and explicit chat template:** Always pass `--chat-template-file /data/AIML/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja` with `--jinja` so `llama-server` separates `reasoning_content` cleanly from `content`. The template accepts strictly `low`, `high` (default), or `max`. Passing `medium`, `xhigh`, or `off` raises a template error.
4. **Zero rebuild on Forge:** The shared upstream `llama.cpp` tree at `/data/AIML/llama.cpp-muse` (`055a5ff`) already contains `src/models/nemochonk.cpp`, `#35028`, `#35052`, `#35070`, and `#35206` (recurrent rollback).

## Measured on This Card (GPU 2, RTX PRO 6000 Max-Q @ 300 W)

Tested 2026-12-19 on upstream `llama.cpp` `master` **`055a5ff`**, `CUDA_VISIBLE_DEVICES=2`, CUDA 13.5.79, driver `595.112.07`, `--ubatch-size 512`, BF16 vision projector loaded:

### Raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -sm none -r 3`)

| File | Size | Params | `pp512` (t/s) | `tg128` (t/s) |
| --- | ---: | ---: | ---: | ---: |
| **`NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`** *(2 shards)* | **49.70 GiB** | **95.19 B** | **4,303.61 ± 183.71** | **148.16 ± 0.20** |

### Live `llama-server` - Solo and Concurrent Presets (BF16 vision, `temp=1.0`, `top_p=1.0`, `min_p=0.005`)

| Profile | Flags | KV | Private Context / Stream | Peak VRAM | Per-Stream Speed | Aggregate Speed (Wall / Sum) | Peak Power / Temp |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **4-Lane Native 1M Squad (Primary)** ✅ | `--ctx-size 4194304 --parallel 4 --no-kv-unified` | `q8_0` | **1,048,576** (1M) | **83,066 MiB (81.1 GiB)** | **102.1 to 103.0 t/s** | **394.7 / 411.1 t/s** | 295.6 W / 37 °C |
| **8-Lane 512K Swarm** ✅ | `--ctx-size 4194304 --parallel 8 --no-kv-unified` | `q8_0` | **524,288** (512K) | **82,264 MiB (80.3 GiB)** | **72.6 to 73.4 t/s** | **561.7 / 585.8 t/s** | 284.7 W / 37 °C |
| **8-Lane 256K Swarm** ✅ | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | `q8_0` | **262,144** (256K) | **68,824 MiB (67.2 GiB)** | **72.1 to 72.7 t/s** | **556.9 / 580.2 t/s** | 282.3 W / 37 °C |
| **4-Lane 512K Squad** ✅ | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | `q8_0` | **524,288** (512K) | **69,112 MiB (67.5 GiB)** | **102.4 to 103.4 t/s** | **393.3 / 412.5 t/s** | 295.8 W / 37 °C |
| **2-Lane Native 1M** ✅ | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | `q8_0` | **1,048,576** (1M) | **70,022 MiB (68.4 GiB)** | **124.4 to 125.2 t/s** | **238.3 / 249.6 t/s** | 264.1 W / 36 °C |
| **1-Lane Native 1M Solo (`f16` KV)** ✅ | `--ctx-size 1048576 --parallel 1` | `f16` | **1,048,576** (1M) | **68,292 MiB (66.7 GiB)** | **146.1 t/s** *(146.0 greedy)* | 146.1 t/s | 260.9 W / 36 °C |
| **1-Lane Native 1M Solo (`q8_0` KV)** ✅ | `--ctx-size 1048576 --parallel 1` | `q8_0` | **1,048,576** (1M) | **63,502 MiB (62.0 GiB)** | **144.1 t/s** *(143.6 greedy)* | 144.1 t/s | 259.0 W / 36 °C |

*(Warm load time: **3.5 to 4.0 s**. Solo and 2-lane runs showed `clocks_event_reasons.active = 0x0000000000000000` [zero throttling]. 4-lane and 8-lane runs briefly touched `0x0000000000000004` [SW power cap at the 300 W Max-Q limit] with zero thermal throttling at 37 °C.)*

*(Live quality gate passed on GPU 2: `reasoning_effort` scaled cleanly across `low` [72 reasoning chars] -> `high` [108 chars] -> `max` [125 chars], returning exact answer `1591` with `finish_reason: stop`; generated Python Kahn's topological sort with cycle detection compiled and passed all assertions at **144.6 t/s**; multi-step OpenAI `list_dir` tool call emitted exact JSON `{"path": "/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 vision identified a synthetic 256×256 split red/blue PNG on the first try: `"Red on the left; blue on the right."`)*

## Weights

Store all files under `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` on the secondary NVMe.

1. **Primary - `MXFP4_MOE` (2 shards) + BF16 Vision Projector** from [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) (53.38 GB weights + 3.38 GB projector, **52.85 GiB** total). Matches Mistral's native `MXFP4` routed expert precision. Download both shards into the same directory and pass shard 1 (`00001-of-00002`) to `llama-server`.
2. **Optional - Standard Preview with MTP sidecar:** If you want non-abliterated weights with MTP speculative decoding, pull `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (49.72 GiB) plus `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.29 GiB) from [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) and add `--model-draft <mtp.gguf> --spec-type draft-mtp`.

```bash
mkdir -p /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF

hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --local-dir /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" \
  --include "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --include "LICENSE.md"
```

## Build

Reuse the shared upstream `sm_120` tree at `/data/AIML/llama.cpp-muse` on the secondary NVMe (serves Muse Glimmer 1.5, Qwen4-35B-A3B, and NemoChonk Nano). Requires upstream `master` **`055a5ff`** or newer for `#35028`, `#35052`, `#35070`, and `#35206` (NemoChonk architecture, vision projector, and recurrent rollback). See [local-setup.md](../local-setup.md#1-prerequisites) for system prerequisites.

```bash
cd /data/AIML
# Clone once if /data/AIML/llama.cpp-muse does not exist:
# gh repo clone ggml-org/llama.cpp llama.cpp-muse
cd llama.cpp-muse
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

CMake rewrites `"120"` to `120a` and builds CUDA FlashAttention kernels for `f16`, `bf16`, `q8_0`, `q4_0`, and `f8_e4m3`. Verified on CUDA 13.5 (`nvcc` 13.5.79, GCC 15.2.0) and driver `595.112.07`.

## Server

Check `nvidia-smi` first. If the target RTX PRO 6000 Max-Q is not index 2, update `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 4-Lane Native 1M Squad: `MXFP4_MOE` + BF16 Vision (`4 × 1M`)

Allocates **4 private 1,048,576-token slots** in **81.1 GiB VRAM** (`83,066 MiB`, **14.5 GiB** free), delivering **394.7 t/s wall aggregate** (**102.1 to 103.0 t/s** per stream) at **37 °C** with native `MXFP4` precision and BF16 vision active.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=2 ./llama-server \
  --model /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  --mmproj /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --alias nemochonk-nano-gpu2 \
  --host 127.0.0.1 --port 8091 \
  --ctx-size 4194304 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --chat-template-file /data/AIML/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --n-predict 32768
```

*(Second 6000 mirror: change `CUDA_VISIBLE_DEVICES=2` -> `3`, `--port 8091` -> `8092`, and `--alias nemochonk-nano-gpu2` -> `nemochonk-nano-gpu3`.)*

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, and optional KV cache flags, then match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` / KV with | Pi `contextWindow` | VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane Native 1M Squad (Primary)** | `--ctx-size 4194304 --parallel 4 --no-kv-unified` | **`1048576`** | 81.1 GiB (`83,066 MiB`) | 4 parallel 1M-context agents (**394.7 t/s** agg, 14.5 GiB free) |
| **8-Lane 512K Swarm** | `--ctx-size 4194304 --parallel 8 --no-kv-unified` | **`524288`** | 80.3 GiB (`82,264 MiB`) | 8 concurrent deep-context agents (**561.7 t/s** agg, 15.3 GiB free) |
| **8-Lane 256K Swarm** | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | **`262144`** | 67.2 GiB (`68,824 MiB`) | 8 concurrent agents with 28.4 GiB VRAM free (**556.9 t/s** agg) |
| **4-Lane 512K Squad** | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | 67.5 GiB (`69,112 MiB`) | 4 agents with 28.1 GiB VRAM headroom (**393.3 t/s** agg) |
| **2-Lane Native 1M** | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **`1048576`** | 68.4 GiB (`70,022 MiB`) | 2 parallel 1M agents at **124 to 125 t/s** each (**238.3 t/s** agg) |
| **1-Lane Native 1M Solo (`f16` KV)** | `--ctx-size 1048576 --parallel 1 --cache-type-k f16 --cache-type-v f16` *(drop `--no-kv-unified`)* | **`1048576`** | 66.7 GiB (`68,292 MiB`) | Solo interactive session at full **1M** with unquantized KV (**146.1 t/s**) |

### Alternative Modes (Same Port 8091 & Alias)

- **Text-only:** Drop `--mmproj ...` to save ~3.2 GiB VRAM.
- **Faster replies (`low`) or deepest reasoning (`max`):** Change `--reasoning-effort high` to `low` or `max`, or override per request with top-level `"reasoning_effort": "low"` or `"max"`. Do **not** pass `medium`, `xhigh`, or `off`.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2` | Pins GPU 2 (RTX PRO 6000 Max-Q, 97,887 MiB, bus `00000000:C1:00.0`, 300 W). Use `3` (`00000000:E1:00.0`) for the second 6000 |
| `--split-mode none` | Prevents layer splitting across other GPUs if the CUDA mask is omitted |
| `--mmproj ...-BF16.gguf` | Pixtral BF16 vision projector (3.14 GiB) for image + text prompts |
| `--ctx-size 4194304 --parallel 4 --no-kv-unified` | Divides 4M total KV into **4 private slots of 1,048,576** (`n_ctx_slot = n_ctx / parallel`). `--no-kv-unified` prevents cross-slot eviction |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | `q8_0` KV across NemoChonk's sparse indexed MQA layers (~6.8 GiB per 1M tokens) |
| `--jinja --chat-template-file .../mistralai-NemoChonk.jinja` | Official NemoChonk template so `reasoning_content` separates cleanly from final `content` and `[TOOL_CALLS]` parses reliably |
| `--reasoning-effort high` | Default balanced reasoning level. Valid values are strictly `low`, `high`, and `max` |
| `--temp 1.0 --top-p 1.0 --min-p 0.005` | Official Mistral 5 Nano Preview sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 32768` | Thinking tokens count against the output cap; prevents mid-thought truncation |

## Confirm

Expected startup lines on `055a5ff` for the Primary `4 × 1M` command (~3.6 s warm load):

```text
srv    load_model: loading model '/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 1048576, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8091
```

Verify reasoning split and `reasoning_effort` override (`low` vs. `high` vs. `max`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-gpu2",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 2 under load:

```bash
nvidia-smi -i 00000000:C1:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expect `~83,066 MiB` (81.1 GiB) on `4 × 1M`, `36 to 37 °C`, `~260 to 296 W / 300.00 W`, and zero thermal throttling (brief `0x4` SW power cap at 300 W is normal during 4- and 8-stream bursts).

## Pi `models.json`

Match `id` to `--alias` (`nemochonk-nano-gpu2`) and match **`contextWindow`** to per-slot `n_ctx_slot` (**`1048576`** for Primary `4 × 1M`, `2 × 1M`, or `1 × 1M`; `524288` for `8 × 512K` or `4 × 512K`; `262144` for `8 × 256K`). Never set `contextWindow` to the combined total `4194304`. Save to `~/.pi/agent/models.json` and restart Pi.

*(For GPU 3 mirror, change port `8091` -> `8092` and `id` -> `nemochonk-nano-gpu3`.)*

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8091/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "nemochonk-nano-gpu2",
          "name": "NemoChonk Nano 95B-A7B Uncensored MXFP4_MOE (4x1M q8/q8) - RTX PRO 6000",
          "contextWindow": 1048576,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

Isolate per-project Pi models, settings, and sessions with `PI_CODING_AGENT_DIR`:

```bash
mkdir -p .pi/agent
```

Save the JSON above to `.pi/agent/models.json` and save the block below to `.pi/agent/settings.json` (run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents` once if needed):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "nemochonk-nano-gpu2",
  "subagents": {
    "defaultModel": "llama-cpp/nemochonk-nano-gpu2",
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

- Model repos: [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) · [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)
- Untested NemoChonk Nano ports: [DGX-Spark-NemoChonk-Nano.md](../DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) (128 GB GB10) · [M1-Ultra-Studio-NemoChonk-Nano.md](../M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md) (64 GB Mac Studio)
- Sibling RTX PRO 6000 guides: [Dual-RTX6000-Qwen4-35B-A3B.md](Dual-RTX6000-Qwen4-35B-A3B.md) · [Dual-RTX6000-Muse-Glimmer-1.5.md](Dual-RTX6000-Muse-Glimmer-1.5.md) · [Dual-RTX6000-Inkling-2-Mini.md](Dual-RTX6000-Inkling-2-Mini.md) · [Dual-RTX6000-Qwen3.8.md](Dual-RTX6000-Qwen3.8.md)
- Pi harness rules and multi-agent workflows: [agentic-harnesses.md - NemoChonk Nano 95B-A7B](../agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent) · [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-12-19 (upstream `llama.cpp` `master` `055a5ff` with `#35028`/`#35052`/`#35206`: tested `AtomicChat` `MXFP4_MOE` + BF16 vision on GPU 2; Primary `4 × 1M` [81.1 GiB, 394.7 t/s wall agg], `8 × 512K` [561.7 t/s], `2 × 1M` [238.3 t/s], and `1 × 1M` solo `f16` KV [146.1 t/s])

# RTX PRO 5000 Blackwell (48 GB) - NemoChonk Nano 95B-A7B Uncensored

> ✅ **Tested** on GPU 1 (2026-12-20, upstream `llama.cpp` `master` **`055a5ff`**, includes `#35028`, `#35052`, `#35070`, and `#35206` NemoChonk recurrent rollback, 270 W blower power cap). Primary command (**native `MXFP4_MOE` + `--n-cpu-moe 12` + 0-VRAM CPU BF16 vision**, **`2 × 256K`**) ran at **42.87 GiB** VRAM (**146.7 t/s** wall aggregate, **80.2 t/s** per stream, **96.4 to 101.2 t/s** solo, **59 °C**, **4.9 GiB** free, zero throttling). Verified presets reach **178.2 t/s** wall aggregate at **`4 × 256K`** (39.76 GiB), **130.9 t/s** at **`2 × 512K`** (40.15 GiB), full native **`1 × 1M`** at **89.4 t/s** (41.16 GiB), and **107.5 t/s** solo at **`1 × 128K`** (`--n-cpu-moe 8`). Live checks passed `reasoning_effort` (`low`/`high`/`max`), executable Python codegen, multi-step OpenAI tool calls, and BF16 image recognition in **1.09 s**.

This guide targets **one** RTX PRO 5000 Blackwell on Forge: GPU index **1**, **48,935 MiB (47.8 GiB)**, compute capability **12.0**, bus `00000000:21:00.0`, blower software power limit **270 W** (setup and systemd unit in [_RTX-PRO-5000.setup.md#power-limit](_RTX-PRO-5000.setup.md#power-limit)). Port **8094**, alias `nemochonk-nano-gpu1`.

Index 0 is the 16 GB desktop GPU; indices 2 and 3 are the two 96 GB RTX PRO 6000 Max-Q cards. On GPU 1, ports 8083, 8090, and 8093 serve Inkling 2 Mini, Qwen4-35B-A3B, and Muse Glimmer 1.5. If GPU 1 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8094\b'` returns nothing and `nvidia-smi -i 00000000:21:00.0` shows GPU 1 idle (~21 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf` (+ shard 2; 53.38 GB decimal, **49.71 GiB** native `MXFP4` MoE) |
| **Hybrid Offload** | `--n-cpu-moe 12` (keeps all attention, SSM state, KV cache, and most MoE layers on GPU 1; shifts only 12 MoE expert layers to fast host DDR5) |
| **Projector (Vision)** | `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3.14 GiB) with **`--no-mmproj-offload`** (**0 MiB GPU VRAM**; answers image turns in ~1.1 s on CPU) |
| **Streams / Context (Primary)** | `--ctx-size 524288`, `--parallel 2 --no-kv-unified` -> **2 private slots × 262,144 (256K)** (**43,902 MiB / 42.87 GiB** VRAM, **4.9 GiB** free; see [Parallel Stream Presets](#parallel-stream-presets) for `4×256K`, `2×512K`, `1×1M`, `1×512K`, `1×256K`, and `1×128K`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Mistral 5 Nano defaults: temp **1.0**, top_p **1.0**, min_p **0.005** |
| **Thinking** | `--jinja --chat-template-file /data/AIML/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja --reasoning-effort high`. Valid values: **`low`**, **`high`**, **`max`** only |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (CUDA 13.5, `sm_120a`) |

## Why Native `MXFP4_MOE` + `--n-cpu-moe` Beats Heavy Quantization on 48 GB

Because NemoChonk Nano is a **95.2B total / 6.7B active** hybrid Householder SSM + sparse indexed MQA MoE pretrained in native `MXFP4`, keeping the exact native `MXFP4_MOE` weights (49.71 GiB) and offloading just 8 to 16 MoE expert layers to host RAM beats shrinking the whole model down to 2-bit or 3-bit quants:

1. **Zero quality loss and 96 to 108 t/s decode:** Only a small slice of MoE experts touches host RAM per token while 100% of attention, recurrent SSM states, and `q8_0` KV cache stay on GDDR7. Even with 16 MoE layers on CPU (`1 × 1M` full native context), GPU 1 still sustains **89.4 t/s** at **59 °C** and **194.6 W**.
2. **`--no-mmproj-offload` beats GPU vision by +17.7 t/s aggregate:** Putting the 3.14 GiB BF16 Pixtral vision projector on GPU forces `--n-cpu-moe 15` (`129.0 t/s` wall agg at `2 × 256K`). Keeping `mmproj` in host RAM (`--no-mmproj-offload`) frees 3.14 GiB of VRAM so three extra MoE layers stay on GPU (`--n-cpu-moe 12`, **146.7 t/s** wall agg), while vision turns still complete accurately in **1.09 s**.
3. **Runs cool and silent under the 270 W blower cap:** Every tested preset drew **178 to 222 W** at **53 to 64 °C** with `clocks_event_reasons.active = 0x0000000000000000` (zero thermal or power throttling).
4. **Shared weights and binary with RTX PRO 6000:** Reuses the exact `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` files and `/data/AIML/llama.cpp-muse` (`055a5ff`) binary already on Forge.

## Measured on This Card (GPU 1, RTX PRO 5000 @ 270 W Blower Cap)

Tested 2026-12-20 on upstream `llama.cpp` `master` **`055a5ff`**, `CUDA_VISIBLE_DEVICES=1`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision loaded with `--no-mmproj-offload` (except GPU-vision row):

### Raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -sm none -r 3`)

| Offload | File Size | Params | `pp512` (t/s) | `tg128` (t/s) |
| --- | ---: | ---: | ---: | ---: |
| **`-ncmoe 8`** | 49.70 GiB | 95.19 B | **1,370.66 ± 18.06** | **112.69 ± 0.88** |
| **`-ncmoe 12`** | 49.70 GiB | 95.19 B | **989.38 ± 13.15** | **102.32 ± 1.29** |
| **`-ncmoe 16`** | 49.70 GiB | 95.19 B | **771.53 ± 4.92** | **85.37 ± 9.44** |

### Live `llama-server` - Solo and Concurrent Presets (`temp=1.0`, `top_p=1.0`, `min_p=0.005`)

| Profile | Flags (`--n-cpu-moe` / ctx / parallel) | Vision | Private Context / Stream | Peak VRAM | Per-Stream Speed | Aggregate Speed (Wall / Sum) | Peak Power / Temp |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **2-Lane 256K Squad (Primary)** ✅ | `-ncmoe 12`, `524288`, `-np 2` | CPU (0 MiB GPU) | **262,144** (256K) | **43,902 MiB (42.87 GiB)** | **80.2 t/s** *(96 to 101 solo)* | **146.7 / 160.4 t/s** | 203.1 W / 59 °C |
| **4-Lane 256K Squad** ✅ | `-ncmoe 16`, `1048576`, `-np 4` | CPU (0 MiB GPU) | **262,144** (256K) | **40,718 MiB (39.76 GiB)** | **49.5 t/s** | **178.2 / 197.9 t/s** | 178.1 W / 62 °C |
| **2-Lane 512K Squad** ✅ | `-ncmoe 16`, `1048576`, `-np 2` | CPU (0 MiB GPU) | **524,288** (512K) | **41,118 MiB (40.15 GiB)** | **71.7 t/s** | **130.9 / 143.5 t/s** | 187.5 W / 61 °C |
| **1-Lane Native 1M Solo** ✅ | `-ncmoe 16`, `1048576`, `-np 1` | CPU (0 MiB GPU) | **1,048,576** (1M) | **42,146 MiB (41.16 GiB)** | **89.4 t/s** | 89.4 t/s | 194.6 W / 59 °C |
| **1-Lane 512K Solo** ✅ | `-ncmoe 12`, `524288`, `-np 1` | CPU (0 MiB GPU) | **524,288** (512K) | **44,408 MiB (43.37 GiB)** | **100.1 t/s** | 100.1 t/s | 210.2 W / 56 °C |
| **1-Lane 256K Solo** ✅ | `-ncmoe 10`, `262144`, `-np 1` | CPU (0 MiB GPU) | **262,144** (256K) | **43,860 MiB (42.83 GiB)** | **102.8 t/s** | 102.8 t/s | 213.7 W / 55 °C |
| **1-Lane 128K Max-Speed Solo** ✅ | `-ncmoe 8`, `131072`, `-np 1` | CPU (0 MiB GPU) | **131,072** (128K) | **46,060 MiB (44.98 GiB)** | **107.5 t/s** | 107.5 t/s | 221.5 W / 53 °C |
| *Comparison: 2-Lane 256K GPU Vision* | `-ncmoe 15`, `524288`, `-np 2` | GPU (3.14 GiB) | **262,144** (256K) | 43,042 MiB (42.03 GiB) | 71.2 t/s | 129.0 / 142.5 t/s | 189.9 W / 64 °C |

*(Warm load time: **3.1 to 4.1 s**. Every single preset ran with `clocks_event_reasons.active = 0x0000000000000000` [zero power or thermal throttling].)*

*(Live quality gate passed on GPU 1 Primary `2 × 256K`: `reasoning_effort` scaled cleanly across `low` [73 reasoning chars, 98.4 t/s] -> `high` [109 chars, 96.4 t/s] -> `max` [156 chars, 100.9 t/s], returning exact answer `1591` with `finish_reason: stop`; generated Python Kahn's topological sort with cycle detection compiled and passed all assertions at **101.2 t/s**; multi-step OpenAI `list_dir` tool call emitted exact JSON `{"path": "/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 CPU vision answered a synthetic 256×256 split red/blue PNG in **1.09 s** at 43,916 MiB VRAM: `"The left half is red, and the right half is blue."`)*

## Weights

Store all files under `/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` on the secondary NVMe (shared with [Dual-RTX6000-NemoChonk-Nano.md](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md)). Public ungated repo; no Hugging Face account is required.

```bash
mkdir -p /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF

hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --local-dir /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" \
  --include "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --include "LICENSE.md"
```

## Build

Follow [_RTX-PRO-5000.setup.md#upstream-master](_RTX-PRO-5000.setup.md#upstream-master) (reuses `/data/AIML/llama.cpp-muse`). Requires upstream `master` **`055a5ff`** or newer (`#35028`, `#35052`, `#35070`, and `#35206`).

## Server

Check `nvidia-smi` first. If the RTX PRO 5000 is not index 1, update `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 2-Lane 256K Squad: Native `MXFP4_MOE` + `--n-cpu-moe 12` + 0-VRAM BF16 Vision (`2 × 256K`)

Allocates **2 private 262,144-token slots** in **42.87 GiB VRAM** (`43,902 MiB`, **4.9 GiB** free), delivering **146.7 t/s wall aggregate** (**80.2 t/s** per stream; **96 to 101 t/s** solo) at **59 °C** with full native `MXFP4` quality and BF16 vision active on CPU.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=1 ./llama-server \
  --model /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  --mmproj /data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --no-mmproj-offload \
  --alias nemochonk-nano-gpu1 \
  --host 127.0.0.1 --port 8094 \
  --ctx-size 524288 \
  --fit off \
  --n-gpu-layers all \
  --n-cpu-moe 12 \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 2 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --chat-template-file /data/AIML/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --n-predict 32768
```

### Parallel Stream Presets

Swap only `--n-cpu-moe`, `--ctx-size`, and `--parallel`, then match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Replace `--n-cpu-moe` / `--ctx-size` / `--parallel` with | Pi `contextWindow` | VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **2-Lane 256K Squad (Primary)** | `--n-cpu-moe 12 --ctx-size 524288 --parallel 2 --no-kv-unified` | **`262144`** | 42.87 GiB (`43,902 MiB`) | Daily coding + 2-agent squad (**146.7 t/s** agg, **96 to 101 t/s** solo) |
| **4-Lane 256K Squad** | `--n-cpu-moe 16 --ctx-size 1048576 --parallel 4 --no-kv-unified` | **`262144`** | 39.76 GiB (`40,718 MiB`) | 4 parallel agents with 8.0 GiB free (**178.2 t/s** wall agg) |
| **2-Lane 512K Squad** | `--n-cpu-moe 16 --ctx-size 1048576 --parallel 2 --no-kv-unified` | **`524288`** | 40.15 GiB (`41,118 MiB`) | 2 deep-repo agents (**130.9 t/s** wall agg, 7.6 GiB free) |
| **1-Lane Native 1M Solo** | `--n-cpu-moe 16 --ctx-size 1048576 --parallel 1` *(drop `--no-kv-unified`)* | **`1048576`** | 41.16 GiB (`42,146 MiB`) | Full **1M** single-session context on 48 GB (**89.4 t/s**) |
| **1-Lane 512K Solo** | `--n-cpu-moe 12 --ctx-size 524288 --parallel 1` *(drop `--no-kv-unified`)* | **`524288`** | 43.37 GiB (`44,408 MiB`) | Fast 512K interactive coding (**100.1 t/s**) |
| **1-Lane 256K Solo** | `--n-cpu-moe 10 --ctx-size 262144 --parallel 1` *(drop `--no-kv-unified`)* | **`262144`** | 42.83 GiB (`43,860 MiB`) | Fast 256K interactive coding (**102.8 t/s**) |
| **1-Lane 128K Max-Speed Solo** | `--n-cpu-moe 8 --ctx-size 131072 --parallel 1` *(drop `--no-kv-unified`)* | **`131072`** | 44.98 GiB (`46,060 MiB`) | Peak single-stream speed (**107.5 t/s**) |

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=1` | Pins GPU 1 (RTX PRO 5000 Blackwell, 48,935 MiB, bus `00000000:21:00.0`, 270 W blower cap) |
| `--n-cpu-moe 12` | Shifts 12 MoE expert layers to host DDR5 so full native `MXFP4_MOE` + `2 × 256K` KV fits inside 47.8 GiB with 4.9 GiB headroom |
| `--mmproj ... --no-mmproj-offload` | Keeps the 3.14 GiB Pixtral BF16 vision projector in host RAM (0 MiB GPU VRAM), preserving 3 more GPU MoE layers (+17.7 t/s agg vs. GPU vision) |
| `--ctx-size 524288 --parallel 2 --no-kv-unified` | Divides 512K total KV into **2 private slots of 262,144** (`n_ctx_slot = n_ctx / parallel`) |
| `--jinja --chat-template-file .../mistralai-NemoChonk.jinja` | Official NemoChonk template so `reasoning_content` separates cleanly from `content` and `[TOOL_CALLS]` parses reliably |
| `--reasoning-effort high` | Default balanced reasoning level. Valid values are strictly **`low`**, **`high`**, and **`max`** |
| `--temp 1.0 --top-p 1.0 --min-p 0.005` | Official Mistral 5 Nano Preview sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 32768` | Thinking tokens count against the output cap; prevents mid-thought truncation |

## Confirm

Expected verbatim startup lines on `055a5ff` for the Primary `2 × 256K` command (~3.6 s warm load):

```text
srv    load_model: loading model '/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf'
srv    load_model: initializing, n_slots = 2, n_ctx_slot = 262144, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8094
```

Verify reasoning split and `reasoning_effort` override (`low`, `high`, `max`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-gpu1","messages":[{"role":"user","content":"What is 37 * 43? Reply with the integer only."}],"max_tokens":512,"temperature":0.0,"reasoning_effort":"low"}'
```

Verify VRAM and thermals on GPU 1 (`~43,902 MiB`, `270 W` cap):

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

## Pi `models.json`

Save this complete file to `~/.pi/agent/models.json` (`mkdir -p ~/.pi/agent`) and restart Pi.
Keep `"contextWindow"` equal to per-slot `n_ctx_slot` (`262144` for Primary) and `"maxTokens"` at or below `--n-predict` (`32768`).

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8094/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "nemochonk-nano-gpu1",
          "name": "NemoChonk Nano 95B-A7B Uncensored MXFP4 (2x256K q8/q8, CPU Vision) - RTX PRO 5000",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

```bash
mkdir -p .pi-nemochonk-5000
cp ~/.pi/agent/models.json .pi-nemochonk-5000/models.json
PI_CODING_AGENT_DIR="$PWD/.pi-nemochonk-5000" pi
```

## See Also

- Machine setup, 270 W blower cap, and build: [_RTX-PRO-5000.setup.md](_RTX-PRO-5000.setup.md)
- Sibling 96 GB GPU guide (`4 × 1M` all-GPU): [Dual-RTX6000-NemoChonk-Nano.md](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md)
- Sibling RTX PRO 5000 guides: [RTX-PRO-5000-Muse-Glimmer-1.5.md](RTX-PRO-5000-Muse-Glimmer-1.5.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](RTX-PRO-5000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Inkling-2-Mini.md](RTX-PRO-5000-Inkling-2-Mini.md)
- Pi Coding Agent rules for NemoChonk Nano: [agentic-harnesses.md](../agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent)

**Last Updated:** 2026-12-20 (✅ Tested on Forge GPU 1 RTX PRO 5000 48 GB, `055a5ff`, native `MXFP4_MOE` + `--n-cpu-moe 12` + 0-VRAM BF16 vision @ `2×256K` 146.7 t/s agg, plus `4×256K`, `2×512K`, `1×1M`, and `1×128K` presets)

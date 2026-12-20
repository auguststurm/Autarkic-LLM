# RTX PRO 5000 Blackwell (48 GB) - Muse Glimmer 1.5 30B Uncensored

> ✅ **Tested** on GPU 1 (2026-12-20, upstream `llama.cpp` `master` **`055a5ff`**, includes `#35153` vision/video and `draft-dflash2`, 270 W blower power cap). Primary command (**baked Uncensored `Q6_K` + `DFlash-2 Q8_0` `n=7` + BF16 vision**, **`4 × 256K`**) ran at **37.4 GiB** VRAM (**206.2 t/s** wall aggregate, **55.3 to 73.4 t/s** per stream, **78 °C**, **10.4 GiB** free). Verified presets reach **220.1 t/s** at **`4 × 512K`** (45.6 GiB), **151.1 t/s** at **`2 × 1M`** (44.6 GiB), and **150.4 t/s** at **`1 × 1M`** solo (`n=15`, 37.9 GiB), plus **`Q8_0`** presets (`1 × 1M`, `2 × 512K`, `4 × 256K`). Live checks passed `reasoning_effort` (`low`/`medium`/`high`), executable Python codegen, multi-step OpenAI tool calls, and BF16 image recognition.

This guide targets **one** RTX PRO 5000 Blackwell on Forge: GPU index **1**, **48,935 MiB (47.8 GiB)**, compute capability **12.0**, bus `00000000:21:00.0`, blower software power limit **270 W** (VBIOS range 250 to 300 W; systemd unit in [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md)). Port **8093**, alias `muse-glimmer-1.5-gpu1`.

Index 0 is the 16 GB desktop GPU; indices 2 and 3 are the two 96 GB RTX PRO 6000 Max-Q cards. On GPU 1, port 8083 serves Inkling 2 Mini and port 8090 serves Qwen4-35B-A3B. If GPU 1 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8093\b'` returns nothing and `nvidia-smi -i 00000000:21:00.0` shows GPU 1 idle (~21 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf` (**21.30 GiB**, Top-1 `95.723%` vs. BF16; max-precision alt: `Q8_0` **27.58 GiB**) |
| **Drafter (DFlash-2)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (**2.76 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; raise to `n=15` for solo `1×1M`; `Q4_0` alt **1.47 GiB** unlocks `2×1M`) |
| **Projector (Vision/Video)** | `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**, `--image-max-tokens 4096`) |
| **Streams / Context (Primary)** | `--ctx-size 1048576`, `--parallel 4 --no-kv-unified` -> **4 private slots × 262,144 (256K)** (**38,338 MiB / 37.4 GiB** VRAM, **10.4 GiB** free; see [Parallel Stream Presets](#parallel-stream-presets) for `4×512K`, `2×1M`, `2×512K`, `1×1M`, and `Q8_0`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (CUDA 13.5, `sm_120a`) |

## Why `Q6_K` Wins on 48 GB

We benchmarked both `Q6_K` (21.30 GiB) and `Q8_0` (27.58 GiB) with `DFlash-2` (`Q8_0` and `Q4_0`) and BF16 vision live on GPU 1:

1. **`Q6_K` matches `Q8_0` accuracy while beating it on speed and VRAM:** AtomicChat measured `95.723%` Top-1 agreement on `Q6_K` vs. `95.729%` on `Q8_0`. On GPU 1's 270 W cap, `Q6_K` decodes faster across every tested preset (**150.4 vs. 122.7 t/s** solo `1×1M`; **206.2 vs. 192.7 t/s** at `4×256K`) and saves **6.0 GiB** of VRAM.
2. **Unlocks `4 × 512K` and `2 × 1M` on 48 GB:** Because Muse 1.5's 39 SWA-2048 + 13 global 2-KV-head layers cost only ~8.0 GiB per 1M `q8_0` KV tokens, `Q6_K` fits **`4 × 512K`** (`220.1 t/s` agg, 45.6 GiB) and **`2 × 1M`** (`151.1 t/s` agg, 44.6 GiB with `DFlash-2 Q4_0`) completely inside 47.8 GiB VRAM.
3. **Why `4 × 256K` is Primary over `4 × 512K`:** `4 × 256K` runs at **206.2 t/s** while leaving **10.4 GiB** free for large BF16 image/video prefill batches and keeping blower temps slightly cooler (**78 °C** vs. **81 °C**). Step up to `4 × 512K` (`45.6 GiB`) or `2 × 1M` (`44.6 GiB`) whenever a squad needs deeper slots.
4. **Shared `sm_120a` build:** Reuses `/data/AIML/llama.cpp-muse` (`055a5ff`) with zero rebuilds.

## Measured on This Card (GPU 1, RTX PRO 5000 @ 270 W Blower Cap)

Tested 2026-12-20 on upstream `llama.cpp` `master` **`055a5ff`**, `CUDA_VISIBLE_DEVICES=1`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision projector loaded (`--image-max-tokens 4096`):

### Raw `llama-bench` (no DFlash-2, `-p 512 -n 128 -ngl 99 -fa 1 -sm none -r 3`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Quality vs. BF16 (AtomicChat eval) |
| --- | ---: | ---: | ---: | --- |
| **`Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf`** | **21.28 GiB** | 2,241.77 ± 50.13 | **49.74 ± 0.03** | Top-1 `95.723%` · Mean KL `0.01803` |
| `Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf` | 27.57 GiB | **2,955.62 ± 73.40** | 40.31 ± 0.02 | Top-1 `95.729%` · Mean KL `0.01688` |

### Live `llama-server` - Solo and Concurrent Presets (`temp=1.0`, BF16 vision loaded)

| Profile | Weights / Drafter | Flags | Private Context / Stream | Peak VRAM | Per-Stream Speed | Aggregate Speed | Peak Power / Temp |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| **4-Lane 256K Squad (Primary)** ✅ | `Q6_K` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 4 --no-kv-unified` | **262,144** (256K) | **38,338 MiB (37.4 GiB)** | **55.3 to 73.4 t/s** | **206.2 t/s** *(38.3% acc)* | 271.4 W / 78 °C |
| **4-Lane 512K Deep Squad** ✅ | `Q6_K` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **524,288** (512K) | **46,690 MiB (45.6 GiB)** | **60.2 to 65.1 t/s** | **220.1 t/s** *(35.5% acc)* | 273.3 W / 81 °C |
| *4-Lane 512K (`DFlash-2 Q4_0` alt)* ✅ | `Q6_K` + `DFlash-2 Q4_0` (`n=7`) | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **524,288** (512K) | **45,370 MiB (44.3 GiB)** | 54.0 to 78.2 t/s | 200.1 t/s *(33.7% acc)* | 276.5 W / 81 °C |
| **2-Lane Native 1M** ✅ | `Q6_K` + `DFlash-2 Q4_0` (`n=7`) | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **1,048,576** (1M) | **45,678 MiB (44.6 GiB)** | **84.1 to 84.7 t/s** | **151.1 t/s** *(29.9% acc)* | 270.7 W / 81 °C |
| **2-Lane 512K** ✅ | `Q6_K` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 2 --no-kv-unified` | **524,288** (512K) | **38,388 MiB (37.5 GiB)** | **82.6 to 91.8 t/s** | **149.3 t/s** *(31.1% acc)* | 272.3 W / 77 °C |
| **1-Lane Native 1M Solo (`n=15`)** ✅ | `Q6_K` + `DFlash-2 Q8_0` (`n=15`) | `--ctx-size 1048576 --parallel 1` | **1,048,576** (1M) | **38,798 MiB (37.9 GiB)** | **150.4 t/s** *(127.3 greedy)* | 150.4 t/s *(25.3% acc)* | 270.9 W / 74 °C |
| *1-Lane Native 1M Solo (`n=7`)* ✅ | `Q6_K` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 1` | **1,048,576** (1M) | **38,798 MiB (37.9 GiB)** | 129.2 t/s *(118.9 greedy)* | 129.2 t/s *(39.6% acc)* | 275.7 W / 76 °C |
| **4-Lane 256K (`Q8_0` alt)** ✅ | `Q8_0` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 4 --no-kv-unified` | **262,144** (256K) | **44,460 MiB (43.4 GiB)** | 50.9 to 63.2 t/s | 192.7 t/s *(30.9% acc)* | 273.4 W / 71 °C |
| **2-Lane 512K (`Q8_0` alt)** ✅ | `Q8_0` + `DFlash-2 Q8_0` (`n=7`) | `--ctx-size 1048576 --parallel 2 --no-kv-unified` | **524,288** (512K) | **44,514 MiB (43.5 GiB)** | 79.8 to 89.7 t/s | 149.6 t/s *(33.2% acc)* | 275.5 W / 68 °C |
| **1-Lane Native 1M Solo (`Q8_0` alt)** ✅ | `Q8_0` + `DFlash-2 Q8_0` (`n=15`) | `--ctx-size 1048576 --parallel 1` | **1,048,576** (1M) | **44,920 MiB (43.9 GiB)** | **122.7 t/s** *(120.5 greedy)* | 122.7 t/s *(21.4% acc)* | 276.4 W / 62 °C |

*(Warm load time: **2.6 to 4.0 s**. All runs stayed cleanly inside the 270 W blower SW power cap [`0x0000000000000004`] with zero thermal throttling at 60 to 81 °C.)*

*(Live quality gate passed on Primary `Q6_K` `4 × 256K`: `reasoning_effort` scaled across `low` [118 reasoning chars] -> `medium` [419 chars] -> `high` [391 chars], returning exact `1591` up to **194.6 t/s**; generated Python Kahn's topological sort with cycle detection compiled and passed all assertions at **183.7 t/s**; multi-step OpenAI `list_dir` tool call emitted exact JSON `{"path":"/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 vision identified a synthetic 256×256 split red/blue PNG accurately: `"Left: red. Right: blue."`)*

## Weights

Store all files under `/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (shared with the RTX PRO 6000 guide):

```bash
mkdir -p /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# Primary: AtomicChat baked uncensored Q6_K (21.30 GiB) + BF16 vision projector (3.59 GiB)
# (Add Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf if you want the 27.58 GiB max-precision alt)
hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# DFlash-2 drafters (2.76 GiB Q8_0 primary; 1.47 GiB Q4_0 for 2x1M)
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --local-dir /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

## Build

Reuse the shared upstream `sm_120` tree at `/data/AIML/llama.cpp-muse` (`055a5ff`+, built in [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md#build)). Video input also requires `ffmpeg` and `ffprobe` on `PATH`.

## Server

Check `nvidia-smi -i 00000000:21:00.0` first. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 4-Lane 256K Squad: `Q6_K` + `DFlash-2 Q8_0` (`n=7`) + BF16 Vision (`4 × 256K`)

Allocates **4 private 262,144-token slots** in **37.4 GiB VRAM** (`38,338 MiB`, **10.4 GiB** free), delivering **206.2 t/s wall aggregate** (**55 to 73 t/s** per stream) at **78 °C**.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=1 ./llama-server \
  --model /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  --model-draft /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --mmproj /data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-gpu1 \
  --host 127.0.0.1 --port 8093 \
  --ctx-size 1048576 \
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

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, `--spec-draft-n-max`, or optional `--model` / `--model-draft`, then match Pi `models.json` `"contextWindow"` to per-slot `n_ctx_slot`:

| Preset | Changes from Primary | Pi `contextWindow` | VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane 256K Squad (Primary)** | As shown above | **`262144`** | 37.4 GiB (`38,338 MiB`) | 4-lane `pi-subagents` with 10.4 GiB free (**206.2 t/s** agg) |
| **4-Lane 512K Deep Squad** | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | 45.6 GiB (`46,690 MiB`) | Peak 48 GB throughput (**220.1 t/s** agg, 2.2 GiB free) |
| **2-Lane Native 1M** | Swap `--model-draft` to `Q4_0`, `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **`1048576`** | 44.6 GiB (`45,678 MiB`) | 2 parallel full-1M agents at **84 t/s** each (**151.1 t/s** agg) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 15` *(drop `--no-kv-unified`)* | **`1048576`** | 37.9 GiB (`38,798 MiB`) | Fastest solo interactive session (**150.4 t/s** `temp=1.0`) |
| **4-Lane 256K (`Q8_0` alt)** | Swap `--model` to `Q8_0` (27.58 GiB) | **`262144`** | 43.4 GiB (`44,460 MiB`) | Full 8-bit weights (**192.7 t/s** agg; `1×1M` solo **122.7 t/s**) |

## Confirm

Expected startup lines on `055a5ff` for the Primary `4 × 256K` command (~2.7 s warm load):

```text
srv    load_model: loading model '/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 262144, kv_unified = 'false'
init: DFlash target features via device buffer
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8093
```

Verify reasoning split (`low` vs. `medium` vs. `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8093/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-gpu1",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 1 thermals and power under load:

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit --format=csv
```

Expect `~38,338 MiB` (37.4 GiB) on Primary `4 × 256K`, `74 to 81 °C`, and `~270 W / 270.00 W`.

## Pi `models.json`

Match `id` to `--alias` (`muse-glimmer-1.5-gpu1`) and `contextWindow` to per-slot `n_ctx_slot` (**`262144`** for Primary `4×256K`; `524288` for `4×512K` or `2×512K`; `1048576` for `2×1M` or `1×1M`). Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8093/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "muse-glimmer-1.5-gpu1",
          "name": "Muse Glimmer 1.5 30B Uncensored Q6_K + DFlash-2 (4x256K q8/q8) - RTX PRO 5000",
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
mkdir -p .pi/agent
```

Save the JSON above to `.pi/agent/models.json` and the block below to `.pi/agent/settings.json`:

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "muse-glimmer-1.5-gpu1",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-gpu1",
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

- Sibling RTX PRO 5000 guides: [RTX-PRO-5000-Qwen4-35B-A3B.md](RTX-PRO-5000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Inkling-2-Mini.md](RTX-PRO-5000-Inkling-2-Mini.md) · [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md)
- RTX PRO 6000 reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Model repos: [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) · [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (upstream `llama.cpp` `master` `055a5ff` on GPU 1, 270 W blower cap: tested `Q6_K` and `Q8_0` + `DFlash-2` + BF16 vision; Primary `Q6_K` `4 × 256K` [37.4 GiB, 206.2 t/s agg], `4 × 512K` [220.1 t/s], `2 × 1M` [151.1 t/s], `1 × 1M` solo [150.4 t/s], and `Q8_0` alts)

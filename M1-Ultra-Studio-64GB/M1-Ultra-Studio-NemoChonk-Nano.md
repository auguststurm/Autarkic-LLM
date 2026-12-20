# M1 Ultra Mac Studio (64 GB) - NemoChonk Nano 95B-A7B Uncensored

> ⚠️ **Not yet tested** on Apple Silicon (researched 2026-12-19 from live `llama.cpp` `master` **`055a5ff`** Blackwell measurements, verified Metal `MXFP4`/NemoChonk source support in `055a5ff`, and AtomicChat's measured `IQ2_M` + BF16 vision footprint of **36.11 GiB**). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure before raising context.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact Mac Studio)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md
>
> Help me set up, test, and tune this untested 64 GB Mac Studio (Metal) guide for my exact
> Mac so I can use NemoChonk Nano 95B-A7B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My exact Mac model and chip (`sysctl -n machdep.cpu.brand_string`, total RAM, and
>    current memory pressure in Activity Monitor with my normal desktop apps open).
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI,
>    and whether I want AtomicChat Uncensored IQ2_M (safest) or Unsloth Standard UD-IQ3_XXS.
>
> Never instruct raising `sysctl iogpu.wired_limit_mb` blindly. Start at the safe 1x128K
> baseline, verify load -> green Activity Monitor Memory Pressure -> first decode -> tool
> call, then tune context to my exact Mac and summarize my real numbers so I can help
> graduate this guide to Tested.
> ```

**Apple Silicon Metal (`arm64`).** Apple M1 Ultra Mac Studio: 20-core CPU, 48- or 64-core GPU, **800 GB/s** unified memory, **64 GB** pool (~**48 GiB** default macOS Metal wired-memory limit). **64 GB M1 Max** and **M2 Max Mac Studios** (400 GB/s) can use this exact guide and memory budget at roughly half the decode speed. Build natively on macOS (`uname -m` prints `arm64`). Port **8080**, alias `nemochonk-nano-m1ultra`. Before starting, confirm `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing and check Activity Monitor Memory Pressure with your normal desktop apps open.

Paths: `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-nemochonk` (reuse any existing Metal upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on Apple Silicon Metal (ported 2026-12-19 from tested `055a5ff` runs + AtomicChat `IQ2_M` footprint) |
| **Weights (Primary)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf` (34.71 GB decimal, **32.33 GiB**, single file) |
| **Projector (Vision)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3.38 GB decimal, **3.14 GiB**; drop for text-only to save ~3.2 GiB) |
| **Higher-Precision Alt (Non-Uncensored)** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-IQ3_XXS` (**38.56 GiB**, ~41 to 43 GiB text-only at `1×128K`; tighter, watch Memory Pressure) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 1` -> **1 slot × 131,072 (128K)** (~**37.5 to 39.0 GiB** est. unified memory, well under macOS's ~48 GiB wired limit and leaving **~25+ GiB** for macOS, display, browser, and IDE) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Official Mistral 5 Nano defaults: temp **1.0**, top_p **1.0**, min_p **0.005** |
| **Thinking** | `--jinja --chat-template-file ~/Documents/GitHub/llama.cpp-nemochonk/models/templates/mistralai-NemoChonk.jinja --reasoning-effort high`. Valid values: **`low`**, **`high`**, **`max`** only |
| **Binary** | `~/Documents/GitHub/llama.cpp-nemochonk/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math and Apple Silicon Safety

Unified memory on a 64 GB Mac Studio is shared between macOS, WindowServer (your monitors), browser/IDE, and Metal GPU buffers. Pushing Metal near macOS's wired limit causes severe display corruption (such as fuchsia screen artifacts) or system freezes.

1. **Why `IQ2_M` (32.33 GiB) is Primary, and why native `MXFP4_MOE` and `IQ2_S` are skipped:**
   - **Skip native `MXFP4_MOE` (49.71 GiB) on 64 GB macOS:** Weights alone exceed macOS's default **~48 GiB** Metal wired GPU limit before adding vision, KV cache, or compute buffers. Do **not** blindly raise `sysctl iogpu.wired_limit_mb` to force 50+ GiB weights onto a 64 GB desktop Mac.
   - **Skip `IQ2_S` (26.81 GiB) and `IQ1_S` (21.90 GiB):** AtomicChat's own evaluation caught `IQ2_S` failing simple translation prompts. `IQ2_M` is the realistic uncensored quality floor and keeps NemoChonk's indexer and SSM alpha/beta projections at `Q8_0` where shapes allow.
   - **Why `IQ2_M` fits safely:** AtomicChat measured **`36.11 GiB`** peak GPU memory for `IQ2_M` + BF16 vision at 2K context. Adding NemoChonk's compact `q8_0/q8_0` KV cache (**~0.85 GiB per 128K** tokens, calibrated from our live `~6.8 GiB per 1M` Blackwell run) puts the **`1 × 128K` baseline at ~37.5 to 39.0 GiB** (**~9 to 10 GiB below** macOS's default ~48 GiB wired limit, leaving **~25+ GiB** for macOS and desktop apps).
2. **Safe estimated memory ladder (64 GB Mac Studio):**
   - **Primary (`IQ2_M` + BF16 vision, `1 × 128K`):** **`~37.5 to 39.0 GiB`** (safest starting point).
   - **Stretch Solo (`IQ2_M` + BF16 vision, `1 × 256K`):** **`~38.5 to 40.0 GiB`**.
   - **2-Lane Squad (`IQ2_M` + BF16 vision, `2 × 128K`):** **`~39.5 to 41.0 GiB`**.
   - **Deep Solo (`IQ2_M` + BF16 vision, `1 × 512K`):** **`~40.5 to 42.0 GiB`** (or **`1 × 1M` text-only** without `--mmproj` at **`~41.0 to 42.5 GiB`**).
   - **Optional 3-bit Standard Alt (`unsloth` `UD-IQ3_XXS`, 38.56 GiB, text-only, `1 × 128K`):** **`~41.0 to 42.5 GiB`** (or **~43 to 44 GiB** with `ggml-org` `mmproj-Q8_0.gguf` 1.70 GiB). Close heavy apps first and watch Activity Monitor closely.
3. **Metal hygiene:** Keep default `mmap`. Never copy CUDA flags (`--load-mode none`, `GGML_CUDA_*`, `CMAKE_CUDA_ARCHITECTURES`) into a macOS command.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)) is **public and ungated**. You do not need a Hugging Face account or token to download these files. (If Hugging Face rate-limits anonymous downloads on your network, create a free account at [huggingface.co/join](https://huggingface.co/join) and run `hf auth login`.)

### Method A - Anonymous `hf download` (fastest, no login required)

Install the `hf` CLI once if needed (`curl -LsSf https://hf.co/cli/install.sh | bash -s`), then run without logging in:

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF

hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --local-dir ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/*" \
  --include "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --include "LICENSE.md"
```

### Method B - Zero-install `curl` fallback (no `hf` CLI, no account, auto-resumes)

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M
curl -L -C - -o NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf"

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF
curl -L -C - -o mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
```

*(Optional higher-precision non-uncensored alternative: `curl -L -C - -o NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf"`.)*

## Build

Clone and build [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` (**`055a5ff` or newer**) natively on macOS (`#35028`, `#35052`, `#35070`, and `#35206` NemoChonk support; native Metal kernels included). Do not use `llama-cpp-turboquant` or `llama.cpp-prism`. See [local-setup.md](../local-setup.md#1-prerequisites) for Xcode Command Line Tools and CMake prerequisites.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-nemochonk
cd llama.cpp-nemochonk
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)" --target llama-server llama-bench
```

Confirm your Metal device before launching:

```bash
cd ~/Documents/GitHub/llama.cpp-nemochonk/build/bin
./llama-server --list-devices
```

## Server

Open Activity Monitor -> Memory tab first and confirm Memory Pressure is **Green** and `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing.

### Primary - Safe 128K Baseline: `IQ2_M` + BF16 Vision (`1 × 128K`)

Allocates **1 private 131,072-token slot** (~**37.5 to 39.0 GiB** estimated unified memory, staying safely under macOS's ~48 GiB wired limit with ~25+ GiB free for macOS and desktop apps):

```bash
cd ~/Documents/GitHub/llama.cpp-nemochonk/build/bin

./llama-server \
  --model ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf \
  --mmproj ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --alias nemochonk-nano-m1ultra \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 131072 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 1 \
  --ubatch-size 512 \
  --jinja \
  --chat-template-file ~/Documents/GitHub/llama.cpp-nemochonk/models/templates/mistralai-NemoChonk.jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --n-predict 16384
```

### Presets (Step Up Only While Memory Pressure Stays Green)

Swap only `--ctx-size` and `--parallel`, then match Pi `models.json` `"contextWindow"` to per-slot `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` with | Pi `contextWindow` | Est. Unified Memory | Best For |
| --- | --- | ---: | ---: | --- |
| **1-Lane 128K (Primary)** | `--ctx-size 131072 --parallel 1` | **`131072`** | ~37.5 to 39.0 GiB | Safest daily desktop baseline on 64 GB macOS |
| **1-Lane 256K** | `--ctx-size 262144 --parallel 1` | **`262144`** | ~38.5 to 40.0 GiB | Larger codebases and long drafts |
| **2-Lane 128K Squad** | `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | ~39.5 to 41.0 GiB | Main Pi session + 1 hot subagent (best on 800 GB/s M1 Ultra) |
| **1-Lane 512K** | `--ctx-size 524288 --parallel 1` | **`524288`** | ~40.5 to 42.0 GiB | Deep repository sessions (check Memory Pressure) |
| **1-Lane 1M (Text-Only)** | Drop `--mmproj ...`, `--ctx-size 1048576 --parallel 1` | **`1048576`** | ~41.0 to 42.5 GiB | Full 1M context without image input |

### Flag Reference

| Flag | Why |
| --- | --- |
| Default `mmap` (omitted) | Best practice on macOS Apple Silicon; never pass CUDA `--load-mode none` |
| `--mmproj ...-BF16.gguf` | Pixtral BF16 vision projector (3.14 GiB); omit for text-only to reclaim ~3.2 GiB |
| `--ctx-size 131072 --parallel 1 --fit off` | Pins 128K context safely under macOS's default ~48 GiB Metal wired limit |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | Compact ~0.85 GiB per 128K across NemoChonk's sparse indexed MQA layers |
| `--jinja --chat-template-file .../mistralai-NemoChonk.jinja` | Separates `reasoning_content` cleanly from `content` and parses `[TOOL_CALLS]` |
| `--reasoning-effort high` | Default balanced reasoning level. Valid values are strictly **`low`**, **`high`**, and **`max`** (`medium`, `xhigh`, and `off` raise an error) |
| `--temp 1.0 --top-p 1.0 --min-p 0.005` | Official Mistral 5 Nano Preview sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 16384` | Thinking tokens count against the output cap; prevents mid-thought truncation |

## Confirm (Safe Smoke-Test Ladder)

Run these steps in order before raising context or trying `UD-IQ3_XXS`:

1. **Check raw Metal speed first** (`llama-bench`):

```bash
cd ~/Documents/GitHub/llama.cpp-nemochonk/build/bin
./llama-bench -m ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf \
  -p 512 -n 128 -ngl 99 -fa 1 -r 3
```

2. **Start the Primary `1 × 128K` server** and look for `n_slots = 1, n_ctx_slot = 131072`, `model loaded`, and `listening on http://localhost:8080`.
3. **Check Activity Monitor -> Memory** (or `vm_stat`): confirm Memory Pressure stays **Green**, Swap Used stays near `0`, and displays stay artifact-free. If Memory Pressure turns yellow/red, stop the server and drop `--mmproj` first.
4. **Verify reasoning split and decode:**

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-m1ultra",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Expect `content: 1591` and a non-zero `reasoning chars` count.

5. **Run a live tool call in Pi** (for example `ls` on a local directory) before testing `1 × 256K` or `2 × 128K`.

## Pi `models.json`

Match `id` to `--alias` (`nemochonk-nano-m1ultra`) and match `contextWindow` to per-slot `n_ctx_slot` (**`131072`** for Primary `1×128K` or `2×128K`; `262144` for `1×256K`; `524288` for `1×512K`; `1048576` for `1×1M` text-only). Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "nemochonk-nano-m1ultra",
          "name": "NemoChonk Nano 95B-A7B Uncensored IQ2_M (1x128K q8/q8) - M1 Ultra 64GB",
          "contextWindow": 131072,
          "maxTokens": 16384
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
  "defaultModel": "nemochonk-nano-m1ultra",
  "subagents": {
    "defaultModel": "llama-cpp/nemochonk-nano-m1ultra",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Have a 64 GB Mac Studio (M1 Ultra, M1 Max, or M2 Max)? Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md"`, or open an issue/PR reporting:
- Mac chip (M1 Ultra / M1 Max / M2 Max), macOS version, and `llama.cpp` commit hash
- `llama-bench` `pp512` and `tg128` speeds
- Activity Monitor Memory Pressure and `llama-server` memory usage at `1×128K` (and any stretch presets)
- Whether tool calls, `reasoning_effort` (`low`/`high`/`max`), and BF16 vision passed

## See Also

- Tested reference: [Dual-RTX6000-NemoChonk-Nano.md](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md)
- Sibling 64 GB Mac Studio guides: [M1-Ultra-Studio-Inkling-2-Mini.md](M1-Ultra-Studio-Inkling-2-Mini.md) · [M1-Max-Studio-Inkling-2-Mini.md](../M1-Max-Studio-64GB/M1-Max-Studio-Inkling-2-Mini.md) · [M2-Max-Studio-Inkling-2-Mini.md](../M2-Max-Studio-64GB/M2-Max-Studio-Inkling-2-Mini.md)
- Model repos: [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) · [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- Pi harness rules: [agentic-harnesses.md - NemoChonk Nano 95B-A7B](../agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent)

**Last Updated:** 2026-12-19 (⚠️ Untested M1 Ultra 64 GB Mac Studio Metal port [also compatible with 64 GB M1 Max / M2 Max] on `llama.cpp` `055a5ff`: `IQ2_M` + BF16 vision @ `1×128K` safe baseline, stretch presets, optional `UD-IQ3_XXS`, Grok/Gemini tuning box, and anonymous no-HF-account downloads)

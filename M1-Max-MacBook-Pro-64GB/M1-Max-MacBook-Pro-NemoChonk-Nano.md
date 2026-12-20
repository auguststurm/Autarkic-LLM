# M1 Max MacBook Pro (64 GB) - NemoChonk Nano 95B-A7B Uncensored

> ⚠️ **Not yet tested** on an M1 Max MacBook Pro 64 GB (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** Blackwell measurements, verified Metal `MXFP4`/NemoChonk support in `055a5ff`, and AtomicChat's measured `IQ2_M` + BF16 vision footprint of **36.11 GiB**). Plug into AC power for sustained 95B sessions and follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder).

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact MacBook Pro)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md
>
> Help me set up, test, and tune this untested M1 Max MacBook Pro 64 GB (Metal) guide for
> my exact Mac so I can use NemoChonk Nano 95B-A7B offline for real work. If you do not
> have terminal access, give me short read-only check commands and wait for my pasted output.
> Before giving download or build commands, ask me for:
> 1. My exact M1 Max GPU core count (24-core vs 32-core) and Activity Monitor Memory
>    Pressure with my normal laptop apps open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Never instruct raising `sysctl iogpu.wired_limit_mb` blindly and never pass CUDA flags.
> Start at the safe 1x128K baseline (IQ2_M), verify load -> green Activity Monitor Memory
> Pressure -> decode -> tool call, then summarize real numbers to graduate this guide.
> ```

**Apple Silicon Metal (`arm64`).** Apple M1 Max MacBook Pro (14-inch or 16-inch): 10-core CPU, 24- or 32-core GPU, **400 GB/s** unified memory, **64 GB** pool (~**48 GiB** default macOS Metal wired-memory limit). Plug into AC power during heavy 95B sessions; for faster daily coding on battery, prefer [M1-Max-MacBook-Pro-Qwen4-35B-A3B.md](M1-Max-MacBook-Pro-Qwen4-35B-A3B.md) or [M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md](M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md). Port **8080**, alias `nemochonk-nano-m1max-mbp`.

Paths: `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on M1 Max MacBook Pro 64 GB (ported 2026-12-20 from tested `055a5ff` runs + AtomicChat `IQ2_M` footprint) |
| **Weights (Primary)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf` (**32.33 GiB**, single file; optional higher-bit non-uncensored alt: `unsloth` `UD-IQ3_XXS` **38.56 GiB**) |
| **Projector (Vision)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (**3.14 GiB**; drop for text-only to save ~3.2 GiB) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 1` -> **1 slot × 131,072 (128K)** (~**37.5 to 39.0 GiB** est. unified memory, **~9 to 10 GiB below** macOS's ~48 GiB wired limit, **~25+ GiB free**) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Official Mistral 5 Nano defaults: temp **1.0**, top_p **1.0**, min_p **0.005** |
| **Thinking** | `--jinja --chat-template-file ~/Documents/GitHub/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja --reasoning-effort high`. Valid values: **`low`**, **`high`**, **`max`** only |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math and Laptop Safety

1. **Why `IQ2_M` (32.33 GiB) is Primary on 64 GB macOS:**
   - **Skip native `MXFP4_MOE` (49.71 GiB):** Exceeds macOS's default ~48 GiB Metal wired limit and risks display corruption (fuchsia screen artifacts) or freezes. Never raise `sysctl iogpu.wired_limit_mb` blindly.
   - **Skip `IQ2_S` / `IQ1_S`:** AtomicChat caught `IQ2_S` failing simple translation prompts.
   - **Primary (`IQ2_M` + BF16 vision, `1 × 128K`):** AtomicChat measured `36.11 GiB` peak GPU memory at 2K context; adding NemoChonk's compact `q8_0` KV (`~0.85 GiB` per 128K) lands at **`~37.5 to 39.0 GiB`**, leaving **~25+ GiB** for macOS and laptop apps.
2. **Stretch presets (only while Memory Pressure stays Green):** `1 × 256K` (~39.5 GiB), `1 × 512K` (~41.5 GiB), or `1 × 1M` text-only without `--mmproj` (~42.0 GiB).
3. **Realistic speed expectation:** At 400 GB/s (half of M1 Ultra's 800 GB/s), expect roughly **~15 to 25 t/s** solo, which is fast enough for deep reasoning, architecture, and screenwriting on AC power.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF

hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --local-dir ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/*" \
  --include "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --include "LICENSE.md"
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M
curl -L -C - -o NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf"

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF
curl -L -C - -o mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
```

## Build

Reuse `~/Documents/GitHub/llama.cpp-muse` if already built at upstream `master` **`055a5ff`+** on macOS:

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)" --target llama-server llama-bench
```

## Server

Check Activity Monitor -> Memory is **Green** and `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing first.

### Primary - Safe 128K Baseline: `IQ2_M` + BF16 Vision (`1 × 128K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf \
  --mmproj ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --alias nemochonk-nano-m1max-mbp \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 131072 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 1 \
  --ubatch-size 512 \
  --jinja \
  --chat-template-file ~/Documents/GitHub/llama.cpp-muse/models/templates/mistralai-NemoChonk.jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --n-predict 16384
```

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `IQ2_M`.
2. Start the Primary `1 × 128K` server and confirm `n_slots = 1, n_ctx_slot = 131072` and `listening on http://localhost:8080`.
3. Check Activity Monitor -> Memory: confirm Memory Pressure stays **Green** and Swap Used stays near `0`. If yellow/red, omit `--mmproj`.
4. Verify reasoning split (`low` vs `high` vs `max`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-m1max-mbp",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `1 × 256K`.

## Pi `models.json`

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "nemochonk-nano-m1max-mbp",
          "name": "NemoChonk Nano 95B-A7B Uncensored IQ2_M (1x128K q8/q8) - M1 Max MBP 64GB",
          "contextWindow": 131072,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "nemochonk-nano-m1max-mbp",
  "subagents": {
    "defaultModel": "llama-cpp/nemochonk-nano-m1max-mbp",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md"`, or report your GPU core count (24 vs 32), `llama-bench` speed, Activity Monitor Memory Pressure, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-NemoChonk-Nano.md](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md)
- Companion M1 Max MacBook Pro 64 GB guides: [M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md](M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md) · [M1-Max-MacBook-Pro-Qwen4-35B-A3B.md](M1-Max-MacBook-Pro-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - NemoChonk Nano 95B-A7B](../agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M1 Max MacBook Pro 64 GB Metal port on `llama.cpp` `055a5ff`: `IQ2_M` + BF16 vision @ `1×128K`, stretch presets, optional `UD-IQ3_XXS`, Grok/Gemini tuning box, and anonymous downloads)

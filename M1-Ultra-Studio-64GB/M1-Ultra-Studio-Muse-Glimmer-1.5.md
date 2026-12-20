# M1 Ultra Mac Studio (64 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on Apple Silicon (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** / `b13499` Blackwell measurements and verified Metal support). **64 GB M1 Max** and **M2 Max Mac Studios** (400 GB/s) use this exact guide and memory budget at roughly half the decode speed. Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact Mac Studio)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested 64 GB Mac Studio (Metal) guide for my exact
> Mac so I can use Muse Glimmer 1.5 30B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My exact Mac chip (M1 Ultra vs M1 Max vs M2 Max) and Activity Monitor Memory Pressure.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Never instruct raising `sysctl iogpu.wired_limit_mb` blindly and never pass CUDA flags.
> Start at the safe 1x512K baseline (Q8_0) without DFlash-2, verify load -> green Activity
> Monitor Memory Pressure -> decode -> tool call, then A/B test DFlash-2 Q8_0 and summarize
> real numbers so we can graduate this guide to Tested.
> ```

**Apple Silicon Metal (`arm64`).** Apple M1 Ultra Mac Studio: 20-core CPU, 48- or 64-core GPU, **800 GB/s** unified memory, **64 GB** pool (~**48 GiB** default macOS Metal wired limit). Also serves **64 GB M1 Max** and **M2 Max** Mac Studios (400 GB/s). Port **8080**, alias `muse-glimmer-1.5-m1ultra`.

Paths: `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on Apple Silicon Metal (ported 2026-12-20 from tested `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf` (**27.58 GiB**; faster 400 GB/s M1/M2 Max alt: `Q6_K` **21.30 GiB**) |
| **Projector (Vision/Video)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**, `--image-max-tokens 4096`) |
| **Drafter (Optional DFlash-2)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (**2.76 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; A/B test after clean baseline load) |
| **Streams / Context (Primary)** | `--ctx-size 524288`, `--parallel 1` -> **1 slot × 524,288 (512K)** (~**36.5 GiB** est. without DFlash-2, ~**39.3 GiB** with DFlash-2; safely under macOS's ~48 GiB wired limit, **~25 to 27 GiB free**) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math (64 GB Mac Studio Metal)

1. **Primary (`Q8_0` + BF16 vision, `1 × 512K`, no DFlash-2):** `27.58 + 3.59 + ~4.0 + ~1.3` = **`~36.5 GiB`** (**~11.5 GiB below** macOS's ~48 GiB wired limit, **~27.5 GiB free**). Adding `DFlash-2 Q8_0` (`2.76 GiB`) lands at **`~39.3 GiB`** (**~8.7 GiB** under wired limit).
2. **Native 1M Solo (`Q8_0` + BF16 vision, `1 × 1M`):** **`~40.5 GiB`** without DFlash-2 (**`~43.3 GiB`** with DFlash-2; watch Activity Monitor).
3. **`Q6_K` Alt (`21.30 GiB`, ideal for 400 GB/s M1/M2 Max):** `1 × 1M` or `2 × 512K` with DFlash-2 + vision lands at **`~37.0 GiB`** (**~27 GiB free**).
4. **Metal hygiene:** Keep default `mmap`. Never pass CUDA flags and never raise `sysctl iogpu.wired_limit_mb` blindly.

## Weights (No Hugging Face Account Needed)

Both repositories ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) and [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)) are **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"
curl -L -C - -o mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
curl -L -C - -o dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  "https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
```

## Build

Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff`+** built natively on macOS (`brew install ffmpeg` for video inputs):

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

### Primary - Safe 512K Baseline: `Q8_0` + BF16 Vision (`1 × 512K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  --mmproj ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-m1ultra \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 524288 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 1 \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --n-predict 32768
```

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q8_0`.
2. Start the Primary `1 × 512K` server and confirm `n_slots = 1, n_ctx_slot = 524288` and `listening on http://localhost:8080`.
3. Check Activity Monitor -> Memory: confirm Memory Pressure stays **Green** and Swap Used stays near `0`.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-m1ultra",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi, then A/B test `DFlash-2 Q8_0` (`--spec-type draft-dflash2 --spec-draft-n-max 7`) or `1 × 1M`.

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
          "id": "muse-glimmer-1.5-m1ultra",
          "name": "Muse Glimmer 1.5 30B Uncensored Q8_0 (1x512K q8/q8) - M1 Ultra 64GB",
          "contextWindow": 524288,
          "maxTokens": 32768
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
  "defaultModel": "muse-glimmer-1.5-m1ultra",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-m1ultra",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md"`, or report your chip (M1 Ultra / M1 Max / M2 Max), `llama-bench` speed, live DFlash-2 speedup, Activity Monitor Memory Pressure, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Companion 64 GB Mac Studio guides: [M1-Ultra-Studio-NemoChonk-Nano.md](M1-Ultra-Studio-NemoChonk-Nano.md) · [M1-Ultra-Studio-Qwen4-35B-A3B.md](M1-Ultra-Studio-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M1 Ultra 64 GB Mac Studio Metal port [also covers 64 GB M1/M2 Max] on `llama.cpp` `055a5ff`: `Q8_0` + BF16 vision @ `1×512K`, optional DFlash-2 `Q8_0` and `Q6_K` alts, Grok/Gemini tuning box, and anonymous downloads)

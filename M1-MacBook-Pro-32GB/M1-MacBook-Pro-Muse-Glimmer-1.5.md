# M1 Pro MacBook Pro (32 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on an M1 Pro MacBook Pro (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** / `b13499` Blackwell measurements and verified AtomicChat GGUF sizes). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure before raising context.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact MacBook Pro)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested M1 Pro 32 GB (Metal) guide for my exact Mac
> so I can use Muse Glimmer 1.5 30B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My exact Mac chip and Activity Monitor Memory Pressure with my normal desktop apps open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Never instruct raising `sysctl iogpu.wired_limit_mb` blindly and never pass CUDA flags.
> Start at the safe text-only 1x128K baseline (Q4_K_M), verify load -> green Activity
> Monitor Memory Pressure -> decode -> tool call, then summarize real numbers so we can
> graduate this guide to Tested.
> ```

**Apple Silicon Metal (`arm64`).** Apple M1 Pro MacBook Pro (**32 GB unified memory**, **200 GB/s**, **~24 GiB** default macOS Metal wired-memory limit, shared with macOS, display, browser, and IDE). Port **8080**, alias `muse-glimmer-1.5-m1pro`.

Paths: `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on M1 Pro 32 GB Metal (ported 2026-12-20 from tested `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` (**15.77 GiB**; lighter alt: `IQ4_XS` **14.17 GiB**) |
| **Projector (Vision)** | Omitted in Primary to protect ~24 GiB wired headroom (optional CPU vision: add `mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` with `--no-mmproj-offload` if >= 14 GiB RAM stays free) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 1` -> **1 slot × 131,072 (128K)** (~**18.0 GiB** est. unified memory, **~6 GiB below** macOS's ~24 GiB wired limit and **~14 GiB free** for macOS and desktop apps) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math (32 GB Laptop Metal Safety)

1. **Primary (`Q4_K_M` text-only, `1 × 128K`):** `15.77 GiB` weights + `~1.0 GiB` KV + `~1.2 GiB` Metal compute = **`~18.0 GiB`** (**~6 GiB below** macOS's ~24 GiB wired cap, **~14 GiB free** for macOS, display, browser, and IDE).
2. **Busy Laptop Fallback (`IQ4_XS` 14.17 GiB or `1 × 64K`):** **`~16.0 to 16.4 GiB`** (**~16 GiB free**).
3. **Stretch Solo (`Q4_K_M`, `1 × 256K`):** **`~19.0 GiB`** (only if Activity Monitor stays **Green**).
4. **Metal hygiene:** Keep default `mmap`. Never pass CUDA flags and never raise `sysctl iogpu.wired_limit_mb` blindly.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
```

## Build

Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff`+** built natively on macOS:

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

### Primary - Safe Text-Only 128K Baseline: `Q4_K_M` (`1 × 128K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --alias muse-glimmer-1.5-m1pro \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 131072 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 1 \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --n-predict 16384
```

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q4_K_M`.
2. Start the Primary `1 × 128K` server and confirm `n_slots = 1, n_ctx_slot = 131072` and `listening on http://localhost:8080`.
3. Check Activity Monitor -> Memory: confirm Memory Pressure stays **Green** and Swap Used stays near `0`.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-m1pro",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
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
          "id": "muse-glimmer-1.5-m1pro",
          "name": "Muse Glimmer 1.5 30B Uncensored Q4_K_M (1x128K q8/q8) - M1 Pro 32GB",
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
  "defaultModel": "muse-glimmer-1.5-m1pro",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-m1pro",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md"`, or report your `llama-bench` speed, Activity Monitor Memory Pressure, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M1 Pro 32 GB MacBook Pro Metal port on `llama.cpp` `055a5ff`: text-only `Q4_K_M` @ `1×128K`, `IQ4_XS` fallback, Grok/Gemini tuning box, and anonymous downloads)

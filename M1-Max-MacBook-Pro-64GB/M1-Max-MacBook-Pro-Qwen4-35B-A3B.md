# M1 Max MacBook Pro (64 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an M1 Max MacBook Pro 64 GB (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** Blackwell measurements and verified AtomicChat v6 shard sizes and 300-task panel results). Tuned for **400 GB/s** unified memory and laptop workloads. Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact MacBook Pro)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested M1 Max MacBook Pro 64 GB (Metal) guide for
> my exact Mac so I can use Qwen4-35B-A3B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My exact M1 Max GPU core count (24-core vs 32-core) and Activity Monitor Memory
>    Pressure with my normal laptop apps open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Never instruct raising `sysctl iogpu.wired_limit_mb` blindly and never pass CUDA flags.
> Remember BOTH Qwen4 shards share the 64 GB unified pool. Start at the safe 1x256K baseline
> (AD-IQ3_S), verify load -> green Activity Monitor Memory Pressure -> decode -> tool call,
> then tune context or `MTP n=2` and summarize real numbers to graduate this guide to Tested.
> ```

**Apple Silicon Metal (`arm64`).** Apple M1 Max MacBook Pro (14-inch or 16-inch): 10-core CPU, 24- or 32-core GPU, **400 GB/s** unified memory, **64 GB** pool (~**48 GiB** default macOS Metal wired-memory limit). Port **8080**, alias `qwen4-35b-m1max-mbp`.

Paths: `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on M1 Max MacBook Pro 64 GB (ported 2026-12-20 from tested `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` (+ shard 2 PLE; **28.95 GiB** total unified RAM: **18.22 GiB** Metal shard 1 + **10.73 GiB** PLE; highest AtomicChat panel score `267/300`; higher-bit alt: `AD-Q4_K_M` **35.92 GiB** total) |
| **Repair Adapter** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (A/B test `n=2` solo after baseline passes) |
| **Projector (Vision)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.73 GiB shard-2 PLE table resident in unified RAM mmap; switch to `--lazy-mode auto` during heavy Docker/IDE sessions) |
| **Streams / Context (Primary)** | `--ctx-size 262144`, `--parallel 1` -> **1 slot × 262,144 (256K)** (~**24.5 GiB** Metal + **10.7 GiB** PLE = **~35.2 GiB** total unified RAM, leaving **~28.8 GiB free** for macOS and laptop apps) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math (Why `AD-IQ3_S` Shines on a 400 GB/s Laptop)

1. **Primary (`AD-IQ3_S`, `1 × 256K`, BF16 vision, `MTP n=1`):** `18.22 GiB` Metal weights + `0.84 GiB` vision + `~5.1 GiB` KV/MTP + `~1.0 GiB` compute = **`~25.2 GiB` Metal** + `10.73 GiB` PLE = **`~35.9 GiB` total** (**~28 GiB free** for macOS, browsers, and IDEs).
2. **2-Lane Squad (`AD-IQ3_S`, `2 × 128K`):** **`~36.0 GiB` total** (**~28 GiB free**).
3. **Deep Solo (`AD-IQ3_S`, `1 × 512K`):** **`~41.0 GiB` total** (**~23 GiB free**).
4. **Higher-Bit Alt (`AD-Q4_K_M`, 35.92 GiB total, `1 × 128K`):** **`~40.3 GiB` total** (**~23.7 GiB free**).
5. **Metal hygiene:** Keep default `mmap`. Never pass CUDA flags and never raise `sysctl iogpu.wired_limit_mb` blindly.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
cd ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
curl -L -C - -o mmproj-Qwen4-35B-A3B-BF16.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf"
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

### Primary - Fast 256K Laptop Baseline: `AD-IQ3_S` + Repair LoRA + `MTP n=1` (`1 × 256K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  --lora ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-m1max-mbp \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 262144 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --lazy-mode off \
  --parallel 1 \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --n-predict 32768
```

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `AD-IQ3_S`.
2. Start the Primary `1 × 256K` server and confirm `creating MTP draft context`, `n_slots = 1, n_ctx_slot = 262144`, and `listening on http://localhost:8080`.
3. Check Activity Monitor -> Memory: confirm Memory Pressure stays **Green** and Swap Used stays near `0`.
4. Verify reasoning split (`low` vs `off`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-m1max-mbp",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `MTP n=2`, `2 × 128K`, or `1 × 512K`.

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
          "id": "qwen4-35b-m1max-mbp",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ3_S + Repair LoRA + MTP (1x256K q8/q8) - M1 Max MBP 64GB",
          "contextWindow": 262144,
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
  "defaultModel": "qwen4-35b-m1max-mbp",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-m1max-mbp",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md"`, or report your GPU core count (24 vs 32), `llama-bench` speed, live `MTP n=1`/`n=2` speed, Activity Monitor Memory Pressure, and tool-call pass.

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Companion M1 Max MacBook Pro 64 GB guides: [M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md](M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md) · [M1-Max-MacBook-Pro-NemoChonk-Nano.md](M1-Max-MacBook-Pro-NemoChonk-Nano.md)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M1 Max MacBook Pro 64 GB Metal port on `llama.cpp` `055a5ff`: `AD-IQ3_S` + Repair LoRA + `MTP n=1` + BF16 vision @ `1×256K`, `AD-Q4_K_M` alt, Grok/Gemini tuning box, and anonymous downloads)

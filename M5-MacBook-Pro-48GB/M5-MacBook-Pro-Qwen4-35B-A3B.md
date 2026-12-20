# M5 MacBook Pro (48 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an M5 MacBook Pro (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** Blackwell measurements, verified AtomicChat v6 shard sizes and 300-task panel results, and macOS 48 GB unified-memory headroom rules). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure before raising context.

> 🤖 **Tune This Guide with Grok or Gemini (or OpenAI Enterprise on a Work Laptop)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees. Prefer **Grok** or **Gemini** web chat or local coding agent (do **not** use Anthropic/Claude; see [README](../README.md)).
>
> **Locked to OpenAI Enterprise on a work laptop?** Pick the highest-tier **Thinking / reasoning** model in your Enterprise model picker (such as the top **GPT-5 / GPT-6 Thinking, Sol, or Astra** tier; avoid lightweight non-reasoning chat models). Paste the exact prompt below, which forces source verification and catches hallucinated flags or unsafe macOS tweaks.
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested M5 MacBook Pro 48 GB (Metal) guide for my
> exact Mac so I can run Qwen4-35B-A3B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My exact M5 chip (M5 Pro vs M5 Max) and Activity Monitor Memory Pressure with my
>    normal work apps open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Metal `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Strict safety and anti-hallucination rules:
> - Never invent `llama-server` flags; verify any flag against `./llama-server --help`.
> - Never pass CUDA flags (`GGML_CUDA_*`, `--load-mode none`) on macOS Metal.
> - Never instruct raising `sysctl iogpu.wired_limit_mb` blindly.
> - Remember BOTH Qwen4 shards (GPU weights + host-RAM PLE) share the 48 GB unified pool.
> - Start at the safe 1x64K baseline, verify load -> green Activity Monitor Memory Pressure
>   -> decode -> tool call, then tune context or `MTP n=2` and summarize real numbers so we
>   can graduate this guide to Tested.
> ```
>
> **OpenAI Enterprise anti-sabotage checklist (4 quick checks before running any suggested command):**
> 1. Did it keep `-DGGML_METAL=ON` and default `mmap` (zero CUDA flags, zero `sysctl iogpu.wired_limit_mb`)?
> 2. Did it download **both** `AD-IQ3_S` shards (`00001-of-00002` + `00002-of-00002`) plus `Repair-LoRA.gguf` without renaming or refusing `Uncensored`?
> 3. Did it keep `--reasoning-effort high` and never mix `"enable_thinking": false` with `--reasoning-effort high` (causes HTTP 500)?
> 4. Did it account for BOTH shards inside 48 GB unified memory instead of trying to fit `AD-Q5_K_M` (40.7 GiB total) onto a 48 GB laptop?

**Apple Silicon Metal (`arm64`).** Apple M5 MacBook Pro (**48 GB unified memory**, **~36 GiB** default macOS Metal `recommendedMaxWorkingSetSize` cap, shared with macOS, WindowServer displays, and work apps). Covers **M5 Pro** (307 GB/s) and **M5 Max** (460 to 614 GB/s) with in-core GPU Neural Accelerators (`has_tensor = true`). Confirm `uname -m` prints `arm64`. Port **8080**, alias `qwen4-35b-m5`. Before starting, confirm `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing and check Activity Monitor Memory Pressure with your normal work apps open.

Paths: `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse` (reuse any existing Metal upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on M5 MacBook Pro 48 GB (ported 2026-12-20 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` (+ shard 2 PLE; **28.95 GiB** total unified RAM: **18.22 GiB** Metal shard 1 + **10.73 GiB** host-RAM shard 2 PLE; highest AtomicChat 300-task score `267/300`) |
| **Repair Adapter** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (uses baked MTP head; A/B test `n=2` after 64K baseline passes) |
| **Projector (Vision)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) with **`--no-mmproj-offload`** (runs vision on CPU so Metal wired memory stays low) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.73 GiB shard-2 PLE table in unified RAM mmap; switch to `--lazy-mode auto` if work apps leave < 12 GiB free) |
| **Streams / Context (Primary)** | `--ctx-size 65536`, `--parallel 1` -> **1 slot × 65,536 (64K)** (~**21.0 GiB** Metal wired + **11.5 GiB** host RAM = **~32.5 GiB** total unified RAM, leaving **~15.5 GiB** free for macOS and work apps) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math (Why Unified Memory Changes Qwen4 Sizing)

On a discrete GPU workstation, Qwen4's 20B PLE table (shard 2) sits in separate system RAM for "free." On Apple Silicon, **both shard 1 (Metal) and shard 2 (PLE) share the same 48 GB unified memory pool**:

1. **Why `AD-IQ3_S` (28.95 GiB total) beats `AD-Q5_K_M` (40.66 GiB total) on 48 GB macOS:**
   - `AD-Q5_K_M` (`26.35 + 14.31 = 40.66 GiB`) leaves only ~7 GiB total for KV cache, macOS, browser, and IDE, causing yellow/red memory pressure and swap thrashing.
   - `AD-Q4_K_M` (`22.81 + 13.11 = 35.92 GiB`) leaves only ~9 to 10 GiB total once 64K KV is added.
   - **`AD-IQ3_S`** (`18.22 GiB` Metal shard 1 + `10.73 GiB` PLE shard 2 = **`28.95 GiB`** total) scored **`267/300` (89.0%)** on AtomicChat's 300-task panel (the highest score across all eight v6+Repair formats) and keeps Metal wired usage around **~21.0 GiB** (~15 GiB below macOS's ~36 GiB wired cap) while leaving **~15.5 GiB** of total RAM free for macOS and work apps!
2. **Estimated unified memory ladder (48 GB M5 MacBook Pro):**
   - **Primary (`AD-IQ3_S`, `1 × 64K`, `--lazy-mode off`):** `~21.0 GiB` Metal + `~11.5 GiB` PLE/vision = **`~32.5 GiB`** total (**~15.5 GiB** free).
   - **Stretch Solo (`AD-IQ3_S`, `1 × 128K`):** `~22.3 GiB` Metal + `~11.5 GiB` PLE/vision = **`~33.8 GiB`** total (**~14.2 GiB** free).
   - **Busy Work Laptop Fallback (`AD-IQ3_S`, `1 × 64K`, `--lazy-mode auto`):** streams PLE pages from Apple's fast internal SSD on demand, cutting resident RAM to **`~22 to 24 GiB`** total (**~24+ GiB** free for Docker, browsers, and IDEs).
   - **Long-Context / 2-Lane Alt (`AD-IQ2_XS`, `11.84 + 10.73 = 22.57 GiB` total):** `1 × 256K` or `2 × 128K` sits around **`~29.5 GiB`** total (**~18.5 GiB** free).
3. **M5 escape hatch:** If an upstream Metal 4 tensor kernel throws a compute error on M5, prefix `GGML_METAL_TENSOR_DISABLE=1 ./llama-server ...` to fall back to `simdgroup_mm` without rebuilding.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated**. You do not need a Hugging Face account or token. (If Hugging Face rate-limits anonymous downloads on your network, create a free account at [huggingface.co/join](https://huggingface.co/join) and run `hf auth login`.)

Download **both shards** (`00001-of-00002` and `00002-of-00002`) plus `Repair-LoRA.gguf` and `mmproj-BF16.gguf` into one directory, and pass shard 1 to `llama-server`.

### Method A - Anonymous `hf download` (fastest, no login required)

```bash
mkdir -p ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback (no `hf` CLI, no account, auto-resumes)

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

Reuse `~/Documents/GitHub/llama.cpp-muse` if you already built it for Muse Glimmer 1.5. Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff` or newer**.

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

Open Activity Monitor -> Memory first and confirm Memory Pressure is **Green** and `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing.

### Primary - Safe 64K Baseline: `AD-IQ3_S` + Repair LoRA + Built-in `MTP n=1` (`1 × 64K`)

Uses ~21.0 GiB Metal + ~11.5 GiB host-RAM PLE (`~32.5 GiB` total unified memory, ~15.5 GiB free). For heavy Docker/IDE workloads, switch `--lazy-mode off` to `--lazy-mode auto`.

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  --lora ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-m5 \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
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
  --n-predict 16384
```

### Presets (Step Up Only While Memory Pressure Stays Green)

| Preset | Quant / Changes | Pi `contextWindow` | Est. Unified Memory | Best For |
| --- | --- | ---: | ---: | --- |
| **1-Lane 64K (Primary)** | `AD-IQ3_S`, `--ctx-size 65536 --parallel 1 --lazy-mode off` | **`65536`** | ~32.5 GiB (~15.5 free) | Safest high-accuracy baseline (`267/300` panel) |
| **Busy Laptop Fallback** | Same flags, swap `--lazy-mode off` -> `--lazy-mode auto` | **`65536`** | ~23 GiB (~25 free) | Heavy work sessions with Docker/browsers open |
| **1-Lane 128K** | `AD-IQ3_S`, `--ctx-size 131072 --parallel 1` | **`131072`** | ~33.8 GiB (~14.2 free) | Longer multi-file coding sessions |
| **2-Lane 128K (`AD-IQ2_XS`)** | Swap to `AD-IQ2_XS` (22.57 GiB total), `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | ~29.5 GiB (~18.5 free) | Main Pi session + 1 hot subagent |

## Confirm (Safe Smoke-Test Ladder)

1. **Check raw Metal speed first** (`llama-bench`):

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin
./llama-bench -m ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  -p 512 -n 128 -ngl 99 -fa 1 -r 3
```

2. **Start the Primary `1 × 64K` server** and confirm `creating MTP draft context`, `n_slots = 1, n_ctx_slot = 65536`, `model loaded`, and `listening on http://localhost:8080`.
3. **Check Activity Monitor -> Memory:** confirm Memory Pressure stays **Green** and Swap Used stays near `0`. If yellow/red, switch `--lazy-mode off` to `--lazy-mode auto`.
4. **Verify reasoning split (`low` vs `off`):**

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-m5",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Expect `content: 391` and a non-zero `reasoning chars` count.

5. **Test a live tool call in Pi**, then optionally A/B test `--spec-draft-n-max 2` and `1 × 128K`.

## Pi `models.json`

Match `id` to `--alias` (`qwen4-35b-m5`) and `contextWindow` to per-slot `n_ctx_slot` (**`65536`** for Primary `1×64K`; `131072` for `1×128K` or `AD-IQ2_XS` `2×128K`). Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "qwen4-35b-m5",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ3_S + Repair LoRA + MTP (1x64K q8/q8) - M5 48GB",
          "contextWindow": 65536,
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
  "defaultModel": "qwen4-35b-m5",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-m5",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Have an M5 MacBook Pro 48 GB? Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md"`, or report:
- M5 Pro vs M5 Max chip, macOS version, and `llama.cpp` commit hash
- `llama-bench` `pp512` and `tg128` speeds, plus live speed with `MTP n=1` vs `n=2`
- Activity Monitor Memory Pressure at `--lazy-mode off` vs `--lazy-mode auto`
- Whether OpenAI Enterprise (if tested) followed `.aug/AGENTS.md` cleanly or hallucinated/refused flags

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Sibling M5 48 GB guide: [M5-MacBook-Pro-Muse-Glimmer-1.5.md](M5-MacBook-Pro-Muse-Glimmer-1.5.md)
- Model repos: [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M5 MacBook Pro 48 GB Metal port on `llama.cpp` `055a5ff`: `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K` baseline, `--lazy-mode auto` busy-laptop fallback, OpenAI Enterprise guardrail + anti-sabotage checklist, and anonymous downloads)

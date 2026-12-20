# AMD Radeon RX 7900 XTX (24 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an AMD 7900 XTX (researched 2026-12-20 from live Blackwell `llama.cpp` `master` **`055a5ff`** measurements and verified AtomicChat v6 shard sizes and 300-task panel results). Uses the **Vulkan** backend (`-DGGML_VULKAN=ON`). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact Linux box)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested AMD 7900 XTX (Linux Vulkan) guide for my
> exact machine so I can use Qwen4-35B-A3B offline for real work. If you do not have
> terminal access, give me short read-only check commands and wait for my pasted output.
> Before giving download or build commands, ask me for:
> 1. My system RAM (`free -h`) and idle VRAM (`rocm-smi` / `amd-smi`) with my desktop open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Vulkan `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Keep strictly Vulkan (`-DGGML_VULKAN=ON`, zero CUDA or HIP flags). Start at the safe
> 1x64K baseline, verify load -> VRAM headroom -> decode -> tool call, then tune context
> or `MTP n=2` and summarize real numbers so we can graduate this guide to Tested.
> ```

**Linux + Vulkan (`RDNA 3`, `gfx1100`).** AMD Radeon RX 7900 XTX (**24 GiB GDDR6**, 960 GB/s, 355 W TDP). Keep **>= 3.0 GiB VRAM free** for the Linux desktop compositor, browser, and IDE. Port **8080**, alias `qwen4-35b-7900xtx`.

Paths: `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on AMD 7900 XTX Vulkan (ported 2026-12-20 from tested `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` (+ shard 2 PLE; **28.95 GiB** total: **18.22 GiB** GPU shard 1 + **10.73 GiB** host-RAM shard 2 PLE; `267/300` panel) |
| **Repair Adapter** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (A/B test `n=2` after baseline passes; omit if Vulkan MTP hits a driver issue) |
| **Projector (Vision)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.73 GiB shard-2 PLE table in host RAM; requires >= 20 GiB free system RAM; use `--lazy-mode auto` on 16 GB RAM PCs) |
| **Streams / Context (Primary)** | `--ctx-size 65536`, `--parallel 1` -> **1 slot × 65,536 (64K)** (~**20.9 GiB** est. VRAM, **~3.1 GiB** free) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_VULKAN=ON` |

## Memory Budget Math (24 GiB Linux Vulkan Desktop)

1. **Primary (`AD-IQ3_S`, `1 × 64K`, `--no-mmproj-offload`, `MTP n=1`):** `18.22 GiB` GPU weights + `~1.3 GiB` KV/MTP + `~1.3 GiB` Vulkan compute = **`~20.9 GiB` VRAM** (**`~3.1 GiB` free** for desktop).
2. **Busy Desktop Fallback (`1 × 32K` or `--n-cpu-moe 4`):** **`~19.5 GiB` VRAM** (**`~4.5 GiB` free**).
3. **2-Lane / Long-Context Alt (`AD-IQ2_XS`, 11.84 GiB GPU shard 1):** `2 × 128K` or `1 × 256K` fits in **`~19.1 GiB` VRAM** (**`~4.9 GiB` free**).
4. **Backend isolation:** Never mix CUDA or HIP flags into this Vulkan build.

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

Reuse `~/Documents/GitHub/llama.cpp-muse` if already built at upstream `master` **`055a5ff`+** with Vulkan:

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

## Server

Check idle VRAM (`rocm-smi --showmeminfo vram` or `amd-smi`) and system RAM (`free -h`) first.

### Primary - Safe 64K Baseline: `AD-IQ3_S` + Repair LoRA + `MTP n=1` (`1 × 64K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  --lora ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-7900xtx \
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

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `AD-IQ3_S`.
2. Start the Primary `1 × 64K` server and confirm `n_slots = 1, n_ctx_slot = 65536` and `listening on http://localhost:8080`.
3. Check VRAM via `rocm-smi --showmeminfo vram` (or `amd-smi`): verify >= 3.0 GiB remains free.
4. Verify reasoning split (`low` vs `off`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-7900xtx",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `MTP n=2` or `1 × 128K`.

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
          "id": "qwen4-35b-7900xtx",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ3_S + Repair LoRA + MTP (1x64K q8/q8) - RX 7900 XTX",
          "contextWindow": 65536,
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
  "defaultModel": "qwen4-35b-7900xtx",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-7900xtx",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md"`, or report your Mesa/Vulkan version, `llama-bench` speed, live `MTP` speed, VRAM used, and tool-call pass.

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Companion 7900 XTX guide: [7900-XTX-Muse-Glimmer-1.5.md](7900-XTX-Muse-Glimmer-1.5.md)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested AMD RX 7900 XTX Linux Vulkan port on `llama.cpp` `055a5ff`: `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K`, Grok/Gemini tuning box, and anonymous downloads)

# DGX Spark Founders Edition (128 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on a DGX Spark (researched 2026-12-20 from live RTX PRO 6000 and RTX PRO 5000 Blackwell measurements on upstream `llama.cpp` `master` **`055a5ff`** with `#33995`, plus verified `sm_121` UMA behavior). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact DGX Spark)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested DGX Spark guide for my exact machine so I can
> use Qwen4-35B-A3B offline for real work. If you do not have terminal access, give me short
> read-only check commands and wait for my pasted output. Before giving download or build
> commands, ask me for:
> 1. My current free unified memory (`free -h`) with my normal desktop open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local ARM64 `llama.cpp` checkout (`sm_121`, `055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 2x512K baseline (v6 Q8_0), verify load -> `free -h` headroom -> decode
> -> tool call, then A/B test `MTP n=2` solo or `1x1M` and summarize real numbers so we can
> graduate this guide to Tested.
> ```

**ARM64 + Blackwell CUDA UMA (`sm_121`).** NVIDIA DGX Spark Founders Edition: **GB10 Grace Blackwell Superchip** (20-core Grace ARMv9 CPU, Blackwell GPU with 5th-gen FP4 Tensor Cores, 140 W TDP, compute capability **12.1**), **128 GB unified LPDDR5X-8533** (**~119 GiB usable**, **273 GB/s**). Confirm `uname -m` prints `aarch64` and build natively on this Spark. Port **8080**, alias `qwen4-35b-spark`.

Paths: `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse` (reuse any ARM64 `sm_121` upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on DGX Spark (ported 2026-12-20 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf` (+ shard 2 PLE; **55.88 GiB** total unified RAM: 35.61 GiB main + 20.27 GiB PLE; faster 273 GB/s alt: `AD-Q5_K_M` **40.66 GiB** total) |
| **Repair Adapter** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (raise to `n=2` for `--parallel 1` solo; strong speedup on 273 GB/s) |
| **Projector (Vision)** | `~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) |
| **PLE Placement** | `--lazy-mode off` (keeps the 20.27 GiB PLE table resident in unified RAM mmap) |
| **Streams / Context (Primary)** | `--ctx-size 1048576`, `--parallel 2 --no-kv-unified` -> **2 private slots × 524,288 (512K)** (~**78.0 GiB** est. total unified RAM, **~41 GiB** free out of ~119 GiB usable; `1 × 1M` fits in ~**77.0 GiB**) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="121"` |

## Memory Budget Math (Why Both Shards Count on 128 GB UMA)

On DGX Spark, both shard 1 (main weights, 35.61 GiB in `Q8_0`) and shard 2 (20B PLE lookup table, 20.27 GiB in `Q8_0`) share the same ~119 GiB usable unified RAM pool. Calibrated from our live RTX PRO 6000 runs (~20.4 GiB per 1M QSA + MTP `q8_0/q8_0` KV):

1. **Primary (`Q8_0`, `2 × 512K`, Repair LoRA + MTP + BF16 vision):** `55.88 GiB` weights+PLE + `0.84 GiB` vision + `~20.4 GiB` 1M total KV + `~1.0 GiB` compute = **`~78.1 GiB`** (**`~41 GiB` free**).
2. **Solo Native 1M (`Q8_0`, `1 × 1M`, `MTP n=2`):** **`~77.0 GiB`** (**`~42 GiB` free**).
3. **4-Lane 512K Squad (`AD-Q5_K_M`, 40.66 GiB total):** `40.66 + 0.84 + ~40.8 + ~1.0` = **`~83.3 GiB`** (**`~36 GiB` free**; also faster per token on GB10's 273 GB/s bus).
4. **DGX Spark UMA rules:** Always pass `--fit off`, omit `--threads`, and check `free -h` for live memory usage.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
cd ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

curl -L -C - -o Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
curl -L -C - -o mmproj-Qwen4-35B-A3B-BF16.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf"
```

## Build

Reuse any existing ARM64 `sm_121` upstream `llama.cpp` `master` **`055a5ff`+** checkout on this Spark:

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

## Server

Check `free -h` and `ss -ltn | grep -E ':8080\b'` first.

### Primary - 2-Lane 512K: v6 `Q8_0` + Repair LoRA + Built-in `MTP n=1` (`2 × 512K`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
  --lora ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/Documents/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-spark \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 1048576 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --lazy-mode off \
  --parallel 2 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --n-predict 32768
```

### Presets

| Preset | Changes from Primary | Pi `contextWindow` | Est. Unified RAM | Best For |
| --- | --- | ---: | ---: | --- |
| **2-Lane 512K (Primary)** | As shown above | **`524288`** | ~78.1 GiB (~41 free) | Main Pi session + 1 hot subagent at full `Q8_0` |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 2` *(drop `--no-kv-unified`)* | **`1048576`** | ~77.0 GiB (~42 free) | Fastest solo full-1M interactive speed |
| **4-Lane 512K (`AD-Q5_K_M`)** | Swap `--model` to `AD-Q5_K_M`, `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | ~83.3 GiB (~36 free) | 4-lane squads with lower 273 GB/s weight read |

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q8_0`.
2. Start the Primary `2 × 512K` server and confirm `creating MTP draft context`, `n_slots = 2, n_ctx_slot = 524288`, and `listening on http://localhost:8080`.
3. Check `free -h`: confirm >= 35 GiB remains available and swap stays near `0`.
4. Verify reasoning split (`low` vs `off`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-spark",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `1 × 1M` (`MTP n=2`).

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
          "id": "qwen4-35b-spark",
          "name": "Qwen4-35B-A3B Uncensored v6 Q8_0 + Repair LoRA + MTP (2x512K q8/q8) - DGX Spark",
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
  "defaultModel": "qwen4-35b-spark",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-spark",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md"`, or report `llama-bench` speed, live `MTP n=1`/`n=2` speed, `free -h` usage, and tool-call pass.

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Companion DGX Spark guides: [DGX-Spark-NemoChonk-Nano.md](DGX-Spark-NemoChonk-Nano.md) · [DGX-Spark-Muse-Glimmer-1.5.md](DGX-Spark-Muse-Glimmer-1.5.md)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested DGX Spark GB10 `sm_121` port on `llama.cpp` `055a5ff`: v6 `Q8_0` + Repair LoRA + `MTP n=1` + BF16 vision @ `2×512K`, `1×1M` and `AD-Q5_K_M` alts, Grok/Gemini tuning box, and anonymous downloads)

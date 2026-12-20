# DGX Spark Founders Edition (128 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on a DGX Spark (researched 2026-12-20 from live RTX PRO 6000 Blackwell measurements on upstream `llama.cpp` `master` **`055a5ff`** / `b13499` with `#35153` and `draft-dflash2`, plus verified `sm_121` UMA behavior). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact DGX Spark)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested DGX Spark guide for my exact machine so I can
> use Muse Glimmer 1.5 30B offline for real work. If you do not have terminal access, give me
> short read-only check commands and wait for my pasted output. Before giving download or
> build commands, ask me for:
> 1. My current free unified memory (`free -h`) with my normal desktop open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local ARM64 `llama.cpp` checkout (`sm_121`, `055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 2x1M baseline with DFlash-2 Q8_0 (`n=7`), verify load -> `free -h`
> headroom -> decode -> tool call, then A/B test `n=15` solo or `4x1M` and summarize real
> numbers so we can graduate this guide to Tested.
> ```

**ARM64 + Blackwell CUDA UMA (`sm_121`).** NVIDIA DGX Spark Founders Edition: **GB10 Grace Blackwell Superchip** (20-core Grace ARMv9 CPU, Blackwell GPU with 5th-gen FP4 Tensor Cores, 140 W TDP, compute capability **12.1**), **128 GB unified LPDDR5X-8533** (**~119 GiB usable**, **273 GB/s**). Confirm `uname -m` prints `aarch64` and build natively on this Spark. Port **8080**, alias `muse-glimmer-1.5-spark`.

Paths: `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-nemochonk` (or `~/Documents/GitHub/llama.cpp-muse`; reuse any ARM64 `sm_121` upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on DGX Spark (ported 2026-12-20 from tested Blackwell `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf` (**27.58 GiB**; faster 273 GB/s alt: `Q6_K` **21.30 GiB**) |
| **Drafter (DFlash-2)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (**2.76 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; huge speedup on GB10's compute-rich 273 GB/s bus) |
| **Projector (Vision/Video)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**, `--image-max-tokens 4096`) |
| **Streams / Context (Primary)** | `--ctx-size 2097152`, `--parallel 2 --no-kv-unified` -> **2 private slots × 1,048,576 (1M)** (~**52.0 GiB** est. unified RAM, **~67 GiB** free out of ~119 GiB usable; `4 × 1M` fits in ~**68.0 GiB**, **~51 GiB** free) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="121"` |

## Memory Budget Math (Why DFlash-2 Shines on DGX Spark)

1. **DFlash-2 multiplies GB10's 273 GB/s bus:** A dense 30B `Q8_0` model reads ~27.6 GiB per unassisted token (~9 to 10 t/s raw at 273 GB/s). Verifying 7 to 15 DFlash-2 draft tokens in one batched forward pass reads the 27.6 GiB weights **once** instead of 8 to 16 times, delivering textbook ~2.5 to 3.4x speedups on GB10. For even faster raw bandwidth, swap `Q8_0` (27.58 GiB) to `Q6_K` (21.30 GiB, ~23% fewer bytes per token with nearly identical Top-1 `95.723%`).
2. **Massive unified-memory headroom:**
   - **Primary (`Q8_0` + DFlash-2 `Q8_0` + BF16 vision, `2 × 1M`):** **`~52.0 GiB`** (**`~67 GiB` free**).
   - **4-Lane Squad (`4 × 1M`):** **`~68.0 GiB`** (**`~51 GiB` free**; calibrated directly from our live `69,588 MiB` RTX PRO 6000 run).
   - **1-Lane Solo (`1 × 1M`, `n=15`):** **`~44.0 GiB`** (**`~75 GiB` free**).
3. **DGX Spark UMA rules:** Always pass `--fit off`, omit `--threads` (auto-detects 20 Grace cores), and monitor memory with `free -h` (`nvidia-smi` reports `Memory-Usage: Not Supported` on GB10 UMA).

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

Reuse any existing ARM64 `sm_121` upstream `llama.cpp` `master` **`055a5ff`+** checkout on this Spark (never copy x86_64 or `sm_120` binaries):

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

### Primary - 2-Lane Native 1M: `Q8_0` + `DFlash-2 Q8_0` (`n=7`) + BF16 Vision (`2 × 1M`)

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  --model-draft ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --mmproj ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-spark \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 2097152 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 2 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --n-predict 32768
```

### Presets

| Preset | Changes from Primary | Pi `contextWindow` | Est. Unified RAM | Best For |
| --- | --- | ---: | ---: | --- |
| **2-Lane Native 1M (Primary)** | As shown above | **`1048576`** | ~52.0 GiB (~67 free) | Main Pi session + 1 hot subagent |
| **1-Lane Native 1M Solo (`n=15`)** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 15` *(drop `--no-kv-unified`)* | **`1048576`** | ~44.0 GiB (~75 free) | Peak solo decode speed on GB10 |
| **4-Lane Native 1M Squad** | `--ctx-size 4194304 --parallel 4 --no-kv-unified` | **`1048576`** | ~68.0 GiB (~51 free) | Keeping 4 full-1M slots warm |
| **Speed Alt (`Q6_K`)** | Swap `--model` to `Q6_K` (21.30 GiB) | **`1048576`** | ~46.0 GiB (`2×1M`) | ~23% less weight bandwidth on 273 GB/s |

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q8_0`.
2. Start the Primary `2 × 1M` server and confirm `n_slots = 2, n_ctx_slot = 1048576` and `listening on http://localhost:8080`.
3. Check `free -h`: confirm >= 50 GiB remains available and swap stays near `0`.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-spark",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi, then A/B test `--spec-draft-n-max 15` solo or `4 × 1M`.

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
          "id": "muse-glimmer-1.5-spark",
          "name": "Muse Glimmer 1.5 30B Uncensored Q8_0 + DFlash-2 (2x1M q8/q8) - DGX Spark",
          "contextWindow": 1048576,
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
  "defaultModel": "muse-glimmer-1.5-spark",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-spark",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md"`, or report `llama-bench` speed, live `DFlash-2` `n=7` vs `n=15` speed, `free -h` usage, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Companion DGX Spark guides: [DGX-Spark-NemoChonk-Nano.md](DGX-Spark-NemoChonk-Nano.md) · [DGX-Spark-Qwen4-35B-A3B.md](DGX-Spark-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested DGX Spark GB10 `sm_121` port on `llama.cpp` `055a5ff`: `Q8_0` + `DFlash-2 Q8_0` + BF16 vision @ `2×1M`, `4×1M` and `Q6_K` alts, Grok/Gemini tuning box, and anonymous downloads)

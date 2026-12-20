# DGX Spark Founders Edition (128 GB) - NemoChonk Nano 95B-A7B Uncensored

> ⚠️ **Not yet tested** on a DGX Spark (researched 2026-12-19 from live RTX PRO 6000 Blackwell measurements on upstream `llama.cpp` `master` **`055a5ff`**, includes `#35028`, `#35052`, `#35070`, and `#35206`, plus verified `sm_121` UMA behavior in upstream source). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact DGX Spark)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md
>
> Help me set up, test, and tune this untested DGX Spark guide for my exact machine so I can
> use NemoChonk Nano 95B-A7B offline for real work. If you do not have terminal access, give
> me short read-only check commands and wait for my pasted output. Before giving download or
> build commands, ask me for:
> 1. My current free unified memory (`free -h`) with my normal desktop and browser open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local ARM64 `llama.cpp` checkout (`sm_121`) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI,
>    and whether I want AtomicChat Uncensored MXFP4_MOE or standard ggml-org MXFP4 + MTP.
>
> Start at the safe 2x1M (or 1x1M) baseline, verify load -> `free -h` memory headroom ->
> first decode -> tool call, then tune context or optional MTP to my exact Spark and
> summarize my real numbers so I can help graduate this guide to Tested.
> ```

**ARM64 + Blackwell CUDA UMA (`sm_121`).** NVIDIA DGX Spark Founders Edition: **GB10 Grace Blackwell Superchip** (20-core Grace ARMv9 CPU, Blackwell GPU with 5th-gen FP4 Tensor Cores, 140 W SoC TDP, compute capability **12.1**), **128 GB unified LPDDR5X-8533** (**~119 GiB usable** after DGX OS, **273 GB/s**). Confirm `uname -m` prints `aarch64` and build natively on this Spark. Port **8080**, alias `nemochonk-nano-spark`. Before starting, confirm `ss -ltn | grep -E ':8080\b'` returns nothing and check `free -h` with your normal desktop apps open.

Paths: `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-nemochonk` (reuse any existing `sm_121` upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on DGX Spark (ported 2026-12-19 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf` (+ shard 2; 53.38 GB decimal, **49.71 GiB** native `MXFP4` MoE) |
| **Projector (Vision)** | `~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3.38 GB decimal, **3.14 GiB** Pixtral BF16) |
| **Speculation (MTP)** | None on AtomicChat Uncensored builds. Optional speed alt for GB10's 273 GB/s bus: standard `ggml-org` `MXFP4` (49.72 GiB) + `mtp-MXFP4` sidecar (3.29 GiB) with `--spec-type draft-mtp` |
| **Streams / Context (Primary)** | `--ctx-size 2097152`, `--parallel 2 --no-kv-unified` -> **2 private slots × 1,048,576 (1M)** (~**68.4 GiB** est. unified RAM, **~50 GiB** free out of ~119 GiB usable; see [Presets](#presets-and-bandwidth-tradeoffs) for `1×1M`, `4×1M`, and `4×512K`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`); optional `f16` / `f16` on solo `1×1M` (~66.7 GiB est.) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Mistral 5 Nano defaults: temp **1.0**, top_p **1.0**, min_p **0.005** |
| **Thinking** | `--jinja --chat-template-file ~/Documents/GitHub/llama.cpp-nemochonk/models/templates/mistralai-NemoChonk.jinja --reasoning-effort high`. Valid values: **`low`**, **`high`**, **`max`** only |
| **Binary** | `~/Documents/GitHub/llama.cpp-nemochonk/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="121"` |

## Memory Budget Math (Why DGX Spark Fits Native `MXFP4_MOE` Cleanly)

Calibrated directly from our live `llama.cpp` `055a5ff` runs on RTX PRO 6000 Blackwell (`sm_120`), where `MXFP4_MOE` + BF16 vision + `q8_0/q8_0` KV cost **62.0 GiB** at `1×1M`, **68.4 GiB** at `2×1M`, and **81.1 GiB** at `4×1M` (**~6.8 GiB per extra 1M KV slot**):

1. **Full native quality with massive OS/desktop headroom:**
   - **Primary (`2 × 1M`, `q8_0` KV, BF16 vision):** `49.71 GiB` weights + `3.14 GiB` projector + `~13.6 GiB` KV + `~2.0 GiB` compute/recurrent state = **`~68.4 GiB`** (**`~50 GiB` free** out of ~119 GiB usable unified RAM for DGX OS, desktop compositor, browser, compilers, and Pi).
   - **4-Lane Squad (`4 × 1M`, `q8_0` KV):** **`~81.1 GiB`** (**`~38 GiB` free**).
   - **Solo Full-Precision KV (`1 × 1M`, `f16` KV):** **`~66.7 GiB`** (**`~52 GiB` free**).
2. **Why `2 × 1M` is Primary instead of `4 × 1M` or `8 × 512K`:**
   - GB10's unified bus is **273 GB/s** (~6.6x narrower than RTX PRO 6000's 1,792 GB/s). Because NemoChonk activates 6.7B parameters per token (native `MXFP4` plus `Q8_0` dense layers), expect roughly **~20 to 30 t/s solo** on GB10.
   - Pinning `--parallel 2 --no-kv-unified` keeps your main Pi session's 1M KV cache warm while running a background subagent without splitting 273 GB/s across 4 to 8 simultaneous decode streams.
3. **Optional MTP speed boost for GB10:**
   - AtomicChat's uncensored weights do not include an MTP head. If you prefer faster decode on GB10's 273 GB/s bus over uncensored editing, test the official non-uncensored `ggml-org` `MXFP4` + `mtp-MXFP4` sidecar (`--model-draft ... --spec-type draft-mtp`), which verifies multiple tokens per weight read.
4. **DGX Spark Linux UMA specifics:**
   - Always pass **`--fit off`**: `cudaMemGetInfo()` on GB10 UMA can misreport free memory, and `nvidia-smi` prints `Memory-Usage: Not Supported`. Check **`free -h`** for real unified RAM usage.
   - Omit `--threads` so `llama-server` auto-detects GB10's 20 Grace ARMv9 cores.
   - Optional `--load-mode dio` (Direct I/O) skips keeping a reclaimable ~50 GiB Linux page-cache copy in unified RAM.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)) is **public and ungated**. You do not need a Hugging Face account or token to download these files. (If Hugging Face rate-limits anonymous downloads on your network, create a free account at [huggingface.co/join](https://huggingface.co/join) and run `hf auth login`.)

Download **both shards** (`00001-of-00002` and `00002-of-00002`) into the same subdirectory and pass shard 1 to `llama-server`.

### Method A - Anonymous `hf download` (fastest, no login required)

Install the `hf` CLI once if needed (`curl -LsSf https://hf.co/cli/install.sh | bash -s`), then run without logging in:

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF

hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --local-dir ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" \
  --include "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --include "LICENSE.md"
```

### Method B - Zero-install `curl` fallback (no `hf` CLI, no account, auto-resumes)

```bash
mkdir -p ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE
curl -L -C - -o NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf"
curl -L -C - -o NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf"

cd ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF
curl -L -C - -o mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
```

## Build

Clone and build [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` (**`055a5ff` or newer**) directly on this ARM64 DGX Spark (`#35028`, `#35052`, `#35070`, and `#35206` NemoChonk support). Do **not** copy x86_64 or `sm_120` binaries, and do not use `llama-cpp-turboquant` or `llama.cpp-prism`. See [local-setup.md](../local-setup.md#1-prerequisites) for system prerequisites.

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-nemochonk
cd llama.cpp-nemochonk
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

CMake rewrites `"121"` to **`121a`** (confirm `Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a` in the configure log). Compiling for `121` enables GB10-specific CUDA MoE and decode kernels.

## Server

Check `free -h` and confirm `ss -ltn | grep -E ':8080\b'` returns nothing before launching.

### Primary - 2-Lane Native 1M: `MXFP4_MOE` + BF16 Vision (`2 × 1M`)

Allocates **2 private 1,048,576-token slots** (~**68.4 GiB** estimated unified RAM, leaving **~50 GiB** free for DGX OS, desktop, and Pi):

```bash
cd ~/Documents/GitHub/llama.cpp-nemochonk/build/bin

./llama-server \
  --model ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  --mmproj ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --alias nemochonk-nano-spark \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 2097152 \
  --fit off \
  --n-gpu-layers all \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --parallel 2 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --chat-template-file ~/Documents/GitHub/llama.cpp-nemochonk/models/templates/mistralai-NemoChonk.jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --n-predict 32768
```

### Presets and Bandwidth Tradeoffs

Swap only `--ctx-size`, `--parallel`, and optional KV cache flags, then match Pi `models.json` `"contextWindow"` to per-slot `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` / KV with | Pi `contextWindow` | Est. Unified RAM | Best For |
| --- | --- | ---: | ---: | --- |
| **2-Lane Native 1M (Primary)** | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **`1048576`** | ~68.4 GiB (~50 GiB free) | Main Pi session + 1 hot subagent without starving 273 GB/s bus |
| **1-Lane Native 1M Solo (`f16` KV)** | `--ctx-size 1048576 --parallel 1 --cache-type-k f16 --cache-type-v f16` *(drop `--no-kv-unified`)* | **`1048576`** | ~66.7 GiB (~52 GiB free) | Single interactive session with unquantized `f16` KV |
| **1-Lane Native 1M Solo (`q8_0` KV)** | `--ctx-size 1048576 --parallel 1` *(drop `--no-kv-unified`)* | **`1048576`** | ~62.0 GiB (~57 GiB free) | Lean solo session leaving maximum RAM for local Docker/compilers |
| **4-Lane Native 1M Squad** | `--ctx-size 4194304 --parallel 4 --no-kv-unified` | **`1048576`** | ~81.1 GiB (~38 GiB free) | Keeping 4 full-1M slots warm (slower when all 4 decode at once) |
| **4-Lane 512K Squad** | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | ~67.5 GiB (~51 GiB free) | 4 warm slots with ~51 GiB free |

### Flag Reference

| Flag | Why |
| --- | --- |
| `--fit off` | Required on GB10 UMA because `cudaMemGetInfo()` can misreport available unified memory |
| `--mmproj ...-BF16.gguf` | Pixtral BF16 vision projector (3.14 GiB); omit for text-only to save ~3.2 GiB |
| `--ctx-size 2097152 --parallel 2 --no-kv-unified` | Creates 2 private 1M slots (`n_ctx_slot = 1048576`) without cross-slot KV eviction |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | Compact ~6.8 GiB per 1M tokens across NemoChonk's sparse indexed MQA layers |
| `--jinja --chat-template-file .../mistralai-NemoChonk.jinja` | Separates `reasoning_content` cleanly from `content` and parses `[TOOL_CALLS]` |
| `--reasoning-effort high` | Default balanced reasoning level. Valid values are strictly **`low`**, **`high`**, and **`max`** (`medium`, `xhigh`, and `off` raise an error) |
| `--temp 1.0 --top-p 1.0 --min-p 0.005` | Official Mistral 5 Nano Preview sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 32768` | Thinking tokens count against the output cap; prevents mid-thought truncation |

## Confirm (Safe Smoke-Test Ladder)

Run these steps in order before using Pi or raising concurrency:

1. **Check raw GPU speed first** (`llama-bench`):

```bash
cd ~/Documents/GitHub/llama.cpp-nemochonk/build/bin
./llama-bench -m ~/Documents/AIML/models/NemoChonk-Nano-95B-A7B-Uncensored-GGUF/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  -p 512 -n 128 -ngl 99 -fa 1 -r 3
```

2. **Start the Primary `2 × 1M` server** and look for `n_slots = 2, n_ctx_slot = 1048576, kv_unified = 'false'`, `model loaded`, and `listening on http://localhost:8080`.
3. **Verify unified memory headroom** with `free -h`: confirm at least ~35 to 50 GiB remains available and swap usage stays near `0`.
4. **Verify reasoning split and decode:**

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-spark",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 37 * 43? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Expect `content: 1591` and a non-zero `reasoning chars` count.

5. **Run a live tool call in Pi** (for example `ls` on a local directory) before scaling to `4 × 1M`.

## Pi `models.json`

Match `id` to `--alias` (`nemochonk-nano-spark`) and match `contextWindow` to per-slot `n_ctx_slot` (**`1048576`** for `2×1M`, `1×1M`, or `4×1M`; `524288` for `4×512K`). Never set `contextWindow` to the combined `--ctx-size` total. Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "nemochonk-nano-spark",
          "name": "NemoChonk Nano 95B-A7B Uncensored MXFP4_MOE (2x1M q8/q8) - DGX Spark",
          "contextWindow": 1048576,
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
  "defaultModel": "nemochonk-nano-spark",
  "subagents": {
    "defaultModel": "llama-cpp/nemochonk-nano-spark",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Have a DGX Spark? Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md"`, or open an issue/PR reporting:
- DGX OS / CUDA version and `llama.cpp` commit hash
- `llama-bench` `pp512` and `tg128` speeds
- `free -h` memory usage at `2×1M` (and optional `4×1M` / `1×1M` `f16` KV)
- Whether tool calls, `reasoning_effort` (`low`/`high`/`max`), and BF16 vision passed

## See Also

- Tested Blackwell reference: [Dual-RTX6000-NemoChonk-Nano.md](../Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md)
- Model repos: [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) · [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)
- Pi harness rules: [agentic-harnesses.md - NemoChonk Nano 95B-A7B](../agentic-harnesses.md#nemochonk-nano-95b-a7b--pi-coding-agent)

**Last Updated:** 2026-12-19 (⚠️ Untested DGX Spark GB10 `sm_121` port from tested Blackwell `055a5ff` runs: `MXFP4_MOE` + BF16 vision @ `2×1M` primary, `1×1M` `f16` KV and `4×1M` presets, Grok/Gemini tuning box, and anonymous no-HF-account downloads)

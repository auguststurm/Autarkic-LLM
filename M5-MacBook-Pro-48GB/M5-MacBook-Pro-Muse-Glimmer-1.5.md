# M5 MacBook Pro (48 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on an M5 MacBook Pro (researched 2026-12-20 from live `llama.cpp` `master` **`055a5ff`** Blackwell measurements, verified Metal support in `055a5ff`, and M5 Neural Accelerator Metal 4 Tensor API findings). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching Activity Monitor Memory Pressure before raising context or enabling DFlash-2.

> 🤖 **Tune This Guide with Grok or Gemini (or OpenAI Enterprise on a Work Laptop)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees. Prefer **Grok** or **Gemini** web chat or local coding agent (do **not** use Anthropic/Claude; see [README](../README.md)).
>
> **Locked to OpenAI Enterprise on a work laptop?** Pick the highest-tier **Thinking / reasoning** model in your Enterprise model picker (such as the top **GPT-5 / GPT-6 Thinking, Sol, or Astra** tier; avoid lightweight non-reasoning chat models). Paste the exact prompt below, which forces source verification and catches hallucinated flags or unsafe macOS tweaks.
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested M5 MacBook Pro 48 GB (Metal) guide for my
> exact Mac so I can run Muse Glimmer 1.5 30B offline for real work. If you do not have
> terminal access, give me short read-only check commands and wait for my pasted output.
> Before giving download or build commands, ask me for:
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
> - Start at the safe 1x256K baseline without DFlash-2, verify load -> green Activity
>   Monitor Memory Pressure -> decode -> tool call, then A/B test DFlash-2 and summarize
>   real numbers so we can graduate this guide to Tested.
> ```
>
> **OpenAI Enterprise anti-sabotage checklist (4 quick checks before running any suggested command):**
> 1. Did it keep `-DGGML_METAL=ON` and default `mmap` (zero CUDA flags, zero `sysctl iogpu.wired_limit_mb`)?
> 2. Did it keep the exact verified filenames from this guide without renaming or refusing `Uncensored`?
> 3. Did it keep `--jinja --reasoning-effort high` (never `--reasoning off`, which is a no-op on Muse 1.5, and never `--chat-template-file`)?
> 4. Did it verify commands with `--help` / `Activity Monitor` instead of guessing context sizes above ~36 GiB wired memory?

**Apple Silicon Metal (`arm64`).** Apple M5 MacBook Pro (**48 GB unified memory**, **~36 GiB** default macOS Metal `recommendedMaxWorkingSetSize` cap, shared with macOS, WindowServer displays, and work apps). Covers **M5 Pro** (307 GB/s) and **M5 Max** (460 to 614 GB/s) with in-core GPU Neural Accelerators (`has_tensor = true` Metal 4 Tensor API enabled by default in `ggml-metal`). Confirm `uname -m` prints `arm64`. Port **8080**, alias `muse-glimmer-1.5-m5`. Before starting, confirm `lsof -nP -iTCP:8080 -sTCP:LISTEN` returns nothing and check Activity Monitor Memory Pressure with your normal work apps open.

Paths: `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse` (reuse any existing Metal upstream `master` >= `055a5ff` tree).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on M5 MacBook Pro 48 GB (ported 2026-12-20 from tested Blackwell `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf` (**21.30 GiB**, Top-1 `95.723%` vs. BF16; lighter/faster alt: `Q5_K_M` **18.45 GiB**) |
| **Projector (Vision/Video)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**, `--image-max-tokens 4096`; omit for text-only to save ~3.6 GiB) |
| **Drafter (Optional DFlash-2)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (**2.76 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; A/B test after clean baseline load; strong candidate on M5 Neural Accelerators) |
| **Streams / Context (Primary)** | `--ctx-size 262144`, `--parallel 1` -> **1 slot × 262,144 (256K)** (~**28.0 GiB** est. without DFlash-2, ~**30.8 GiB** with DFlash-2; safely below macOS's ~36 GiB wired cap, leaving **~17 to 20 GiB** free for macOS and work apps) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_METAL=ON`, default `mmap` |

## Memory Budget Math and M5 Metal Notes

Calibrated directly from our live `llama.cpp` `b13499`/`055a5ff` runs (where Muse 1.5's 39 SWA-2048 + 13 global 2-KV-head layers cost only **~8.0 GiB per 1M `q8_0/q8_0` KV tokens**, or **~2.0 GiB per 256K**):

1. **Why `Q6_K` (21.30 GiB) beats `Q8_0` (27.58 GiB) on a 48 GB laptop:**
   - `Q8_0` (27.58 GiB) + BF16 vision (3.59 GiB) + `DFlash-2` (2.76 GiB) + `256K` KV (~2.0 GiB) + compute (~1.5 GiB) reaches **~37.4 GiB**, crossing macOS's ~36 GiB default wired limit and risking yellow/red memory pressure or display artifacts on a work laptop.
   - **`Q6_K`** (**21.30 GiB**) matches `Q8_0` within `0.006%` Top-1 agreement (`95.723%` vs. `95.729%`), runs faster on M5 Pro's 307 GB/s bus, and saves **6.28 GiB**:
     - **Primary (`Q6_K` + BF16 vision, `1 × 256K`, no DFlash-2):** `21.30 + 3.59 + ~2.0 + ~1.2` = **`~28.1 GiB`** (**~8 GiB** under wired cap, **~20 GiB** free on 48 GB).
     - **With DFlash-2 `Q8_0` (`n=7`):** **`~30.9 GiB`** (**~5 GiB** under wired cap, **~17 GiB** free).
     - **`Q5_K_M` alt (`18.45 GiB`) + DFlash-2 + BF16 vision at `1 × 512K` or `2 × 256K`:** **`~30.1 GiB`** (**~6 GiB** under wired cap).
2. **M5 Neural Accelerators and escape hatch:**
   - M5 enables Metal 4 Tensor API (`has_tensor = true`) by default, giving strong prefill and making **DFlash-2** (`--spec-type draft-dflash2 --spec-draft-n-max 7`) worth A/B testing after your baseline load is green.
   - If an upstream Metal 4 tensor kernel throws a compute error on M5, prefix `GGML_METAL_TENSOR_DISABLE=1 ./llama-server ...` to fall back cleanly to `simdgroup_mm` without rebuilding.
3. **Metal hygiene:** Keep default `mmap`. Never pass CUDA flags (`--load-mode none`, `GGML_CUDA_*`) and never raise `sysctl iogpu.wired_limit_mb` blindly.

## Weights (No Hugging Face Account Needed)

Both repositories ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) and [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)) are **public and ungated**. You do not need a Hugging Face account or token. (If Hugging Face rate-limits anonymous downloads on your network, create a free account at [huggingface.co/join](https://huggingface.co/join) and run `hf auth login`.)

### Method A - Anonymous `hf download` (fastest, no login required)

Install `hf` once if needed (`curl -LsSf https://hf.co/cli/install.sh | bash -s`), then run without logging in:

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# Primary: AtomicChat baked uncensored Q6_K (21.30 GiB) + BF16 vision projector (3.59 GiB)
hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# Optional: DFlash-2 Q8_0 speculative drafter (2.76 GiB) for A/B speed testing on M5
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback (no `hf` CLI, no account, auto-resumes)

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf"
curl -L -C - -o mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"

# Optional DFlash-2 Q8_0 drafter:
curl -L -C - -o dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  "https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
```

## Build

Clone and build [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` (**`055a5ff` or newer**) natively on macOS (`#35153` Muse 1.5 vision/video + `draft-dflash2`). Do not use `llama-cpp-turboquant`. Video input also requires `ffmpeg` and `ffprobe` (`brew install ffmpeg`). See [local-setup.md](../local-setup.md#1-prerequisites) for Xcode CLT and CMake prerequisites.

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

### Primary - Safe Work-Laptop Baseline: `Q6_K` + BF16 Vision (`1 × 256K`)

Allocates **1 private 262,144-token slot** (~**28.1 GiB** estimated unified memory, ~8 GiB under macOS's ~36 GiB wired cap). Add `--model-draft ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7` after baseline verification (~30.9 GiB est.).

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  --mmproj ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-m5 \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 262144 \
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

### Presets (Step Up Only While Memory Pressure Stays Green)

| Preset | Quant / Changes | Pi `contextWindow` | Est. Unified Memory | Best For |
| --- | --- | ---: | ---: | --- |
| **1-Lane 256K (Primary)** | `Q6_K` + BF16 vision, `--ctx-size 262144 --parallel 1` | **`262144`** | ~28.1 GiB | Safest daily work-laptop baseline |
| **1-Lane 256K + DFlash-2** | Add `--model-draft ...Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7` | **`262144`** | ~30.9 GiB | Higher decode speed on M5 Neural Accelerators |
| **2-Lane 256K (`Q5_K_M`)** | Swap to `Q5_K_M` (18.45 GiB), `--ctx-size 524288 --parallel 2 --no-kv-unified` | **`262144`** | ~27.3 GiB (~30.1 with DFlash-2) | Main Pi session + 1 hot subagent |
| **1-Lane 512K (`Q6_K`)** | `--ctx-size 524288 --parallel 1` | **`524288`** | ~30.1 GiB (~32.9 with DFlash-2) | Deeper codebases and screenplays |
| **1-Lane 1M Text-Only (`Q6_K`)** | Drop `--mmproj`, `--ctx-size 1048576 --parallel 1` | **`1048576`** | ~30.5 GiB | Full 1M context without vision |

## Confirm (Safe Smoke-Test Ladder)

1. **Check raw Metal speed first** (`llama-bench`):

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin
./llama-bench -m ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf \
  -p 512 -n 128 -ngl 99 -fa 1 -r 3
```

2. **Start the Primary `1 × 256K` server** and confirm `n_slots = 1, n_ctx_slot = 262144`, `model loaded`, and `listening on http://localhost:8080`.
3. **Check Activity Monitor -> Memory:** confirm Memory Pressure stays **Green**, Swap Used stays near `0`, and displays stay clean.
4. **Verify reasoning split (`low` vs `high`):**

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-m5",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Expect `content: 391` and a non-zero `reasoning chars` count.

5. **Test a live tool call in Pi**, then A/B test adding `--model-draft ...dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7`.

## Pi `models.json`

Match `id` to `--alias` (`muse-glimmer-1.5-m5`) and `contextWindow` to per-slot `n_ctx_slot` (**`262144`** for Primary `1×256K` or `2×256K`; `524288` for `1×512K`; `1048576` for `1×1M`). Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "muse-glimmer-1.5-m5",
          "name": "Muse Glimmer 1.5 30B Uncensored Q6_K (1x256K q8/q8) - M5 MacBook Pro 48GB",
          "contextWindow": 262144,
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
  "defaultModel": "muse-glimmer-1.5-m5",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-m5",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Have an M5 MacBook Pro 48 GB? Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md"`, or report:
- M5 Pro vs M5 Max chip, macOS version, and `llama.cpp` commit hash
- `llama-bench` `pp512` and `tg128` speeds, plus live speed with and without DFlash-2 (`n=7`)
- Activity Monitor Memory Pressure and `llama-server` memory usage at `1×256K`
- Whether OpenAI Enterprise (if tested) followed `.aug/AGENTS.md` cleanly or hallucinated/refused flags

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Sibling M5 48 GB guide: [M5-MacBook-Pro-Qwen4-35B-A3B.md](M5-MacBook-Pro-Qwen4-35B-A3B.md)
- Model repos: [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) · [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) · [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested M5 MacBook Pro 48 GB Metal port on `llama.cpp` `055a5ff`: `Q6_K` + BF16 vision @ `1×256K` baseline, optional DFlash-2 `Q8_0`, M5 escape hatch, OpenAI Enterprise guardrail + anti-sabotage checklist, and anonymous downloads)

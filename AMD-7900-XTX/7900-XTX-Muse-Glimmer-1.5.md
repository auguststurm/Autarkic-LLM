# AMD Radeon RX 7900 XTX (24 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on an AMD 7900 XTX (researched 2026-12-20 from live Blackwell `llama.cpp` `master` **`055a5ff`** measurements and verified AtomicChat GGUF sizes). Uses the **Vulkan** backend (`-DGGML_VULKAN=ON`), matching the tested 7900 XTX guides in this directory. Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact Linux box)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested AMD 7900 XTX (Linux Vulkan) guide for my
> exact machine so I can use Muse Glimmer 1.5 30B offline for real work. If you do not have
> terminal access, give me short read-only check commands and wait for my pasted output.
> Before giving download or build commands, ask me for:
> 1. My idle VRAM (`rocm-smi` or `vulkaninfo` / `radeontop`) with my normal desktop open.
> 2. My free disk space (`df -h`) and preferred directory for models and engine builds.
> 3. Whether I already have a local Vulkan `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Keep strictly Vulkan (`-DGGML_VULKAN=ON`, zero CUDA or HIP flags). Start at the safe
> 1x128K baseline without DFlash-2, verify load -> VRAM headroom -> decode -> tool call,
> then A/B test DFlash-2 Q4_0 and summarize real numbers so we can graduate this guide.
> ```

**Linux + Vulkan (`RDNA 3`, `gfx1100`).** AMD Radeon RX 7900 XTX (**24 GiB GDDR6**, 960 GB/s, 355 W TDP). Because this single GPU typically drives the Linux desktop compositor, browser, and IDE, keep **>= 3.5 GiB VRAM free**. Port **8080**, alias `muse-glimmer-1.5-7900xtx`.

Paths: `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/Documents/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on AMD 7900 XTX Vulkan (ported 2026-12-20 from tested `055a5ff` runs) |
| **Weights (Primary)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` (**15.77 GiB**; lighter alt: `IQ4_XS` **14.17 GiB**) |
| **Drafter (Optional DFlash-2)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (**1.47 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; A/B test on Vulkan after baseline passes) |
| **Projector (Vision/Video)** | `~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM; protects 24 GiB desktop headroom) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 1` -> **1 slot × 131,072 (128K)** (~**18.0 GiB** est. without DFlash-2, ~**19.5 GiB** with `DFlash-2 Q4_0`; **~4.5 to 6.0 GiB free**) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/Documents/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `-DGGML_VULKAN=ON` |

## Memory Budget Math (24 GiB Linux Vulkan Desktop)

1. **Primary (`Q4_K_M` + `--no-mmproj-offload`, `1 × 128K`):** `15.77 GiB` weights + `~1.0 GiB` KV + `~1.2 GiB` Vulkan compute = **`~18.0 GiB` VRAM** (**`~6.0 GiB` free** for Linux desktop). Adding optional `DFlash-2 Q4_0` (`1.47 GiB`) lands at **`~19.5 GiB`** (**`~4.5 GiB` free**).
2. **Stretch Solo (`1 × 256K`):** **`~19.0 GiB`** without DFlash-2 (**`~20.5 GiB`** with DFlash-2).
3. **Backend isolation:** Never mix CUDA or HIP flags into this Vulkan build. Verify Vulkan FlashAttention and `draft-dflash2` on your Mesa/RADV driver during the smoke test; if `DFlash-2` hits a Vulkan op issue, omit `--model-draft` and `--spec-*`.

## Weights (No Hugging Face Account Needed)

Both repositories ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) and [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)) are **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

# Optional DFlash-2 Q4_0 drafter for A/B testing on Vulkan:
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --local-dir ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
curl -L -C - -o mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
curl -L -C - -o dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  "https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
```

## Build

Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff`+** built with Vulkan (`libvulkan-dev` and `glslc` / `shaderc` installed):

```bash
mkdir -p ~/Documents/GitHub
cd ~/Documents/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

Confirm your Vulkan device: `./build/bin/llama-server --list-devices`.

## Server

Check idle VRAM (`rocm-smi --showmeminfo vram` or `amd-smi`) before launching.

### Primary - Safe 128K Baseline: `Q4_K_M` + CPU Vision (`1 × 128K`)

Start cleanly without DFlash-2 (~**18.0 GiB** VRAM, **~6.0 GiB** free). After baseline verification, A/B test adding `--model-draft ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7` (~19.5 GiB).

```bash
cd ~/Documents/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --mmproj ~/Documents/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --no-mmproj-offload \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-7900xtx \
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
  --n-predict 32768
```

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q4_K_M`.
2. Start the Primary `1 × 128K` server and confirm `n_slots = 1, n_ctx_slot = 131072` and `listening on http://localhost:8080`.
3. Check VRAM via `rocm-smi --showmeminfo vram` (or `amd-smi`): verify >= 3.5 GiB remains free.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-7900xtx",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi, then A/B test `DFlash-2 Q4_0` and `1 × 256K`.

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
          "id": "muse-glimmer-1.5-7900xtx",
          "name": "Muse Glimmer 1.5 30B Uncensored Q4_K_M (1x128K q8/q8) - RX 7900 XTX",
          "contextWindow": 131072,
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
  "defaultModel": "muse-glimmer-1.5-7900xtx",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-7900xtx",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md"`, or report your Mesa/Vulkan version, `llama-bench` speed, whether `DFlash-2` worked on Vulkan, VRAM used, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Companion 7900 XTX guide: [7900-XTX-Qwen4-35B-A3B.md](7900-XTX-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested AMD RX 7900 XTX Linux Vulkan port on `llama.cpp` `055a5ff`: `Q4_K_M` + `--no-mmproj-offload` @ `1×128K`, optional `DFlash-2 Q4_0`, Grok/Gemini tuning box, and anonymous downloads)

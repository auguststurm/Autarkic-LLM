# RTX 5070 Ti (16 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on an RTX 5070 Ti (researched 2026-12-20 from live Blackwell `sm_120` measurements on upstream `llama.cpp` `master` **`055a5ff`** / `b13499` and verified AtomicChat GGUF sizes). Works on Windows WSL2 or Ubuntu Linux (`sm_120`). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) while watching idle desktop VRAM.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact workstation)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested RTX 5070 Ti 16 GB guide for my exact desktop
> so I can use Muse Glimmer 1.5 30B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. Whether I am on Windows WSL2 or native Ubuntu, plus my idle VRAM (`nvidia-smi`) with
>    my normal desktop apps open.
> 2. My free disk space and preferred Linux ext4 directory for models and engine builds (never /mnt/c/).
> 3. Whether I already have a local `sm_120` `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 1x64K baseline (IQ3_S, --no-mmproj-offload), verify load -> nvidia-smi
> VRAM (>= 2.5 GiB free, zero Windows Shared GPU spill) -> decode -> tool call, then
> summarize my real numbers so we can graduate this guide to Tested.
> ```

**Blackwell CUDA (`sm_120`, WSL2 or Ubuntu).** NVIDIA GeForce RTX 5070 Ti (**16,303 MiB / 15.92 GiB GDDR7**, 896 GB/s, compute capability **12.0**). Because this single GPU drives your desktop monitors, browser, and IDE, check `nvidia-smi` **with your normal apps open** first and keep **>= 2.5 GiB VRAM free**. Port **8080**, alias `muse-glimmer-1.5-5070ti`.

Paths (WSL2 defaults shown; on Ubuntu use `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-muse`): `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF` and `~/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 5070 Ti 16 GB (ported 2026-12-20 from tested Blackwell `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf` (**11.66 GiB**; lighter fallback: `IQ3_XXS` **10.38 GiB**; tighter alt: `Q3_K_M` **12.74 GiB**) |
| **Projector (Vision)** | `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM; omit entirely if RAM is tight) |
| **Streams / Context (Primary)** | `--ctx-size 65536`, `--parallel 1` -> **1 slot × 65,536 (64K)** (~**13.2 GiB** est. VRAM, **~2.7 GiB free** for desktop monitors, browser, and IDE) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="120"` |

## Memory Budget Math (16 GB Single-GPU Desktop)

1. **Primary (`IQ3_S` + `--no-mmproj-offload`, `1 × 64K`):** `11.66 GiB` weights + `~0.5 GiB` 64K KV + `~1.0 GiB` CUDA compute = **`~13.2 GiB` VRAM** (**`~2.7 GiB` free** on 15.92 GiB).
2. **Stretch Solo (`IQ3_S`, `1 × 128K`):** **`~13.7 GiB` VRAM** (**`~2.2 GiB` free**; close heavy browser tabs first).
3. **Busy Desktop Fallback (`IQ3_XXS`, 10.38 GiB, `1 × 64K`):** **`~11.9 GiB` VRAM** (**`~4.0 GiB` free**).
4. **Windows WDDM Guardrail (WSL2):** Set **NVIDIA Control Panel -> CUDA - Sysmem Fallback Policy -> Prefer No Sysmem Fallback**.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf"
curl -L -C - -o mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
```

## Build

Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff`+** compiled for Blackwell **`sm_120`**:

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

## Server

Check `nvidia-smi` with your normal desktop apps open first.

### Primary - Safe 64K Baseline: `IQ3_S` + CPU Vision (`1 × 64K`)

```bash
cd ~/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf \
  --mmproj ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --no-mmproj-offload \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-5070ti \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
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

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `IQ3_S`.
2. Start the Primary `1 × 64K` server and confirm `n_slots = 1, n_ctx_slot = 65536` and `listening on http://localhost:8080`.
3. Check `nvidia-smi`: confirm >= 2.5 GiB VRAM remains free and (on Windows) *Shared GPU memory* stays near `0 GB`.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-5070ti",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `1 × 128K`.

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
          "id": "muse-glimmer-1.5-5070ti",
          "name": "Muse Glimmer 1.5 30B Uncensored IQ3_S (1x64K q8/q8) - RTX 5070 Ti 16GB",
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
  "defaultModel": "muse-glimmer-1.5-5070ti",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-5070ti",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md"`, or report WSL2 vs Ubuntu OS, `llama-bench` speed, `nvidia-smi` VRAM/temp, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Companion RTX 5070 Ti guide: [Windows-RTX5070Ti-Qwen4-35B-A3B.md](Windows-RTX5070Ti-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested RTX 5070 Ti 16 GB `sm_120` port on `llama.cpp` `055a5ff`: `IQ3_S` + `--no-mmproj-offload` @ `1×64K`, `IQ3_XXS` fallback, Grok/Gemini tuning box, and anonymous downloads)

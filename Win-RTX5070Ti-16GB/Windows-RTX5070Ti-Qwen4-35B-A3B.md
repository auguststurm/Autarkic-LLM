# RTX 5070 Ti (16 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an RTX 5070 Ti (researched 2026-12-20 from live Blackwell `sm_120` measurements on upstream `llama.cpp` `master` **`055a5ff`** with `#33995` and verified AtomicChat v6 shard sizes). Works on Windows WSL2 or Ubuntu Linux (`sm_120`). Requires **>= 24 GB system RAM** for `--lazy-mode off` (use `--lazy-mode auto` on 16 GB RAM PCs). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder).

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact workstation)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested RTX 5070 Ti 16 GB guide for my exact desktop
> so I can use Qwen4-35B-A3B offline for real work. If you do not have terminal access,
> give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. Whether I am on Windows WSL2 or native Ubuntu, my system RAM (`free -h`), and idle
>    VRAM (`nvidia-smi`) with my normal desktop apps open.
> 2. My free disk space and preferred Linux ext4 directory for models and engine builds (never /mnt/c/).
> 3. Whether I already have a local `sm_120` `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 1x32K baseline (AD-IQ2_XS, --no-mmproj-offload), verify load ->
> nvidia-smi VRAM (>= 2.5 GiB free, zero Windows Shared GPU spill) -> decode -> tool call,
> then test 1x64K and summarize real numbers so we can graduate this guide to Tested.
> ```

**Blackwell CUDA (`sm_120`, WSL2 or Ubuntu).** NVIDIA GeForce RTX 5070 Ti (**16,303 MiB / 15.92 GiB GDDR7**, 896 GB/s, compute capability **12.0**). Because this single GPU drives your desktop monitors, browser, and IDE, check `nvidia-smi` **with your normal apps open** first and keep **>= 2.5 GiB VRAM free**. Port **8080**, alias `qwen4-35b-5070ti`.

Paths (WSL2 defaults shown; on Ubuntu use `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-muse`): `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` and `~/GitHub/llama.cpp-muse`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 5070 Ti 16 GB (ported 2026-12-20 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf` (+ shard 2 PLE; **22.57 GiB** total: **11.84 GiB** GPU shard 1 + **10.73 GiB** host-RAM shard 2 PLE) |
| **Repair Adapter** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (raise to `n=2` after 32K baseline passes) |
| **Projector (Vision)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.73 GiB shard-2 PLE table in host RAM; requires >= 18 to 20 GiB free RAM / WSL2 `.wslconfig` memory; use `--lazy-mode auto` on 16 GB RAM PCs) |
| **Streams / Context (Primary)** | `--ctx-size 32768`, `--parallel 1` -> **1 slot × 32,768 (32K)** (~**13.3 GiB** est. VRAM, **~2.6 GiB free** for desktop; stretch to `1 × 64K` ~**13.8 GiB** if desktop idle < 1.2 GiB) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="120"` |

## Memory Budget Math (16 GB Single-GPU Desktop)

1. **Primary (`AD-IQ2_XS`, `1 × 32K`, `--no-mmproj-offload`, `MTP n=1`):** `11.84 GiB` GPU weights + `~0.65 GiB` 32K KV/MTP + `~0.8 GiB` CUDA compute = **`~13.3 GiB` VRAM** (**`~2.6 GiB` free** on 15.92 GiB).
2. **Stretch Solo (`AD-IQ2_XS`, `1 × 64K`):** **`~13.9 GiB` VRAM** (**`~2.0 GiB` free**; close heavy browser tabs first).
3. **Host RAM check:** Shard 2 PLE (`10.73 GiB`) + CPU vision (`0.84 GiB`) needs ~13 to 14 GiB host RAM under `--lazy-mode off`. If `free -h` shows < 16 GiB available, change `--lazy-mode off` to `--lazy-mode auto`.
4. **Windows WDDM Guardrail (WSL2):** Set **NVIDIA Control Panel -> CUDA - Sysmem Fallback Policy -> Prefer No Sysmem Fallback**.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
cd ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
curl -L -C - -o mmproj-Qwen4-35B-A3B-BF16.gguf \
  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf"
```

## Build

Reuse `~/GitHub/llama.cpp-muse` if already built at upstream `master` **`055a5ff`+** for Blackwell `sm_120`:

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

Check `nvidia-smi` and `free -h` with your normal desktop apps open first.

### Primary - Safe 32K Baseline: `AD-IQ2_XS` + Repair LoRA + `MTP n=1` (`1 × 32K`)

```bash
cd ~/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  --lora ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-5070ti \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 32768 \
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

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `AD-IQ2_XS`.
2. Start the Primary `1 × 32K` server and confirm `creating MTP draft context`, `n_slots = 1, n_ctx_slot = 32768`, and `listening on http://localhost:8080`.
3. Check `nvidia-smi`: confirm >= 2.5 GiB VRAM remains free and (on Windows) *Shared GPU memory* stays near `0 GB`.
4. Verify reasoning split (`low` vs `off`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-5070ti",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before testing `1 × 64K` or `MTP n=2`.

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
          "id": "qwen4-35b-5070ti",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ2_XS + Repair LoRA + MTP (1x32K q8/q8) - RTX 5070 Ti 16GB",
          "contextWindow": 32768,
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
  "defaultModel": "qwen4-35b-5070ti",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-5070ti",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md"`, or report WSL2 vs Ubuntu OS, `llama-bench` speed, live `MTP` speed, `nvidia-smi` VRAM/temp, and tool-call pass.

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Companion RTX 5070 Ti guide: [Windows-RTX5070Ti-Muse-Glimmer-1.5.md](Windows-RTX5070Ti-Muse-Glimmer-1.5.md)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested RTX 5070 Ti 16 GB `sm_120` port on `llama.cpp` `055a5ff`: `AD-IQ2_XS` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×32K`, `1×64K` stretch, Grok/Gemini tuning box, and anonymous downloads)

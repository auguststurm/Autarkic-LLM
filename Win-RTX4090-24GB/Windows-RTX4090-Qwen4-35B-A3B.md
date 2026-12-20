# Windows RTX 4090 (24 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an RTX 4090 (researched 2026-12-20 from live RTX PRO 6000 and RTX PRO 5000 measurements on upstream `llama.cpp` `master` **`055a5ff`** with `#33995`, plus verified AtomicChat v6 shard sizes and 300-task panel results). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact workstation)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested RTX 4090 WSL2 guide for my exact Windows
> workstation so I can use Qwen4-35B-A3B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My total Windows RAM and WSL2 .wslconfig memory limit (`free -h` in WSL2), plus idle
>    VRAM (`nvidia-smi`) with my normal desktop apps open.
> 2. My free disk space and preferred Linux ext4 directory for models and engine builds (never /mnt/c/).
> 3. Whether I already have a local `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 64K baseline, verify load -> nvidia-smi VRAM (zero Windows Shared GPU
> memory spill) -> decode -> tool call, then tune context or `MTP n=2` to my exact machine
> and summarize my real numbers so I can help graduate this guide to Tested.
> ```

**WSL2 + CUDA (`sm_89`).** NVIDIA GeForce RTX 4090 (**AD102**, Ada Lovelace, **24,564 MiB / 24.00 GiB GDDR6X**, 1,008 GB/s, 450 W TDP, compute capability **8.9**). Because this single GPU also drives Windows monitors, browser, and IDE, check `nvidia-smi` **with your normal desktop apps open** first and keep **>= 3.0 GiB VRAM free** so CUDA never spills into slow Windows Shared GPU Memory over PCIe. Port **8080**, alias `qwen4-35b-4090`.

**WSL2 storage rule:** Keep all GGUF files and `llama.cpp` inside WSL2 native ext4 (default `~/AIML/models` and `~/GitHub/llama.cpp-muse`). Never open GGUF files from `/mnt/c/`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 4090 WSL2 (ported 2026-12-20 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` (+ shard 2 PLE; **28.95 GiB** total: **18.22 GiB** GPU shard 1 + **10.73 GiB** host-RAM shard 2 PLE; highest AtomicChat panel score `267/300`) |
| **Repair Adapter** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (raise to `n=2` after 64K baseline passes) |
| **Projector (Vision)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (**0.84 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM; protects 24 GB desktop headroom) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.73 GiB shard-2 PLE table in WSL2 host RAM; requires **>= 20 to 24 GiB** WSL2 RAM in `.wslconfig`; use `--lazy-mode auto` if WSL2 has <= 16 GiB RAM) |
| **Streams / Context (Primary)** | `--ctx-size 65536`, `--parallel 1` -> **1 slot × 65,536 (64K)** (~**20.9 GiB** est. VRAM, **~3.1 GiB** free for Windows desktop) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0**, top_p **0.95**, top_k **20** (Non-thinking: temp **0.7**, top_p **0.80**, top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="89"` |

## Memory Budget Math (24 GB Ada Desktop)

1. **Primary (`AD-IQ3_S`, `1 × 64K`, `--no-mmproj-offload`, `MTP n=1`):** `18.22 GiB` GPU weights + `~1.3 GiB` KV/MTP + `~1.3 GiB` CUDA compute = **`~20.9 GiB` VRAM** (**`~3.1 GiB` free** for Windows desktop).
2. **Busy Desktop Fallback (`1 × 32K` or `--n-cpu-moe 4`):** Drops VRAM to **`~19.5 GiB`** (**`~4.5 GiB` free**).
3. **Stretch Solo (`1 × 128K`):** **`~22.2 GiB` VRAM** (**`~1.8 GiB` free**; close heavy browser tabs first).
4. **2-Lane / Long-Context Alt (`AD-IQ2_XS`, 11.84 GiB GPU shard 1):** `2 × 128K` or `1 × 256K` with GPU vision fits in **`~19.1 GiB` VRAM** (**`~4.9 GiB` free**).
5. **WSL2 RAM & WDDM Guardrail:** Set `memory=20GB`+ in `%UserProfile%\.wslconfig` (on 32 GB+ PCs) for `--lazy-mode off`, and set **NVIDIA Control Panel -> CUDA - Sysmem Fallback Policy -> Prefer No Sysmem Fallback**.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
cd ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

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

Reuse `~/GitHub/llama.cpp-muse` if already built at upstream `master` **`055a5ff`+** for Ada `sm_89`:

```bash
mkdir -p ~/GitHub
cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-muse
cd llama.cpp-muse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

## Server

Check `nvidia-smi` with your normal Windows desktop apps open first.

### Primary - Safe 64K Baseline: `AD-IQ3_S` + Repair LoRA + `MTP n=1` (`1 × 64K`)

```bash
cd ~/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  --lora ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-4090 \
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

### Presets

| Preset | Changes from Primary | Pi `contextWindow` | Est. VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **1-Lane 64K (Primary)** | As shown above (A/B test `--spec-draft-n-max 2` solo) | **`65536`** | ~20.9 GiB (~3.1 free) | Highest-accuracy 24 GB daily baseline |
| **Busy Desktop Fallback** | `--ctx-size 32768` or add `--n-cpu-moe 4` | **`32768`** | ~19.5 GiB (~4.5 free) | Multi-monitor + heavy browser/IDE |
| **1-Lane 128K Stretch** | `--ctx-size 131072` | **`131072`** | ~22.2 GiB (~1.8 free) | Long single-agent sessions (close heavy GPU apps) |
| **2-Lane 128K (`AD-IQ2_XS`)** | Swap to `AD-IQ2_XS`, `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | ~19.1 GiB (~4.9 free) | 2-agent squads with extra VRAM headroom |

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `AD-IQ3_S`.
2. Start the Primary `1 × 64K` server and confirm `creating MTP draft context`, `n_slots = 1, n_ctx_slot = 65536`, and `listening on http://localhost:8080`.
3. Check `nvidia-smi` and Windows Task Manager -> GPU: verify VRAM stays <= 21.2 GiB and *Shared GPU memory* stays near `0 GB`.
4. Verify reasoning split (`low` vs `off`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-4090",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before raising `--spec-draft-n-max 2` or context to `128K`.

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
          "id": "qwen4-35b-4090",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ3_S + Repair LoRA + MTP (1x64K q8/q8) - RTX 4090",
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
  "defaultModel": "qwen4-35b-4090",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-4090",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md"`, or report your `llama-bench` speed, live `MTP n=1`/`n=2` speed, `nvidia-smi` VRAM/temp, and tool-call pass.

## See Also

- Tested references: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) · [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md)
- Companion RTX 4090 guide: [Windows-RTX4090-Muse-Glimmer-1.5.md](Windows-RTX4090-Muse-Glimmer-1.5.md)
- Pi harness rules: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested Windows RTX 4090 WSL2 `sm_89` port on `llama.cpp` `055a5ff`: `AD-IQ3_S` + Repair LoRA + `MTP n=1` + `--no-mmproj-offload` @ `1×64K`, Grok/Gemini tuning box, and anonymous downloads)

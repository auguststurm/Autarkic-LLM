# Windows RTX 4090 (24 GB) - Muse Glimmer 1.5 30B Uncensored

> ⚠️ **Not yet tested** on an RTX 4090 (researched 2026-12-20 from live RTX PRO 6000 Blackwell measurements on upstream `llama.cpp` `master` **`055a5ff`** / `b13499` with `#35153` and `draft-dflash2`, plus verified AtomicChat GGUF sizes). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact workstation)**
>
> Built to help you run capable AI privately offline for real daily work: coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md
>
> Help me set up, test, and tune this untested RTX 4090 WSL2 guide for my exact Windows
> workstation so I can use Muse Glimmer 1.5 30B offline for real work. If you do not have
> terminal access, give me short read-only check commands and wait for my pasted output.
> Before giving download or build commands, ask me for:
> 1. My idle VRAM (`nvidia-smi`) with my normal Windows desktop apps open and WSL2 RAM (`free -h`).
> 2. My free disk space and preferred Linux ext4 directory for models and engine builds (never /mnt/c/).
> 3. Whether I already have a local `llama.cpp` checkout (`055a5ff`+) to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 1x128K baseline without DFlash-2, verify load -> nvidia-smi VRAM (zero
> Windows Shared GPU memory spill) -> decode -> tool call, then A/B test DFlash-2 Q4_0 and
> summarize my real numbers so I can help graduate this guide to Tested.
> ```

**WSL2 + CUDA (`sm_89`).** NVIDIA GeForce RTX 4090 (**AD102**, Ada Lovelace, **24,564 MiB / 24.00 GiB GDDR6X**, 1,008 GB/s, 450 W TDP, compute capability **8.9**). Because this single GPU also drives Windows monitors, browser, and IDE, check `nvidia-smi` **with your normal desktop apps open** first and keep **>= 3.5 GiB VRAM free** so CUDA never spills into slow Windows Shared GPU Memory over PCIe. Port **8080**, alias `muse-glimmer-1.5-4090`.

**WSL2 storage rule:** Keep all GGUF files and `llama.cpp` inside WSL2 native ext4 (default `~/AIML/models` and `~/GitHub/llama.cpp-muse`). Never open GGUF files from `/mnt/c/`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 4090 WSL2 (ported 2026-12-20 from tested Blackwell `b13499`/`055a5ff` runs) |
| **Weights (Primary)** | `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` (**15.77 GiB**, single file; lighter alt: `IQ4_XS` **14.17 GiB**; higher-bit alt without DFlash-2: `Q5_K_M` **18.45 GiB**) |
| **Drafter (Optional DFlash-2)** | `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (**1.47 GiB**, `--spec-type draft-dflash2 --spec-draft-n-max 7`; A/B test `n=15` solo on Ada's high compute) |
| **Projector (Vision/Video)** | `~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` (**3.59 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM; protects 24 GB desktop headroom) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 1` -> **1 slot × 131,072 (128K)** (~**18.0 GiB** est. without DFlash-2, ~**19.5 GiB** with `DFlash-2 Q4_0`; **~4.5 to 6.0 GiB free** for Windows desktop) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Official Muse 1.5 defaults: temp **1.0**, top_p **0.95**, top_k **64** |
| **Thinking** | **Cannot be switched off.** `--jinja --reasoning-effort high` (`low` / `medium` / `high` / `xhigh`; template default is `xhigh`) |
| **Binary** | `~/GitHub/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`**+, `CMAKE_CUDA_ARCHITECTURES="89"` |

## Memory Budget Math (24 GB Ada Desktop)

1. **Primary (`Q4_K_M` + `DFlash-2 Q4_0` + `--no-mmproj-offload`, `1 × 128K`):** `15.77 GiB` weights + `1.47 GiB` drafter + `~1.0 GiB` KV + `~1.2 GiB` CUDA compute = **`~19.5 GiB` VRAM** (**`~4.5 GiB` free** for Windows WDDM/DWM).
2. **Stretch Solo (`1 × 256K` with `DFlash-2 Q4_0`):** **`~20.5 GiB` VRAM** (**`~3.5 GiB` free**).
3. **2-Lane Squad (`2 × 128K` with `DFlash-2 Q4_0`):** **`~20.6 GiB` VRAM** (**`~3.4 GiB` free**).
4. **Windows WDDM Guardrail:** Set **NVIDIA Control Panel -> Manage 3D Settings -> CUDA - Sysmem Fallback Policy -> Prefer No Sysmem Fallback**.

## Weights (No Hugging Face Account Needed)

Both repositories ([AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) and [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)) are **public and ungated** (optional free account at [huggingface.co/join](https://huggingface.co/join) only if rate-limited).

### Method A - Anonymous `hf download`

```bash
mkdir -p ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --local-dir ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --local-dir ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback

```bash
mkdir -p ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF
cd ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF

curl -L -C - -o Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
curl -L -C - -o mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
curl -L -C - -o dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  "https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
```

## Build

Requires upstream `ggml-org/llama.cpp` `master` **`055a5ff`+** compiled for Ada **`sm_89`**:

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

### Primary - Safe 128K Baseline: `Q4_K_M` + `DFlash-2 Q4_0` + CPU Vision (`1 × 128K`)

```bash
cd ~/GitHub/llama.cpp-muse/build/bin

./llama-server \
  --model ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --model-draft ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7 \
  --mmproj ~/AIML/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --no-mmproj-offload \
  --image-max-tokens 4096 \
  --alias muse-glimmer-1.5-4090 \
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

### Presets

| Preset | Changes from Primary | Pi `contextWindow` | Est. VRAM | Best For |
| --- | --- | ---: | ---: | --- |
| **1-Lane 128K + DFlash-2 (Primary)** | As shown above (A/B test `--spec-draft-n-max 15` solo) | **`131072`** | ~19.5 GiB (~4.5 free) | Fast daily coding and writing on desktop |
| **Busy Desktop Fallback** | Drop `--model-draft` / `--spec-*` | **`131072`** | ~18.0 GiB (~6.0 free) | Heavy monitors, browser, and IDE workloads |
| **1-Lane 256K + DFlash-2** | `--ctx-size 262144 --parallel 1` | **`262144`** | ~20.5 GiB (~3.5 free) | Larger codebases and long scripts |
| **2-Lane 128K + DFlash-2** | `--ctx-size 262144 --parallel 2 --no-kv-unified` | **`131072`** | ~20.6 GiB (~3.4 free) | Main Pi session + 1 hot subagent |

## Confirm (Safe Smoke-Test Ladder)

1. Run raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3`) on `Q4_K_M`.
2. Start the server without `--model-draft` first, confirm `n_slots = 1, n_ctx_slot = 131072` and `listening on http://localhost:8080`, then re-enable `DFlash-2 Q4_0`.
3. Check `nvidia-smi` and Windows Task Manager -> GPU: verify VRAM stays <= 20.5 GiB and *Shared GPU memory* stays near `0 GB`.
4. Verify reasoning split (`low` vs `high`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-4090",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

5. Run a live `ls` tool call in Pi before scaling to `1 × 256K`.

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
          "id": "muse-glimmer-1.5-4090",
          "name": "Muse Glimmer 1.5 30B Uncensored Q4_K_M + DFlash-2 (1x128K q8/q8) - RTX 4090",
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
  "defaultModel": "muse-glimmer-1.5-4090",
  "subagents": {
    "defaultModel": "llama-cpp/muse-glimmer-1.5-4090",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

## Help Graduate This Guide to Tested

Point your AI coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) with `"I have this hardware and want to run, benchmark, and verify Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md"`, or report your `llama-bench` speed, live `DFlash-2 Q4_0` (`n=7` vs `n=15`) decode speed, `nvidia-smi` VRAM/temp, and tool-call pass.

## See Also

- Tested reference: [Dual-RTX6000-Muse-Glimmer-1.5.md](../Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md)
- Companion RTX 4090 guide: [Windows-RTX4090-Qwen4-35B-A3B.md](Windows-RTX4090-Qwen4-35B-A3B.md)
- Pi harness rules: [agentic-harnesses.md - Muse Glimmer 30B](../agentic-harnesses.md#muse-glimmer-30b--pi-coding-agent)

**Last Updated:** 2026-12-20 (⚠️ Untested Windows RTX 4090 WSL2 `sm_89` port on `llama.cpp` `055a5ff`: `Q4_K_M` + `DFlash-2 Q4_0` + `--no-mmproj-offload` @ `1×128K`, Grok/Gemini tuning box, and anonymous downloads)

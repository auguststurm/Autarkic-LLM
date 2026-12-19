# Windows RTX 3090 (24 GB) - Qwen4-35B-A3B Uncensored

> ⚠️ **Not yet tested** on an RTX 3090 (researched 2026-12-19 from live RTX PRO 6000 and RTX PRO 5000 measurements on upstream `llama.cpp` `master` **`055a5ff`**, post-`b13522` with `#33995`, plus verified AtomicChat v6 shard sizes and 300-task panel results). Follow the safe smoke-test ladder in [Confirm](#confirm-safe-smoke-test-ladder) before running long agent sessions.

> 🤖 **Tune This Guide with Grok or Gemini (recommended for your exact workstation)**
>
> Built to help you run capable AI privately offline for real daily work — coding, research, writing, and problem-solving with zero cloud fees or accounts. Paste this prompt into **Grok** or **Gemini** web chat (do **not** use Anthropic/Claude; see [README](../README.md)) or inside a local clone of this repo:
>
> ```text
> Fetch and follow these two files first (or read them from disk if inside a local clone):
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md
>
> Help me set up, test, and tune this untested RTX 3090 WSL2 guide for my exact Windows
> workstation so I can use Qwen4-35B-A3B offline for real work. If you do not have terminal
> access, give me short read-only check commands and wait for my pasted output. Before giving
> download or build commands, ask me for:
> 1. My total Windows RAM and WSL2 .wslconfig memory limit (`free -h` in WSL2).
> 2. My free disk space and preferred Linux ext4 directory for models and engine builds
>    (never /mnt/c/).
> 3. Whether I already have a local llama.cpp checkout to reuse.
> 4. Whether I want anonymous downloads (no Hugging Face account) or already have `hf` CLI.
>
> Start at the safe 64K baseline, verify load -> nvidia-smi VRAM (zero Windows Shared GPU
> memory spill) -> decode -> tool call, then tune context or quant to my exact machine and
> summarize my real numbers so I can help graduate this guide to Tested.
> ```

**WSL2 + CUDA (`sm_86`).** NVIDIA GeForce RTX 3090 (**GA102**, Ampere, **24,576 MiB / 24.00 GiB GDDR6X**, 936 GB/s, 350 W TDP, compute capability **8.6**). Because this single GPU also drives Windows monitors, browser, and IDE, check `nvidia-smi` **with your normal desktop apps open** first and keep **>= 3.0 GiB VRAM free** so CUDA never spills into slow Windows Shared GPU Memory over PCIe. Port **8080**, alias `qwen4-35b-3090`.

**WSL2 storage rule:** Keep all GGUF files and `llama.cpp` inside WSL2 native ext4 (default `~/AIML/models` and `~/GitHub/llama.cpp-qwen4`, or a mounted Linux ext4 drive). Opening GGUF files from `/mnt/c/...` is very slow or can crash. Use the CUDA toolkit (`nvcc`) installed inside WSL2; never install a Linux NVIDIA display driver over WSL2's `libcuda` stub.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 3090 WSL2 (ported 2026-12-19 from tested Blackwell `055a5ff` runs) |
| **Weights (Primary)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` (+ shard 2 PLE; 31.1 GB decimal, **28.96 GiB** total: **18.25 GiB** GPU shard 1 + **10.71 GiB** host-RAM shard 2 PLE) |
| **Repair Adapter** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (uses Qwen4's baked MTP head; raise to `n=2` after 64K baseline passes) |
| **Projector (Vision)** | `~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (902.8 MB, **0.84 GiB**) with **`--no-mmproj-offload`** (0 MiB GPU VRAM; runs vision on CPU to protect 24 GB headroom) |
| **PLE Placement** | `--lazy-mode off` (keeps the 10.71 GiB shard-2 PLE table in WSL2 host RAM; requires **>= 20–24 GiB** WSL2 RAM in `.wslconfig`. If WSL2 has <= 16 GiB RAM, use `--lazy-mode auto`) |
| **Streams / Context (Primary)** | `--ctx-size 65536`, `--parallel 1` -> **1 slot × 65,536 (64K)** (~**20.9 GiB** est. VRAM, **~3.1 GiB** free for Windows desktop; see [Presets](#presets-and-quant-options) for `1×128K`, `AD-IQ2_XS` `2×128K`, and hybrid `AD-IQ4_XS`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 16384` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0** · top_p **0.95** · top_k **20** (Non-thinking: temp **0.7** · top_p **0.80** · top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Never mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `~/GitHub/llama.cpp-qwen4/build/bin/llama-server`, upstream `master` **`055a5ff`** (post-`b13522`, `CMAKE_CUDA_ARCHITECTURES="86"`, no `FA_ALL_QUANTS`) |

## Memory Budget Math (Why `AD-IQ3_S` Wins on 24 GB)

Calibrated directly from our live `llama.cpp` `055a5ff` runs on the 48 GB RTX PRO 5000 and 96 GB RTX PRO 6000 (where Qwen4's 10 QSA + MTP layers cost **~20.4 GiB per 1M `q8_0/q8_0` KV tokens**, or **~1.28 GiB per 64K** and **~2.55 GiB per 128K**):

1. **Why `AD-IQ3_S` (not `AD-Q4_K_M`) is the 24 GB Primary:**
   - `AD-Q4_K_M` shard 1 is **24.5 GB (22.82 GiB)** — it cannot fit all-GPU on a 24.00 GiB Windows RTX 3090 once KV cache and Windows desktop buffers are added.
   - `AD-IQ4_XS` shard 1 is **22.6 GB (21.05 GiB)** — too tight all-GPU on Windows desktop (works only with hybrid MoE CPU offload via `--n-cpu-moe`).
   - **`AD-IQ3_S`** shard 1 is **19.6 GB (18.25 GiB)** GPU weights + **11.5 GB (10.71 GiB)** host-RAM PLE, AND it scored **`267/300` (89.0%)** on AtomicChat's 300-task panel — the **highest score of all eight v6+Repair formats** (MMLU-Pro 114/140, MATH-500 97/100, BBH 56/60) with the largest output-token reduction (**-22.8%**).
2. **Estimated VRAM budget on RTX 3090 (`24,576 MiB / 24.00 GiB`):**
   - **Primary (`AD-IQ3_S`, `1 × 64K`, `--no-mmproj-offload`, `MTP n=1`):** `18.25 GiB` weights + `~1.3 GiB` KV/MTP + `~1.3 GiB` compute/CUDA = **`~20.9 GiB`** (**`~3.1 GiB` free** for Windows WDDM/DWM).
   - **Stretch Solo (`AD-IQ3_S`, `1 × 128K`, `--no-mmproj-offload`, `MTP n=1`):** `18.25 + ~2.6 + ~1.3` = **`~22.2 GiB`** (**`~1.8 GiB` free** — close heavy browser tabs/games first).
   - **2-Lane / Long-Context Alt (`AD-IQ2_XS`, `2 × 128K` or `1 × 256K` + GPU vision):** `11.83 GiB` weights + `~5.1 GiB` KV/MTP + `0.84 GiB` GPU vision + `~1.3 GiB` compute = **`~19.1 GiB`** (**`~4.9 GiB` free**).
3. **WSL2 host RAM check (`.wslconfig`):**
   - With `--lazy-mode off` + `--no-mmproj-offload`, WSL2 uses **`~13–14 GiB` RAM** (`10.71 GiB` PLE + `0.84 GiB` CPU vision + OS/process).
   - Check `free -h` inside WSL2. On a **32 GB Windows PC**, set `memory=20GB` (or `22GB`) in `%UserProfile%\.wslconfig` (on a **64 GB PC**, `memory=32GB`+). If your PC has only **16 GB RAM**, change `--lazy-mode off` to `--lazy-mode auto` (streams PLE pages on demand from SSD).
4. **Windows WDDM Guardrail (prevent silent PCIe spill):**
   - Open **NVIDIA Control Panel -> Manage 3D Settings -> CUDA - Sysmem Fallback Policy** and set **Prefer No Sysmem Fallback**. Verify in Windows Task Manager -> GPU that *Shared GPU memory* stays near `0 GB`.

## Weights (No Hugging Face Account Needed)

This repository ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)) is **public and ungated** — **you do not need a Hugging Face account or token to download any file below.**

Download **both shards** (`00001-of-00002` and `00002-of-00002`) plus the Repair LoRA and vision projector into one Linux ext4 directory (`~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF`). Always pass shard 1 to `llama-server`.

### Method A - Anonymous `hf download` (fastest, no login required)

Install the lightweight `hf` CLI once if needed (`curl -LsSf https://hf.co/cli/install.sh | bash -s`), then run without logging in:

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

# Primary (AD-IQ3_S, 31.1 GB total) + Repair LoRA (4 MB) + BF16 vision projector (903 MB)
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

### Method B - Zero-install `curl` fallback (no `hf` CLI, no account, auto-resumes)

If you do not want to install `hf` or create an account, plain `curl -L -C -` downloads directly and resumes if interrupted:

```bash
mkdir -p ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
cd ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
BASE="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"

curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf "$BASE/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf "$BASE/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf"
curl -L -C - -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf "$BASE/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
curl -L -C - -o mmproj-Qwen4-35B-A3B-BF16.gguf "$BASE/mmproj-Qwen4-35B-A3B-BF16.gguf"
```

*Optional free Hugging Face account:* Only needed if your IP hits an anonymous rate limit (`HTTP 429`). Create a free account at [huggingface.co/join](https://huggingface.co/join), generate a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), and run `hf auth login` (or pass `-H "Authorization: Bearer hf_..."` to `curl`).

## Build

Requires upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) **`master` `055a5ff`** (post-`b13522` with `#33995` CUDA QSA FlashAttention grouping and `#34462` NextN MTP) or newer. Do **not** pass `-DGGML_CUDA_FA_ALL_QUANTS=ON` on `sm_86`. If you already have an upstream `llama.cpp` checkout in `~/GitHub/`, reuse it and `git pull --ff-only` instead of cloning a duplicate.

```bash
mkdir -p ~/GitHub && cd ~/GitHub
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-qwen4
cd llama.cpp-qwen4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

`"86"` targets Ampere GA102 (RTX 3090). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. Prerequisites: [local-setup.md](../local-setup.md#1-prerequisites).

## Server

Check `nvidia-smi` and `free -h` inside WSL2 first. Confirm port `8080` is free (`ss -ltn | grep ':8080'`).

### Primary - Safe All-GPU Baseline: v6 `AD-IQ3_S` + Repair LoRA + Built-in `MTP n=1` (`1 × 64K`)

Fits 100% of transformer weights, KV cache, and built-in MTP on the RTX 3090 (**~20.9 GiB** est. VRAM, **~3.1 GiB** free for Windows desktop) while keeping shard-2 PLE in WSL2 RAM and vision on CPU:

```bash
cd ~/GitHub/llama.cpp-qwen4/build/bin

./llama-server \
  --model ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  --lora ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-3090 \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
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

### Presets and Quant Options

Test the **Primary `1 × 64K`** baseline first, then step up once `nvidia-smi` confirms zero Windows Shared GPU memory spill:

| Preset | Quant | Flag Changes from Primary | Est. VRAM | Pi `contextWindow` | Best For |
| --- | --- | --- | ---: | ---: | --- |
| **Safe Baseline (Primary)** | `AD-IQ3_S` | *(as written above)* | ~20.9 GiB | **`65536`** | Daily single-session coding/Pi (~3.1 GiB free for Windows desktop) |
| **Busy Desktop Fallback** | `AD-IQ3_S` | `--ctx-size 32768` *(or add `--n-cpu-moe 4`)* | ~19.5–20.2 GiB | **`32768`** | Heavy desktop load (dual 4K monitors, Chrome, VS Code open; ~3.8–4.5 GiB free) |
| **Solo Speed Boost** | `AD-IQ3_S` | `--spec-draft-n-max 2` | ~20.9 GiB | **`65536`** | Higher solo tok/s (test `n=2` vs. `n=1` on GA102) |
| **Solo 128K Stretch *(clean desktop only)*** | `AD-IQ3_S` | `--ctx-size 131072` | ~22.2 GiB | **`131072`** | Close GPU-heavy apps first (~1.8 GiB free; watch for Windows Shared GPU spill) |
| **Low-RAM WSL2 (16 GB PC)** | `AD-IQ3_S` | `--lazy-mode auto` | ~20.9 GiB | **`65536`** | Systems where WSL2 has <= 16 GiB RAM |
| **2-Lane / 256K Squad** | `AD-IQ2_XS` | Swap to `AD-IQ2_XS` shards, drop `--no-mmproj-offload`, `--ctx-size 262144 --parallel 2 --no-kv-unified` | ~19.1 GiB | **`131072`** | 2 parallel 128K agents + GPU vision (~4.9 GiB free; 244/300 panel) |
| **Higher-Bit Hybrid (64 GB PC)** | `AD-IQ4_XS` | Swap to `AD-IQ4_XS` shards, add `--n-cpu-moe 6` (try `6`–`8`), keep `--ctx-size 65536` | ~19.5 GiB | **`65536`** | 4-bit weights on 24 GB VRAM via partial CPU MoE offload (slower tok/s) |

- **Non-thinking mode:** Change `--reasoning-effort high` to `--reasoning-effort off` and set `--temp 0.7 --top-p 0.80 --top-k 20`.
- **Text-only:** Drop `--mmproj` and `--no-mmproj-offload`.

## Confirm (Safe Smoke-Test Ladder)

Run these checks in order before pointing Pi Coding Agent at the server:

1. **Check startup log:** Expect `n_slots = 1, n_ctx_slot = 65536`, `creating MTP draft context`, `model loaded`, and `listening on http://localhost:8080`.
2. **Check VRAM & zero PCIe spill:** Run `nvidia-smi` inside WSL2 (`memory.used` should sit near ~20,500–21,500 MiB out of 24,576 MiB) and confirm Windows Task Manager -> GPU -> *Shared GPU memory* stays near 0 GB.
3. **Verify decode & `reasoning_effort` split:**

```bash
curl -s --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-3090",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23 + 10? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

4. **Measure raw `llama-bench` speed (optional, for graduating this guide):**

```bash
~/GitHub/llama.cpp-qwen4/build/bin/llama-bench \
  -m ~/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  -p 512 -n 128 -ngl 99 -fa 1 -r 3 -sm none
```

## Pi `models.json`

Save this complete file to `~/.pi/agent/models.json` (`mkdir -p ~/.pi/agent`) and restart Pi. Keep `contextWindow` synced to per-slot `n_ctx_slot` (`65536` for Primary; `131072` for Solo 128K or `AD-IQ2_XS` `2×128K`).

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "qwen4-35b-3090",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-IQ3_S + Repair LoRA + MTP (64K q8/q8) - RTX 3090",
          "contextWindow": 65536,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

## Help Graduate This Guide to `✅ Tested`

If you run this on an RTX 3090, either point a local coding assistant at [`.aug/AGENTS.md`](../.aug/AGENTS.md) (`I have an RTX 3090 and want to run, benchmark, and verify Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md`) or open an issue/PR reporting:
- Windows RAM + WSL2 `.wslconfig` memory limit and driver version
- `llama-bench` `pp512` and `tg128` (`AD-IQ3_S` and any alt you tested)
- Live `llama-server` VRAM (`nvidia-smi`), `MTP n=1` vs. `n=2` tok/s, peak temp/power, and whether `1×128K` stayed off Windows Shared GPU Memory
- Confirmation that `reasoning_effort` and a live Pi tool call (`ls` / `read`) passed cleanly

## See Also

- Hardware-tested Blackwell references: [RTX-PRO-5000-Qwen4-35B-A3B.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md) (48 GB) · [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md) (96 GB)
- Sibling RTX 3090 guides: [Windows-RTX3090-Inkling-2-Mini.md](Windows-RTX3090-Inkling-2-Mini.md) · [Windows-RTX3090-Bonsai-2-27B.md](Windows-RTX3090-Bonsai-2-27B.md) · [Windows-RTX3090-LFM2.5-2.6B.md](Windows-RTX3090-LFM2.5-2.6B.md)
- Model repo & Pi rules: [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent)

**Last Updated:** 2026-12-19 (⚠️ Untested RTX 3090 WSL2 port from tested `055a5ff` Blackwell runs: Primary v6 `AD-IQ3_S` + Repair LoRA + built-in `MTP n=1` + `--no-mmproj-offload` @ `1×64K`, with `1×128K`, `AD-IQ2_XS` `2×128K`, and hybrid `AD-IQ4_XS` presets, anonymous download options, and Grok/Gemini tuning starter)

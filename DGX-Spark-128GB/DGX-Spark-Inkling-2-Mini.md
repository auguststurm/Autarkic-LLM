# DGX Spark Founders Edition (128 GB) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this box (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, verified `sm_121` CMake/UMA behavior in upstream source, and our live Blackwell `sm_120` build `12843` measurements). Confirm load, `free -h` unified memory usage, and first decode before a Pi tool turn.

**ARM64 + Blackwell CUDA UMA (`sm_121`).** NVIDIA DGX Spark Founders Edition: **GB10 Grace Blackwell Superchip** (20-core Grace ARMv9 CPU — 10× Cortex-X925 + 10× Cortex-A725; Blackwell GPU with 6,144 CUDA cores and 5th-gen FP4 Tensor Cores, 140 W SoC TDP, compute capability **12.1**), **128 GB unified LPDDR5X-8533** (**~119 GiB usable** after DGX OS, **273 GB/s**). `uname -m` prints `aarch64`. Build natively on this Spark. Port **8080** (shared with the other guides in this folder). Before starting, `ss -ltn | grep ':8080'` should print nothing.

Paths: `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-inkling`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on DGX Spark (researched 2026-11-28; `master` build **12843** / `918fe468d`) |
| **Weights (Primary)** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf` (23.87 GB decimal, **22.23 GiB**; faster 273 GB/s alt: `AD-Q4_K` **15.39 GiB**; max-precision alt: `Q8_0` **25.91 GiB**) |
| **Projector** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) |
| **DSpark Drafter** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB decimal / 0.47 GiB, `--spec-type draft-dspark --spec-draft-n-max 3`; A/B test `n=5` on solo/2-lane) |
| **Streams / Context (Primary)** | `--ctx-size 2097152`, `--parallel 4 --no-kv-unified` → **4 private slots × 524,288 (512K)**, `--ubatch-size 512` (~**76.9 GiB** est. unified RAM, ~42 GiB free for DGX OS & Pi) |
| **Presets** | `2×1M` (~78.4 GiB) · `2×512K` lean (~51.6 GiB) · `1×1M` solo (~53.2 GiB) · `8×256K` swarm (~76.7 GiB; see [Presets](#parallel-stream-and-quant-presets)) |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/Documents/GitHub/llama.cpp-inkling`, `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `CMAKE_CUDA_ARCHITECTURES="121"` |

## What Transfers from Our Tested Blackwell Cards — and What Changes on DGX Spark (`sm_121`)

DGX Spark runs the same **Blackwell CUDA** backend (`BLACKWELL_MMA_AVAILABLE` in `common.cuh:317` covers `sm_120` and `sm_121`) as our tested RTX PRO 5000 / 6000 Max-Q cards — **plus** `llama.cpp` build `12843` includes **dedicated GB10 (`sm_121`) tuned kernels** in `mmq-few.cu:1339` (`MUL_MAT_ID` MoE) and `mmvq.cu:145` (decode) that activate only when compiled with `-DCMAKE_CUDA_ARCHITECTURES="121"`. It inherits **100%** of build `12843`'s CUDA wins (`#33063` indexed-bias FA, `#33060`/`#33186` fused Inkling 2 ops, `#32218` mainline DSpark) — while adapting to **GB10's unique 128 GB / 273 GB/s unified profile**:

1. **DSpark (`--spec-type draft-dspark`) is a massive win on GB10's compute-to-bandwidth ratio:**
   - GB10 pairs **high Blackwell Tensor Core compute (up to 1 PFLOP FP4 sparse)** with a **narrow 273 GB/s LPDDR5X bus** (~6.6× narrower than RTX PRO 6000's 1,792 GB/s).
   - Because decode is strictly memory-bandwidth bound at 273 GB/s, verifying 3–5 draft tokens in one batched forward pass reads the active expert weights **once** instead of 4–6 times — textbook territory for big speculative-decoding speedups. Start at `--spec-draft-n-max 3` (low verification overhead, matches our 300 W RTX PRO 6000 sweet spot) and A/B test `n=5` on solo or 2-lane runs.
2. **Baked Uncensored `AD-Q6_K` (22.23 GiB) — and `AD-Q4_K` (15.39 GiB) for maximum 273 GB/s tok/s — beat `UD-Q8_K_XL + --lora`:**
   - Runtime `--lora` executes **73 extra rank-1 adapter ops/token** across the 3 looped passes (−29% to −31% decode measured on Blackwell).
   - Unsloth's `UD-Q8_K_XL` keeps layers 20–23, attention, and the 201K-vocab `output.weight` (~883 MiB read **every token**) in **BF16** — at **273 GB/s**, reading an 883 MiB BF16 LM head alone costs **~3.2 ms/token** before reading a single layer.
   - AtomicChat's baked **`Inkling-2-Mini-Uncensored-AD-Q6_K.gguf`** (**22.23 GiB**, KLD `0.00828` / top-1 `96.29%` vs. BF16) keeps `output.weight`, attention, loop controllers, and `ffn_down_exps` in **Q8_0** (halving LM-head bandwidth) and `ffn_gate_up_exps` in **Q6_K**. If you want noticeably faster per-stream tok/s on 273 GB/s, swap to baked **`AD-Q4_K`** (**15.39 GiB**, KLD `0.0115` / `95.6%`, ~30% fewer active expert bytes).
3. **128 GB holds `4 × 512K`, `2 × 1M`, or `8 × 256K` with ~40 GiB to spare — know the bandwidth trade-off:**
   - Having 4 private 512K slots (**~76.9 GiB** measured on Blackwell build `12843`, leaving **~42 GiB** free out of ~119 GiB usable) costs **zero extra decode bandwidth when only 1–2 slots are active**, and lets a full 4-lane `pi-subagents` squad keep all 4 KV caches hot while overlapping `bash`/compiler waits.
   - When all 4 streams decode simultaneously, they share 273 GB/s — so if you prioritize snappy simultaneous multi-stream tok/s, pair `4×512K` with **`AD-Q4_K`** (~70.1 GiB) or use **`2 × 512K`** / **`2 × 1M`** / **`1 × 1M`**.
   - Avoid `--ctx-size 4194304` (`4 × 1M`) with DSpark: 4M KV alone is 68 GiB + 22.2 GiB weights + ~16–20 GiB compute/MTP ≈ **106–110 GiB**, leaving too little margin on ~119 GiB usable unified RAM (risking NVMe swap or Linux OOM-killer).
4. **DGX Spark Linux UMA specifics (`--fit off`, `--load-mode`, `free -h`, no `--threads 28`):**
   - In `ggml/src/ggml-cuda/ggml-cuda.cu:4130`, `GGML_BACKEND_DEVICE_TYPE_IGPU` sets `mmap_support = false`, so default `--load-mode auto` automatically resolves to `none` (buffered read). Optional `--load-mode dio` (Direct I/O) skips leaving a reclaimable ~22 GiB Linux page-cache copy in unified RAM.
   - Always pass **`--fit off`**: `cudaMemGetInfo()` on GB10 UMA can misreport free memory (open [PR #25384](https://github.com/ggml-org/llama.cpp/pull/25384)), and `nvidia-smi` prints `Memory-Usage: Not Supported`. Check **`free -h`** (or `htop`) for live unified memory usage.
   - Do **not** carry over `--threads 28` from older templates (GB10's Grace CPU has **20** ARMv9 cores; omit `--threads` and let `llama-server` auto-detect).
5. **Output cap raised from `8192` → `16384`:**
   - Inkling 2 Mini always emits thinking tokens even at `reasoning_effort: "none"`, and thinking tokens count against `--n-predict`. Keeping `--n-predict 16384` / Pi `maxTokens: 16384` prevents mid-thought truncation (`finish_reason: length`) at zero memory cost.

## Weights

All baked uncensored files come from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (KLD / top-1 measured vs. original BF16):

1. **Primary — Baked Uncensored `AD-Q6_K`** (**22.23 GiB**, KLD `0.00828` / top-1 `96.29%`). Matches `Q8_0` quality within `0.00016` KLD while saving 3.68 GiB and ~15% expert bandwidth vs. `Q8_0`.
2. **Speed Alternative (273 GB/s Bus) — Baked Uncensored `AD-Q4_K`** (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`). Cuts active expert bandwidth ~30% vs. `AD-Q6_K` and trims 6.84 GiB off every preset — great if you want faster tok/s on 4-lane or 8-lane squads.
3. **Max-Precision Alternative — Baked Uncensored `Q8_0`** (**25.91 GiB**, KLD `0.00812` / top-1 `96.39%`). Adds +3.68 GiB (~80.6 GiB at `4×512K`, ~56.9 GiB at `1×1M`).
4. **Optional — Censored Official Weights:** [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q6_K.gguf`, 22.15 GiB, KLD `0.0037` / `97.6%`, or `AD-Q4_K` 15.39 GiB) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, 21.30 GiB, native NVFP4 L0–19 + BF16 L20–23/output). Original checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/Documents/AIML/models

# Primary: AtomicChat baked uncensored AD-Q6_K + mainline 504 MB DSpark drafter + F16 vision projector
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional alternatives (faster 273 GB/s `AD-Q4_K`, max-precision `Q8_0`, or censored `AD-Q6_K`):

```bash
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  Inkling-2-Mini-Uncensored-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional censored base weights
hf download AtomicChat/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-AD-Q6_K.gguf \
  mmproj-Inkling-2-Mini-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-GGUF
```

Always use the **504 MB mainline-format DSpark drafter** (older 402 MB drafters fail on mainline with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)). `mmproj-Inkling-2-Mini-Uncensored-F16.gguf`, `mmproj-Inkling-2-Mini-F16.gguf`, and Unsloth's `mmproj-F16.gguf` hold identical vision weights.

## Build

Clone and build [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` (**build 12843 / `918fe468d` or newer**) natively on this ARM64 Spark (`CUDA 12.9+` required for `sm_121`; DGX OS ships with CUDA 13.x). Do not copy an x86_64 binary, and do not point at `llama-cpp-turboquant` or `llama.cpp-prism`.

```bash
cd ~/Documents/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

`"121"` is Blackwell GB10; `ggml/src/ggml-cuda/CMakeLists.txt:96–98` rewrites it to **`121a`** (confirm `Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a` in the configure log). Compiling specifically for `121` (not `120`) also enables build `12843`'s GB10-specific `mmq-few.cu` / `mmvq.cu` MoE and decode kernels (`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10`). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `no kernel image` means the `121a` rewrite did not happen; `unknown model architecture: 'inkling2_loop'` means the checkout is too old.

## Server

### Primary — 4-Lane Squad Ready: Baked `AD-Q6_K` + DSpark `n=3` + Vision (`4 × 512K`)

**4 private 524,288-token slots** + GPU vision + DSpark `n=3` (**~76.9 GiB** estimated unified RAM, leaving **~42 GiB** free out of ~119 GiB usable for DGX OS, compilers, and Pi):

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  --model-draft ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --mmproj ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 2097152 \
  --fit off \
  --n-gpu-layers all \
  --n-gpu-layers-draft all \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 4 --no-kv-unified \
  --batch-size 512 \
  --ubatch-size 512 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Parallel Stream and Quant Presets

Swap only `--ctx-size` and `--parallel` (drop `--no-kv-unified` when switching to `--parallel 1`) — and match Pi `models.json` `"contextWindow"` to `n_ctx_slot`. Unified-RAM estimates are derived from our live Blackwell build `12843` allocations (on ~119 GiB usable unified RAM):

| Preset | Replace `--ctx-size` / `--parallel` with | Pi `contextWindow` | Est. RAM (`AD-Q6_K` + DSpark) | Est. RAM (`AD-Q4_K` / `Q8_0`) | Best For |
| --- | --- | ---: | ---: | ---: | --- |
| **4-Lane 512K Squad (Primary)** | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | ~76.9 GiB | ~70.1 / ~80.6 GiB | Full 4-lane `rust-squad` with half-million private slots and ~42 GiB OS headroom |
| **2-Lane Native 1M** | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **`1048576`** | ~78.4 GiB | ~71.6 / ~82.1 GiB | Two full native **1M-token** private slots (2× per-stream speed vs. 4 active streams) |
| **2-Lane 512K Lean** | `--ctx-size 1048576 --parallel 2 --no-kv-unified` | **`524288`** | ~51.6 GiB | ~44.8 / ~55.3 GiB | Parent + subagent / 2-lane squad leaving ~67+ GiB free for Docker/builds/other tools (smaller than `1×1M` because `512K` per-slot compute buffer is ~1.6 GiB leaner) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1` | **`1048576`** | ~53.2 GiB | ~46.4 / ~56.9 GiB | Full 273 GB/s + DSpark dedicated to one deep 1M-token session |
| **8-Lane 256K Swarm** | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | **`262144`** | ~76.7 GiB | ~69.9 / ~80.4 GiB | High-concurrency agent fan-out with heavy tool-wait overlap (pair with `AD-Q4_K` for snappier per-stream tok/s) |

### Optional Swaps & A/B Tests

- **Faster 273 GB/s decode (`AD-Q4_K`, 15.39 GiB):** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` (saves 6.84 GiB and ~30% active expert bandwidth).
- **Max precision (`Q8_0`, 25.91 GiB):** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-Q8_0.gguf` (+3.68 GiB; still leaves ~38 GiB free at `4×512K`).
- **A/B test DSpark `n=5` vs. `n=3`:** on solo (`1×1M`) or 2-lane (`2×512K` / `2×1M`) sessions, try `--spec-draft-n-max 5` — GB10's high Tensor Core compute vs. 273 GB/s bus may reward drafting 5 tokens on solo runs. Keep whichever yields higher real `temp=1.0` tok/s.
- **Avoid duplicate page-cache copy on load (`--load-mode dio`):** on GB10 iGPU, default `--load-mode auto` resolves to `none` (buffered read), which leaves a reclaimable ~22 GiB Linux page-cache copy until evicted. Add `--load-mode dio` (Direct I/O) if you want `free -h` cached memory to stay lean right after load.
- **Censored weights:** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q6_K.gguf` (22.15 GiB) or Unsloth's `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (21.30 GiB, native NVFP4+BF16 — note BF16 `output.weight` costs extra bandwidth at 273 GB/s; avoid pairing with `--lora`).
- **Text-only:** drop `--mmproj` (~0.69 GiB saved).

### Flag Reference

| Flag | Why |
| --- | --- |
| `--ctx-size 2097152 --parallel 4 --no-kv-unified` | Four private **524,288-token** slots (`n_ctx_seq = 2097152 / 4`). Eight full-attention passes at 2M total take **34.00 GiB** at `q8_0` (vs. 64.00 GiB at `f16`); 40 SWA passes (`1024 + 512 = 1536` cells × 4 streams) take ~510 MiB. `--no-kv-unified` keeps one agent from evicting another |
| `--spec-type draft-dspark --spec-draft-n-max 3` | Mainline DSpark speculative decoding (PR `#32218`); leverages GB10's Blackwell Tensor Cores to amortize 273 GB/s weight reads across multiple verified tokens per pass |
| `--batch-size 512 --ubatch-size 512` | Full prefill throughput enabled by PR `#33063` indexed-bias CUDA Flash Attention |
| `--fit off` | Critical on DGX Spark UMA: prevents `cudaMemGetInfo()` quirks (open [PR #25384](https://github.com/ggml-org/llama.cpp/pull/25384)) or DSpark fitting probes from auto-shrinking `--ctx-size` |
| `--n-gpu-layers all` `--n-gpu-layers-draft all` | Keeps all 24 physical layers (48 looped passes) and the DSpark drafter on the GB10 GPU |
| `--split-mode none` | Single GPU guard |
| `--load-mode` (default `auto` → `none`) | On `GGML_BACKEND_DEVICE_TYPE_IGPU` (`ggml-cuda.cu:4130`), `auto` disables `mmap` cleanly. Optional `--load-mode dio` avoids a reclaimable Linux page-cache copy |
| `--cache-ram` (default `8192` MiB) | Saved prompt caches draw from the same 128 GB unified pool (plenty of room at ~76.9 GiB; drop with `--cache-ram 2048` if running heavy co-located workloads) |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented debugging loops while leaving headroom for always-on thinking tokens (`8192` can truncate long agent turns). Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--threads 28` | GB10's Grace CPU is 20 cores (10× X925 + 10× A725); omit `--threads` so `llama-server` auto-detects cleanly |
| no `--cpu-moe` | Open [issue #32710](https://github.com/ggml-org/llama.cpp/issues/32710): offloading looped layers 6–17 experts to CPU returns NaN on CUDA (and unnecessary on 128 GB) |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms per thinking block in Inkling 2. Use `"chat_template_kwargs": {"reasoning_effort": "low"}` per request instead |

## Confirm

Expected startup lines on build **12843** for the Primary `4 × 512K` + DSpark command:

```text
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 524288, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dspark'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8080
```

Verification order on this Spark (since this guide is ⚠️ untested on GB10):
1. Run `free -h` after load — expect **~77–80 GiB used** (excluding reclaimable Linux `buff/cache`, which `--load-mode dio` avoids) and **0 B swap**. If `nvidia-smi` prints `Memory-Usage: Not Supported`, that is normal for GB10's unified pool, not a failed load.
2. Run one short decode and check `slot print_timing` (`prompt eval`, `eval` tok/s, and DSpark acceptance rate), then optionally A/B test `AD-Q4_K` and/or `--spec-draft-n-max 5` on the same prompt.
3. Start a fresh Pi session with a real `ls` / `read` tool turn.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`524288`** for the Primary `4 × 512K` command (and `2×512K`; use **`1048576`** for `2×1M` or `1×1M`; use **`262144`** for `8×256K`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "inkling-2-mini",
          "name": "Inkling 2 Mini Uncensored AD-Q6_K + DSpark (4x512k q8/q8) - DGX Spark",
          "contextWindow": 524288,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

### Directory Instance

`PI_CODING_AGENT_DIR` isolates Pi models, settings, and sessions inside a project folder:

```bash
mkdir -p .pi/agent
```

Write the JSON above to `.pi/agent/models.json` and write `.pi/agent/settings.json` (include `packages` or run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents` so `pi-subagents` is available inside the isolated directory):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "inkling-2-mini",
  "subagents": {
    "defaultModel": "llama-cpp/inkling-2-mini",
    "defaultThinking": "high",
    "agentScanDirs": [
      "/home/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

```bash
PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi
```

`/model` reloads `models.json` inside a running session.

## Multi-Agent Squad Scaling on DGX Spark (`pi-subagents`)

This DGX Spark runs the exact same reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — and with 128 GB unified RAM, every lane gets **512K–1M** private context:
- **Primary (`4 × 512K` + DSpark `n=3`, ~76.9 GiB):** Runs the full 4-lane `["architect", "correctness", "perf", "tests"]` squad with **512K** per lane (swap to `AD-Q4_K` if you want faster simultaneous 4-way tok/s on 273 GB/s).
- **2-Lane Native 1M (`2 × 1M`, ~78.4 GiB):** Pass **`lanes: ["architect", "correctness"]`** when working on massive repos where each agent benefits from the full **1M-token** native window at 2× per-stream bandwidth.
- **8-Lane Swarm (`8 × 256K`, ~76.7 GiB):** Best for tool-heavy batch workflows where most lanes are waiting on `cargo`/`pytest`/`bash` while 1–2 lanes decode at a time.

## See Also

- This box, Qwen3.6 (tested): [DGX-Spark-Qwen3.6.md](DGX-Spark-Qwen3.6.md) · Qwen3.8: [DGX-Spark-Qwen3.8.md](DGX-Spark-Qwen3.8.md) · LFM2.5: [DGX-Spark-LFM2.5-2.6B.md](DGX-Spark-LFM2.5-2.6B.md) · Bonsai 2: [DGX-Spark-Bonsai-2-27B.md](DGX-Spark-Bonsai-2-27B.md)
- Full `pi-subagents` Squad Blueprint skeleton & RTX PRO 5000 (48 GB) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- RTX PRO 6000 Max-Q (96 GB) tested pin (same `4×512K` / `2×1M` / `8×256K` presets): [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on `master` build 12843 / `918fe468d`, Blackwell `sm_121` UMA: baked Uncensored `AD-Q6_K` + DSpark `n=3` + vision @ `4×512K`, `AD-Q4_K` 273 GB/s speed alt & `Q8_0` precision alt, `2×1M`/`2×512K`/`1×1M`/`8×256K` presets, untested on DGX Spark)

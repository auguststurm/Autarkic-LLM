# Windows RTX 3090 (24 GB) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this card (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, verified `sm_86` kernel dispatch in upstream CUDA source, CUDA build `12843` VRAM measurements, and AtomicChat's Ampere A100 DSpark results). Confirm load, `nvidia-smi` VRAM (and zero Windows Shared GPU memory spill), and first decode before a Pi tool turn.

**WSL2 + CUDA (`sm_86`).** NVIDIA GeForce RTX 3090 (**GA102**, Ampere, 10,496 CUDA cores, **24,576 MiB / 24.00 GiB GDDR6X**, 384-bit, **936 GB/s**, 350 W TDP, compute capability **8.6**). `nvidia-smi` inside WSL2 is the live VRAM check — keep **~1.8–2.9 GiB** free for Windows WDDM/DWM desktop apps so CUDA never spills into slow Windows Shared GPU Memory over PCIe. One GPU; if this card is not index 0, set `CUDA_VISIBLE_DEVICES` to its index. Port **8080** (shared with the other guides in this folder — one server at a time). Before starting, `ss -ltn | grep ':8080'` should print nothing.

Paths: `~/AIML/models` and `~/GitHub/llama.cpp-inkling`. A GGUF opened from `/mnt/c/...` segfaults — keep weights inside WSL2 ext4. Use the `nvcc` already installed in this WSL box; **do not** install a Linux NVIDIA driver over the WSL `libcuda` stub.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 3090 WSL2 (researched 2026-11-28; `master` build **12843** / `918fe468d`) |
| **Weights (Primary)** | `~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` (16.53 GB decimal, **15.39 GiB**; higher-bit alt: `AD-Q5_K` **17.84 GiB**; long-ctx+DSpark alt: `AD-IQ4_XS` **14.04 GiB**) |
| **Projector** | `~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB — GPU-offloaded in Primary; add `--no-mmproj-offload` for 0 MiB GPU VRAM on `AD-Q5_K` or `256K` presets) |
| **DSpark Drafter** | `~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB decimal / 0.47 GiB, `--spec-type draft-dspark --spec-draft-n-max 3`) |
| **Streams / Context (Primary)** | `--ctx-size 131072`, `--parallel 2 --no-kv-unified` → **2 private slots × 65,536 (64K)**, `--ubatch-size 512` (~**21.13 GiB** est. VRAM, ~2.87 GiB headroom for Windows desktop) |
| **Presets** | `1×128K` + DSpark (~21.17 GiB) · `2×128K` no DSpark (~22.14 GiB) · `1×256K` no DSpark (~22.39 GiB) · `AD-IQ4_XS` `2×128K` + DSpark (~21.71 GiB) · `AD-Q5_K` `1×128K` / `2×64K` / `1×64K+DSpark` (~21.1–21.2 GiB with `--no-mmproj-offload`; see [Presets](#parallel-stream-and-quant-presets)) |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/GitHub/llama.cpp-inkling`, `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `CMAKE_CUDA_ARCHITECTURES="86"` |

## What Transfers from Blackwell — and Why Ampere `sm_86` Shines on Build `12843`

Verified directly in `ggml/src/ggml-cuda/` on build `12843` (`918fe468d`): **Ampere `sm_86` receives every single major CUDA Inkling 2 speedup** — none of them are locked to Ada/Blackwell:

1. **Full CUDA speedup stack on `sm_86` (no Ada/Blackwell arch gate):**
   - **PR [#33063](https://github.com/ggml-org/llama.cpp/pull/33063)** (indexed-bias CUDA Flash Attention): `fattn.cu:677–688` dispatches `VEC` (decode) and `TILE` (prefill) on `sm_86` for `head_dim = 128` (verified in the GGUF header: 24 Q heads / 8 KV heads × 128 dim) with no `cc >= Ada` gate, eliminating Inkling 2's dense attention-bias compute buffer and letting 24 GB hold **`2 × 64K` + vision + DSpark** (~21.13 GiB) or **`2 × 128K`** (~22.14 GiB) at full `--ubatch-size 512`.
   - **PR [#33060](https://github.com/ggml-org/llama.cpp/pull/33060) + [#33186](https://github.com/ggml-org/llama.cpp/pull/33186)** (fused Inkling 2 short-conv, depth-mix, loop-controller, L2-clip, and situ chains): `fusion.cu:165` enables fusion for `cc >= Volta` (`sm_70+`), so GA102 runs all fused kernels.
   - **PR [#32218](https://github.com/ggml-org/llama.cpp/pull/32218)** (mainline DSpark speculative decoding): AtomicChat's Ampere **A100** (`sm_80`) benchmark measured **+29% to +35% decode speedup** on `AD-Q4_K` with `--spec-draft-n-max 3` (42.7–44.9% draft acceptance). With 936 GB/s GDDR6X and a 350 W power envelope, the RTX 3090 is a great match for DSpark `n=3`.
2. **Baked Uncensored `AD-Q4_K` (15.39 GiB) beats `UD-Q4_K_XL + --lora` on Ampere:**
   - Ampere `sm_86` has no native NVFP4/FP8 Tensor Cores, and runtime `--lora` executes **73 extra rank-1 adapter ops/token** across the 3 looped passes (−29% to −31% decode measured on Blackwell).
   - AtomicChat's baked **`Inkling-2-Mini-Uncensored-AD-Q4_K.gguf`** (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%` vs. BF16) is **1.03 GiB smaller** than Unsloth's `UD-Q4_K_XL` (16.42 GiB), keeps attention, loop controllers, embeddings, and `output.weight` in **Q8_0** (no BF16 `output.weight` bandwidth penalty, no `--lora` tax), and uses `Q5_0` / `Q4_K` on experts.
3. **2 private slots (`2 × 64K`) + GPU vision + DSpark `n=3` out of the box:**
   - Compared to the old Nov 21 guide (`1 × 64K`, text-only, no DSpark), build `12843` + `AD-Q4_K` gives you **2 private 64K slots** (`--ctx-size 131072 --parallel 2 --no-kv-unified`), GPU vision (`--mmproj`), and DSpark `n=3` in **~21.13 GiB** — keeping ~2.87 GiB free for Windows WDDM/DWM!
   - Prefer higher precision (`AD-Q5_K`, **17.84 GiB**, KLD `0.00925` / `96.06%`)? Add `--no-mmproj-offload` (0 MiB GPU VRAM for vision) and `AD-Q5_K` fits cleanly at `1×128K`, `2×64K`, or `1×64K + DSpark n=3` (~21.1–21.2 GiB).
4. **Windows WDDM Guardrail (no silent PCIe spill):**
   - In **NVIDIA Control Panel → Manage 3D Settings → CUDA - Sysmem Fallback Policy**, set **"Prefer No Sysmem Fallback"** (or watch Task Manager → GPU → *Shared GPU memory* stays near 0 GB) so 936 GB/s GDDR6X never silently spills into system RAM.

## Weights

All baked uncensored files come from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (KLD / top-1 measured vs. original BF16):

1. **Primary — Baked Uncensored `AD-Q4_K`** (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`). Best balance of 4-bit quality, 936 GB/s GDDR6X speed, `2×64K` / `1×128K` + GPU vision + DSpark `n=3` (~21.1 GiB), or `2×128K` / `1×256K` without DSpark.
2. **Higher-Precision Alternative — Baked Uncensored `AD-Q5_K`** (**17.84 GiB**, KLD `0.00925` / top-1 `96.06%` — nearly matching `AD-Q6_K`'s `0.00828`). Fits `1×128K`, `2×64K`, or `1×64K + DSpark n=3` (~21.1–21.2 GiB with `--no-mmproj-offload`).
3. **Long-Context + DSpark Alternative — Baked Uncensored `AD-IQ4_XS`** (**14.04 GiB**, KLD `0.0135` / top-1 `95.26%`). Saves 1.35 GiB vs. `AD-Q4_K`, letting **`2 × 128K` + DSpark `n=3`** fit at ~21.71 GiB (`ubatch 256`, `--no-mmproj-offload`).
4. **Optional — Censored Official Weights:** [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q4_K.gguf`, 15.39 GiB, KLD `0.0080` / `96.3%`, or `AD-Q5_K` 17.76 GiB) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`, 16.42 GiB). Original checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/AIML/models

# Primary: AtomicChat baked uncensored AD-Q4_K + mainline 504 MB DSpark drafter + F16 vision projector
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional alternatives (`AD-Q5_K` higher quality, `AD-IQ4_XS` for `2×128K + DSpark`, or censored `AD-Q4_K`):

```bash
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q5_K.gguf \
  Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional censored base weights
hf download AtomicChat/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-AD-Q4_K.gguf \
  mmproj-Inkling-2-Mini-F16.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-GGUF
```

Always use the **504 MB mainline-format DSpark drafter** (older 402 MB drafters fail on mainline with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)). `mmproj-Inkling-2-Mini-Uncensored-F16.gguf`, `mmproj-Inkling-2-Mini-F16.gguf`, and Unsloth's `mmproj-F16.gguf` hold identical vision weights.

## Build

Clone [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` (**build 12843 / `918fe468d` or newer**) into its own directory. Do not point this command at `llama-cpp-turboquant` or `llama.cpp-prism`.

```bash
cd ~/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

`"86"` is Ampere GA102 (RTX 3090). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `no kernel image` means the binary lacks `sm_86`; `unknown model architecture: 'inkling2_loop'` means the checkout is too old.

## Server

### Primary — 2-Lane Squad / Subagent Ready: Baked `AD-Q4_K` + DSpark `n=3` + Vision (`2 × 64K`)

**2 private 65,536-token slots** + GPU vision + DSpark `n=3` at `--ubatch-size 512` (**~21.13 GiB** estimated VRAM, leaving **~2.87 GiB** for Windows WDDM/DWM desktop):

```bash
cd ~/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  --model-draft ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --mmproj ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 131072 \
  --fit off \
  --n-gpu-layers all \
  --n-gpu-layers-draft all \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 2 --no-kv-unified \
  --batch-size 512 \
  --ubatch-size 512 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Parallel Stream and Quant Presets

All VRAM estimates below are derived from exact `AD-Q4_K` + `dspark` + `mmproj` CUDA build `12843` allocations (on 24.00 GiB / 24,576 MiB GDDR6X). Drop `--no-kv-unified` when switching to `--parallel 1`, and match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Weights / Vision / DSpark | Replace `--ctx-size` / `--parallel` / `--ubatch-size` with | Pi `contextWindow` | Est. GPU VRAM | Headroom (24.00 GiB) | Best For |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **2-Lane 64K + DSpark (Primary)** | `AD-Q4_K` + GPU `mmproj` + DSpark `n=3` | `--ctx-size 131072 --parallel 2 --no-kv-unified --ubatch-size 512` | **`65536`** | ~21.13 GiB | ~2.87 GiB | Parent + `pi-subagents` (warm parent KV) or 2-lane squads at fast speculative decode |
| **1-Lane 128K + DSpark** | `AD-Q4_K` + GPU `mmproj` + DSpark `n=3` | `--ctx-size 131072 --parallel 1 --ubatch-size 512` | **`131072`** | ~21.17 GiB | ~2.83 GiB | Fastest solo Pi session with 128K context and GPU vision |
| **2-Lane 128K Squad (No DSpark)** | `AD-Q4_K` + GPU `mmproj` (drop DSpark flags) | `--ctx-size 262144 --parallel 2 --no-kv-unified --ubatch-size 512` | **`131072`** | ~22.14 GiB | ~1.86 GiB | Deep 2-lane `rust-squad` work (add `--no-mmproj-offload` → ~21.45 GiB / +2.55 GiB headroom) |
| **1-Lane 256K Solo (No DSpark)** | `AD-Q4_K` + GPU `mmproj` (drop DSpark flags) | `--ctx-size 262144 --parallel 1 --ubatch-size 512` | **`262144`** | ~22.39 GiB | ~1.61 GiB | Quarter-million solo context (add `--no-mmproj-offload` → ~21.70 GiB / +2.30 GiB headroom) |
| **2-Lane 128K + DSpark (`AD-IQ4_XS`)** | `AD-IQ4_XS` + CPU `mmproj` + DSpark `n=3` | Swap to `AD-IQ4_XS`, add `--no-mmproj-offload`, `--ctx-size 262144 --parallel 2 --no-kv-unified --ubatch-size 256` | **`131072`** | ~21.71 GiB | ~2.29 GiB | 2×128K squad **with** DSpark `n=3` inside 24 GB |
| **`AD-Q5_K` Quality `1×128K` / `2×64K`** | `AD-Q5_K` + CPU `mmproj` (no DSpark) | Swap to `AD-Q5_K`, add `--no-mmproj-offload`, drop DSpark; `--ctx-size 131072` (`--parallel 1` or `--parallel 2 --no-kv-unified`) | **`131072`** / **`65536`** | ~21.12 / ~21.06 GiB | ~2.88–2.94 GiB | Highest precision on 24 GB (`KLD 0.00925` / `96.06%`) |
| **`AD-Q5_K` Quality `1×64K` + DSpark** | `AD-Q5_K` + CPU `mmproj` + DSpark `n=3` | Swap to `AD-Q5_K`, add `--no-mmproj-offload`, `--ctx-size 65536 --parallel 1 --ubatch-size 512` | **`65536`** | ~21.16 GiB | ~2.84 GiB | Near-Q6 quality + DSpark speculative speed |

### Optional Swaps

- **Zero-VRAM vision (`--no-mmproj-offload`):** keeps the 610 MiB projector in system RAM (**0 MiB GPU VRAM** verified on build `12843`) — frees **~0.69 GiB (710 MiB)** of GPU VRAM+compute for tighter presets (`AD-Q5_K`, `2×128K`, `1×256K`) while keeping image input working.
- **Text-only:** drop `--mmproj` completely.
- **DSpark power/acceptance check:** If you want to A/B test `--spec-draft-n-max 5` vs. `3` on the 350 W RTX 3090, test `n=3` first — on our 300 W RTX PRO 6000 Max-Q, `n=3` actually beat `n=5` under heavy load while keeping power and verification overhead lower.
- **Censored weights:** swap `--model` to `~/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q4_K.gguf` (15.39 GiB) or Unsloth's `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` (16.42 GiB, adds +1.03 GiB to every estimate above). Avoid pairing Unsloth Q4 + `--lora` unless hot-swapping adapters (~29–31% decode penalty measured on Blackwell).

### Flag Reference

| Flag | Why |
| --- | --- |
| `--ctx-size 131072 --parallel 2 --no-kv-unified` | Two private **65,536-token** slots (`n_ctx_seq = 131072 / 2`). Eight full-attention passes at 131K total take **2.13 GiB** at `q8_0` (vs. 4.00 GiB at `f16`); 40 SWA passes (`1024 + 512 = 1536` cells × 2 streams) take ~255 MiB. `--no-kv-unified` keeps one slot from evicting the other |
| `--spec-type draft-dspark --spec-draft-n-max 3` | Mainline DSpark speculative decoding (PR `#32218`); adds **~1.80 GiB** VRAM at `131K / ubatch 512` (~1.54 GiB at `64K`, since the drafter allocates its own MTP KV cache) and measured +29–35% decode speedup on Ampere A100 |
| `--batch-size 512 --ubatch-size 512` | Full prefill throughput enabled by PR `#33063` indexed-bias CUDA Flash Attention on `sm_86`. Drop `--ubatch-size 256` if you want ~0.4–0.7 GiB extra Windows headroom |
| `--fit off` | Keeps `--ctx-size` pinned (prevents auto-shrinking context or DSpark fitting probe warnings) |
| `--n-gpu-layers all` `--n-gpu-layers-draft all` | Keeps all 24 physical layers (48 looped passes) and the DSpark drafter on GDDR6X |
| `--split-mode none` | Single GPU guard |
| `--load-mode` (default `auto`/`mmap`) | Fast on WSL2 ext4 (`~/AIML/models`). Never open GGUFs from `/mnt/c`. Add `--load-mode none` only if WSL2 `mmap` stalls |
| `--cache-ram` (default `8192` MiB) | Prompt cache lives in WSL2 system RAM (not VRAM). Add `--cache-ram 2048` or `--cache-ram 0` if WSL2 RAM is tight |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented debugging loops while leaving headroom for always-on thinking tokens. Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--cpu-moe` | Open [issue #32710](https://github.com/ggml-org/llama.cpp/issues/32710): offloading looped layers 6–17 experts to CPU returns NaN on CUDA. Not needed on 24 GB — everything fits on-GPU |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms per thinking block in Inkling 2. Use `"chat_template_kwargs": {"reasoning_effort": "low"}` per request instead |

## Confirm

Expected startup lines on build **12843** for the Primary `2 × 64K` + DSpark command:

```text
srv    load_model: initializing, n_slots = 2, n_ctx_slot = 65536, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dspark'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8080
```

Verification order on this card (since this guide is ⚠️ untested on RTX 3090 WSL2):
1. Check `nvidia-smi` inside WSL2 immediately after load (~21.1–21.5 GiB for Primary) **and** open **Windows Task Manager → Performance → GPU → Shared GPU memory** — confirm it stays near **0 GB** during inference (if it climbs, add `--no-mmproj-offload` or `--ubatch-size 256`).
2. Run one short decode and check `slot print_timing` (`prompt eval`, `eval` tok/s, and DSpark draft acceptance rate).
3. Start a fresh Pi session (WSL2 or Windows — loopback `127.0.0.1:8080` works from both) with a real `ls` / `read` tool turn.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`65536`** for the Primary `2 × 64K` command (and `AD-Q5_K 2×64K` / `1×64K`; use **`131072`** for `1×128K`, `2×128K`, or `AD-Q5_K 1×128K`; use **`262144`** for `1×256K`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Inside WSL2, save to `~/.pi/agent/models.json`; for native Windows Pi, save to `%USERPROFILE%\.pi\agent\models.json` with the same `baseUrl`. Restart Pi.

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
          "name": "Inkling 2 Mini Uncensored AD-Q4_K + DSpark (2x64k q8/q8) - RTX 3090",
          "contextWindow": 65536,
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

Inside WSL2:

```bash
PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi
```

Pi on Windows (PowerShell, from the same project directory — update `agentScanDirs` to your Windows path if running native Windows Pi):

```powershell
$env:PI_CODING_AGENT_DIR = "$PWD\.pi\agent"
pi
```

`/model` reloads `models.json` inside a running session.

## Multi-Agent Squad Scaling on RTX 3090 (`pi-subagents`)

This RTX 3090 runs the exact same reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — match `lanes` to your 2 private slots:
- **Primary (`2 × 64K` + DSpark `n=3`, ~21.13 GiB):** Pass **`lanes: ["architect", "correctness"]`** (or any 2-lane pair keeping `architect`). Keeps `architect`'s KV warm while overlapping `bash`/test waits at fast 936 GB/s GDDR6X + DSpark speed.
- **Deeper repo sessions (`2 × 128K`):** Drop DSpark on `AD-Q4_K` (~22.14 GiB) or swap to `AD-IQ4_XS` + `--no-mmproj-offload` + DSpark `n=3` (~21.71 GiB) to double each lane's window to **128K**.

## See Also

- This machine, LFM2.5: [Windows-RTX3090-LFM2.5-2.6B.md](Windows-RTX3090-LFM2.5-2.6B.md) · Bonsai 2: [Windows-RTX3090-Bonsai-2-27B.md](Windows-RTX3090-Bonsai-2-27B.md)
- Full `pi-subagents` Squad Blueprint skeleton & RTX PRO 5000 (48 GB) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- RTX PRO 6000 Max-Q (96 GB) tested pin: [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Windows WSL2 RTX 4090 (24 GB) Inkling 2 Mini: [Windows-RTX4090-Inkling-2-Mini.md](../Win-RTX4090-24GB/Windows-RTX4090-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on `master` build 12843 / `918fe468d`, verified `sm_86` CUDA FA indexed-bias & fusion dispatch: baked Uncensored `AD-Q4_K` + DSpark `n=3` + vision @ `2×64K`, `1×128K`/`2×128K`/`1×256K`/`AD-Q5_K`/`AD-IQ4_XS` presets, untested on RTX 3090 WSL2)

# ASUS GeForce RTX 5070 Ti (16 GB) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this card (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, `sm_120` CUDA buffer measurements on the same Blackwell build, and AtomicChat's Nov 26 quant ladder). Confirm load, `nvidia-smi` VRAM (and zero Windows Shared GPU memory spill), and first decode before a Pi tool turn.

**WSL2 + CUDA (`sm_120`).** ASUS GeForce RTX 5070 Ti (**GB203-300**, 8,960 CUDA cores, **16 GB GDDR7** / ~15.92 GiB product pool, 256-bit, **896 GB/s**, 300 W TDP, compute capability **12.0**). `nvidia-smi` inside WSL2 is the live VRAM reading — keep **~1.5–2.0 GiB** free for Windows WDDM/DWM desktop apps so CUDA never spills into slow Windows Shared GPU Memory over PCIe. One GPU; if this card is not index 0, set `CUDA_VISIBLE_DEVICES` to its index. Port **8080**. Before starting, `ss -ltn | grep ':8080'` should print nothing.

Paths: `~/AIML/models` and `~/GitHub/llama.cpp-inkling` (keep GGUFs inside WSL2 ext4, **never** under `/mnt/c`).

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 5070 Ti WSL2 (researched 2026-11-28; `sm_120` build **12843** / `918fe468d`) |
| **Weights (Primary — All-GPU)** | `~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf` (13.34 GB decimal, **12.42 GiB**; 4-bit hybrid alt: `AD-Q4_K` **15.39 GiB** or `AD-IQ4_XS` **14.04 GiB** with non-looped tail `-ot`; speed+DSpark alt: `AD-IQ3_XXS` **11.79 GiB**) |
| **Projector** | Optional `mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (0.60 GiB) with **`--no-mmproj-offload`** (**0 MiB GPU VRAM** — runs on CPU only when an image is attached) |
| **Context (Primary)** | `--ctx-size 65536`, `--parallel 1`, `--batch-size 512 --ubatch-size 256` (~**14.01 GiB** est. GPU VRAM, ~1.9 GiB headroom for Windows desktop; `ubatch 512` = ~14.20 GiB) |
| **Presets** | All-GPU + **DSpark `n=3`** (`1×32K` ~14.31 GiB on `AD-IQ3_S`, or `1×64K` ~14.52 GiB on `AD-IQ3_XXS`) · **4-Bit Hybrid Tail-Offload** (`AD-Q4_K` `1×64K` ~13.75 GiB, or `AD-IQ4_XS` `1×128K` / **`2×64K` squad** ~13.97 GiB; see [Presets](#16-gb-presets-all-gpu-dspark-and-4-bit-hybrid)) |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/GitHub/llama.cpp-inkling`, `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `CMAKE_CUDA_ARCHITECTURES="120"` |

## What Transfers from Our Tested Blackwell Cards — and What Changes on 16 GB WSL2

This RTX 5070 Ti shares the exact same **Blackwell `sm_120`** architecture and CUDA optimizations as our tested RTX PRO 5000 / 6000 Max-Q cards — just inside a **16 GB (~15.92 GiB)** Windows/WSL2 VRAM envelope:

1. **Build `12843` (`918fe468d`) doubles context capacity on 16 GB vs. the Nov 21 guide:**
   - **PR [#33063](https://github.com/ggml-org/llama.cpp/pull/33063)** (indexed-bias CUDA Flash Attention) eliminated Inkling 2's massive dense attention-bias compute buffer. Measured on `sm_120` build `12843`, total non-weight CUDA VRAM (`KV + compute + CUDA context`) is now only **0.89 GiB** at `1×32K / ub256`, **1.59 GiB** at `1×64K / ub256` (**1.78 GiB** at `ub512`), and **3.01 GiB** at `2×64K / ub256`.
   - **PR [#33060](https://github.com/ggml-org/llama.cpp/pull/33060) + [#33186](https://github.com/ggml-org/llama.cpp/pull/33186)** fuse Inkling 2's depth-mix, residual-mix, and looped projections on CUDA (~+30% decode on Blackwell).
   - **PR [#32218](https://github.com/ggml-org/llama.cpp/pull/32218)** adds mainline **DSpark** speculative decoding (`--spec-type draft-dspark`), which costs **+1.00 GiB** at `1×32K / ub256` and **+1.14 GiB** at `1×64K / ub256` with `--spec-draft-n-max 3`.
2. **Baked Uncensored `AD-IQ3_S` (12.42 GiB) replaces `UD-Q3_K_XL + --lora` as the Primary all-GPU pin:**
   - Runtime `--lora` adds **73 rank-1 adapter ops per token** across the 3 looped passes (**−29% to −31% decode** measured on Blackwell).
   - AtomicChat's baked **`Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf`** (**12.42 GiB**, KLD `0.0235` / top-1 `93.8%` vs. BF16) is **280 MiB smaller** than Unsloth's `UD-Q3_K_XL` (12.70 GiB), keeps attention, loop controllers, embeddings, and `output.weight` in **Q8_0** (no BF16 `output.weight` bandwidth penalty, no `--lora` tax), and fits **100% on-GPU** at **`1 × 64K`** (**~14.01 GiB** total, leaving ~1.9 GiB for Windows desktop).
3. **Architecture-aware 4-Bit Hybrid option (`-ot` non-looped tail offload) unlocks 4-bit quality, 128K context, or 2-lane squads on 16 GB:**
   - Inkling 2 Mini's 24 physical layers run as: `blk.0–5` (1×), **`blk.6–17` (3× looped core)**, `blk.18–23` (1×) = 48 passes.
   - Offloading **only** the 6 non-looped tail layers' MoE experts (`-ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU' --no-op-offload`) drops **3.44 GiB** on `AD-Q4_K` (measured on `sm_120` build `12843`) or **3.08 GiB** on `AD-IQ4_XS` (measured in AtomicChat's A10 benchmark, which only lost **11% decode speed**, `44.1 → 39.3 t/s`) because it leaves 100% of the 3×-looped core on GDDR7 and only touches 6 of 48 passes (12.5%)!
   - That lets a 16 GB RTX 5070 Ti run **4-bit `AD-Q4_K` @ `1×64K`** (~13.75 GiB), or **4-bit `AD-IQ4_XS` @ `1×128K` or `2×64K` squad** (~13.97 GiB), or **`AD-IQ4_XS` @ `1×64K` + DSpark `n=3`** (~13.69 GiB).
4. **Zero-VRAM Vision (`--no-mmproj-offload`) & `--n-predict 16384`:**
   - Adding `--mmproj ... --no-mmproj-offload` keeps the vision encoder in system RAM (**0 MiB GPU VRAM** verified on build `12843`) so text turns stay at full GDDR7 speed while screenshots still work.
   - Raised `--n-predict` / Pi `maxTokens` from `8192` → **`16384`** because Inkling 2 Mini always emits thinking tokens even at `reasoning_effort: "none"`.
5. **Windows WDDM Guardrail (no silent PCIe spill):**
   - In **NVIDIA Control Panel → Manage 3D Settings → CUDA - Sysmem Fallback Policy**, set **"Prefer No Sysmem Fallback"** (or watch Task Manager → GPU → *Shared GPU memory* stays near 0 GB). A silent spill to system RAM over PCIe will crater 896 GB/s GDDR7 decode down to ~10–15 t/s.

## Weights

Choose your track (all baked AtomicChat uncensored files come from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF); KLD / top-1 measured vs. original BF16):

1. **Primary (100% All-GPU, Best Balance) — Baked Uncensored `AD-IQ3_S`** (**12.42 GiB**, KLD `0.0235` / top-1 `93.8%`). Full GDDR7 speed at `1×64K` (~14.01 GiB) or `1×32K + DSpark n=3` (~14.31 GiB).
2. **All-GPU + DSpark `1×64K` Alternative — Baked Uncensored `AD-IQ3_XXS`** (**11.79 GiB**, KLD `0.0300` / top-1 `92.95%`). Saves 0.63 GiB vs. `AD-IQ3_S` so `1×64K + DSpark n=3` fits all-GPU (~14.52 GiB on a clean desktop).
3. **4-Bit Hybrid Quality / 128K / 2-Lane Squad Alternatives:**
   - **Baked Uncensored `AD-Q4_K`** (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`) with `-ot` tail offload (`blk.18–23`) → **11.95 GiB** on GPU (**~13.75 GiB** total at `1×64K / ub512`).
   - **Baked Uncensored `AD-IQ4_XS`** (**14.04 GiB**, KLD `0.0135` / top-1 `95.26%`) with `-ot` tail offload (`blk.18–23`) → **10.96 GiB** on GPU (**~13.69 GiB** at `1×64K + DSpark n=3`, **~13.97 GiB** at `1×128K` or `2×64K` squad).
4. **Optional — Censored Official Weights:** [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-IQ3_S.gguf`, 12.42 GiB, KLD `0.0205` / `94.2%`, or `AD-IQ4_XS` 13.97 GiB / `AD-Q4_K` 15.39 GiB) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file`, 12.70 GiB, rename `.gguf_file` → `.gguf` if desired). Original checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/AIML/models

# Primary (All-GPU): AtomicChat baked uncensored AD-IQ3_S + F16 vision projector (0 MiB GPU with --no-mmproj-offload)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional downloads (mainline 504 MB DSpark drafter, `AD-IQ4_XS` / `AD-Q4_K` for 4-bit hybrid tail-offload, or `AD-IQ3_XXS`):

```bash
# Optional: DSpark drafter + 4-bit hybrid AD-IQ4_XS (for 128K / 2x64K / 64K+DSpark)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional: 4-bit hybrid AD-Q4_K (best 4-bit quality at 1x64K) or lighter all-GPU AD-IQ3_XXS
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf \
  --local-dir ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Always use the **504 MB mainline-format DSpark drafter** (older 402 MB drafters fail on mainline with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)). `mmproj-Inkling-2-Mini-Uncensored-F16.gguf`, `mmproj-Inkling-2-Mini-F16.gguf`, and Unsloth's `mmproj-F16.gguf` hold identical vision weights.

## Build

Requires `ggml-org/llama.cpp` `master` at **build 12843 (`918fe468d`) or newer** (do not point at `llama-cpp-turboquant`) and **CUDA 12.8+** inside WSL2 (`nvcc --version`). Key CUDA Blackwell merges included: `#33063` (indexed-bias CUDA FA), `#33060` + `#33186` (fused Inkling 2 CUDA ops), and `#32218` (mainline DSpark).

```bash
cd ~/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

`"120"` is Blackwell GB203; CMake rewrites it to `120a` (confirm `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a` in configure output). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `no kernel image` means the `120a` rewrite did not happen; `unknown model architecture: 'inkling2_loop'` means the checkout is too old.

## Server

### Primary (100% All-GPU Daily Driver) — Baked `AD-IQ3_S` (`1 × 64K`, Zero-VRAM Vision)

Full GDDR7 speed (896 GB/s) with zero CPU offload, **65,536** context (2× the Nov 21 pin), and zero-VRAM CPU vision projector (**~14.01 GiB** estimated VRAM, leaving ~1.9 GiB for Windows WDDM/DWM):

```bash
cd ~/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf \
  --mmproj ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --no-mmproj-offload \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 \
  --batch-size 512 \
  --ubatch-size 256 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### 16 GB Presets (All-GPU, DSpark, and 4-Bit Hybrid)

All VRAM estimates below sum exact GGUF weights + **`sm_120` build `12843` measured CUDA non-weight allocations** (on 15.92 GiB / 16,303 MiB total GDDR7). Match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Weights + Placement | Key Flags (replace/add vs. Primary) | Pi `contextWindow` | Est. GPU VRAM | Headroom (15.92 GiB) | Best For |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **All-GPU 64K (Primary)** | `AD-IQ3_S` (all GPU) | `--ctx-size 65536 --parallel 1 --ubatch-size 256` | **`65536`** | ~14.01 GiB | ~1.91 GiB | Clean 100% GDDR7 speed, safe with Windows desktop apps (`ubatch 512` = ~14.20 GiB) |
| **All-GPU 32K + DSpark** | `AD-IQ3_S` + DSpark `n=3` (all GPU) | `--ctx-size 32768 --batch-size 256 --ubatch-size 256` + DSpark flags below | **`32768`** | ~14.31 GiB | ~1.61 GiB | Fastest solo tok/s on 16 GB when 32K context is enough |
| **All-GPU 64K + DSpark** | `AD-IQ3_XXS` + DSpark `n=3` (all GPU) | Swap model to `AD-IQ3_XXS`, `--ctx-size 65536 --ubatch-size 256` + DSpark flags | **`65536`** | ~14.52 GiB | ~1.40 GiB | Fast solo tok/s at 64K (keep Windows desktop light / display on iGPU) |
| **4-Bit Hybrid 64K** | `AD-Q4_K` + `-ot` tail `18–23` | Swap model to `AD-Q4_K`, `--ctx-size 65536 --ubatch-size 512` + `-ot` flags below | **`65536`** | ~13.75 GiB | ~2.17 GiB | Highest coding quality on 16 GB (4-bit `KLD 0.0115`, only 6/48 passes on CPU) |
| **4-Bit Hybrid 64K + DSpark** | `AD-IQ4_XS` + `-ot` tail `18–23` + DSpark `n=3` | Swap model to `AD-IQ4_XS`, `--ctx-size 65536 --ubatch-size 256` + `-ot` + DSpark | **`65536`** | ~13.69 GiB | ~2.23 GiB | 4-bit quality + speculative speedup + generous Windows desktop margin |
| **4-Bit Hybrid 128K Solo** | `AD-IQ4_XS` + `-ot` tail `18–23` | Swap model to `AD-IQ4_XS`, `--ctx-size 131072 --parallel 1 --ubatch-size 256` + `-ot` | **`131072`** | ~13.96 GiB | ~1.96 GiB | Deep single-session repo work at 128K context in 4-bit |
| **4-Bit Hybrid 2-Lane Squad** | `AD-IQ4_XS` + `-ot` tail `18–23` | Swap model to `AD-IQ4_XS`, `--ctx-size 131072 --parallel 2 --no-kv-unified --ubatch-size 256` + `-ot` | **`65536`** | ~13.97 GiB | ~1.95 GiB | **2 private 64K slots** for `pi-subagents` / 2-lane squads on 16 GB! |

### Ready-to-Paste Alternative Snippets

- **DSpark `n=3` add-on flags** (add to `AD-IQ3_S @ 32K`, `AD-IQ3_XXS @ 64K`, or `AD-IQ4_XS -ot @ 64K`):
  ```bash
  --model-draft ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --n-gpu-layers-draft all
  ```
- **4-Bit Hybrid non-looped tail offload flags** (offloads only the 6 single-pass tail layers `blk.18–23` — leaves 100% of the 3×-looped `blk.6–17` core and all attention/KV on GDDR7; quote the regex in bash!):
  ```bash
  -ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU' \
  --no-op-offload
  ```
- **Full 4-Bit Hybrid 2-Lane Squad command (`AD-IQ4_XS`, `2 × 64K`, ~13.97 GiB):**
  ```bash
  cd ~/GitHub/llama.cpp-inkling/build/bin

  ./llama-server \
    --model ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
    --mmproj ~/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
    --no-mmproj-offload \
    --alias inkling-2-mini \
    --host 127.0.0.1 --port 8080 \
    --ctx-size 131072 \
    --fit off \
    --n-gpu-layers all \
    --split-mode none \
    -ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU' \
    --no-op-offload \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --parallel 2 --no-kv-unified \
    --batch-size 512 \
    --ubatch-size 256 \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --n-predict 16384
  ```
- **Text-only:** drop `--mmproj` and `--no-mmproj-offload` (saves ~640 MB of system RAM, 0 MiB GPU VRAM).
- **Censored weights:** swap `--model` to `~/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ3_S.gguf` (12.42 GiB) or Unsloth's `Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file` (12.70 GiB, ~14.29 GiB at `1×64K / ub256`). Avoid pairing Unsloth Q3 + `--lora` unless hot-swapping adapters (~29–31% decode penalty measured on Blackwell).

### Flag Reference

| Flag | Why |
| --- | --- |
| `--no-mmproj-offload` | Keeps the 610 MiB vision projector in CPU RAM (**0 MiB GPU VRAM** verified on build `12843`). Vision only runs on turns where you attach an image |
| `--ctx-size 65536 --parallel 1` | One **65,536-token** slot. Eight full-attention passes at `q8_0` take **1.06 GiB** (vs. 2.00 GiB at `f16`); 40 SWA passes (`1024 + 256 = 1280` cells) take ~106 MiB. With PR `#33063` indexed-bias FA, total non-weight CUDA VRAM is only **1.59 GiB** (`ubatch 256`) |
| `--batch-size 512 --ubatch-size 256` | Keeps prefill compute buffer lean on 16 GB (saves ~190 MiB vs. `ubatch 512` without DSpark, ~590 MiB with DSpark) |
| `--fit off` | Keeps `--ctx-size` pinned instead of auto-shrinking context or triggering DSpark fitting probe warnings |
| `--n-gpu-layers all` | Offloads all 24 physical layers (48 looped passes) to GB203; when combined with `-ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU'`, only those 6 single-pass tail layers' experts stay on CPU |
| `--no-op-offload` | Used alongside `-ot` so host-resident tail experts execute on CPU without bouncing back to GPU VRAM |
| `--split-mode none` | Single GPU |
| `--load-mode` (default `auto`/`mmap`) | Fast on WSL2 ext4 (`~/AIML/models`). Never put GGUFs on `/mnt/c`. Add `--load-mode none` only if WSL2 `mmap` stalls on your machine |
| `--cache-ram` (default `8192` MiB) | Stored in WSL2 system RAM (not VRAM). If your Windows machine has 16–32 GB RAM (WSL2 defaults to 50% of host RAM), add `--cache-ram 2048` or `--cache-ram 0` |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented debugging loops while leaving headroom for always-on thinking tokens (`8192` can truncate long agent turns). Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms per thinking block in Inkling 2. Pass `"chat_template_kwargs": {"reasoning_effort": "low"}` per request instead |

## Confirm

Expected startup lines on build **12843** for the Primary `1 × 64K` command:

```text
srv    load_model: initializing, n_slots = 1, n_ctx_slot = 65536, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8080
```

Verification order on this machine (since this guide is ⚠️ untested on RTX 5070 Ti WSL2):
1. Check `nvidia-smi` inside WSL2 immediately after load (~14.0–14.3 GiB for Primary) **and** open **Windows Task Manager → Performance → GPU → Shared GPU memory** — confirm it stays near **0 GB** during prompt eval and decode (if it climbs, drop `--ctx-size 32768`, close GPU-accelerated browser tabs, or switch to the `AD-Q4_K` / `AD-IQ4_XS` `-ot` hybrid preset).
2. Run one short decode and check `slot print_timing` (`prompt eval` and `eval` tok/s). If using DSpark, confirm `adding speculative implementation 'draft-dspark'` and `- n_max=3` in the startup log.
3. Start a fresh Pi session (WSL2 or Windows — loopback `127.0.0.1:8080` is reachable from both) with a real `ls` / `read` tool turn.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`65536`** for the Primary `1×64K` command (and `AD-Q4_K 1×64K` or `AD-IQ4_XS 2×64K`; use `32768` for `AD-IQ3_S 1×32K + DSpark`, or `131072` for `AD-IQ4_XS 1×128K`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Inside WSL2, save to `~/.pi/agent/models.json`; for native Windows Pi, save to `%USERPROFILE%\.pi\agent\models.json` with the same `baseUrl`. Restart Pi.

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
          "name": "Inkling 2 Mini Uncensored AD-IQ3_S (64k q8/q8) - RTX 5070 Ti",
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

Write the JSON above to `.pi/agent/models.json` and write `.pi/agent/settings.json` (include `packages` or run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents` when using the `2×64K` squad preset):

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

## Multi-Agent Squad Scaling on RTX 5070 Ti (`pi-subagents`)

- **All-GPU Primary (`1 × 64K`):** Single-slot solo Pi session (subagent calls serialize behind the parent slot and evict KV).
- **4-Bit Hybrid 2-Lane Squad (`AD-IQ4_XS` + `-ot`, `2 × 64K`, ~13.97 GiB):** Runs the reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) with **`lanes: ["architect", "correctness"]`** (or any 2-lane pair keeping `architect`). Keeps `architect`'s KV warm while overlapping `bash`/test tool waits inside 16 GB VRAM.

## See Also

- Same card, native Ubuntu Pro sibling: [Ubuntu-RTX5070Ti-Inkling-2-Mini.md](Ubuntu-RTX5070Ti-Inkling-2-Mini.md)
- Full `pi-subagents` Squad Blueprint skeleton & RTX PRO 5000 (48 GB `sm_120`) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- RTX PRO 6000 Max-Q (96 GB `sm_120`) tested pin: [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Windows WSL2 RTX 4090 (24 GB) Inkling 2 Mini: [Windows-RTX4090-Inkling-2-Mini.md](../Win-RTX4090-24GB/Windows-RTX4090-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on `sm_120` build 12843 / `918fe468d`: baked Uncensored `AD-IQ3_S` @ `1×64K` all-GPU with `--no-mmproj-offload`, DSpark `n=3` presets, and 4-bit `AD-Q4_K`/`AD-IQ4_XS` non-looped tail `-ot` hybrid presets up to `1×128K` / `2×64K` squad, untested on RTX 5070 Ti WSL2)

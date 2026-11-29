# ASUS GeForce RTX 5070 Ti (16 GB, Ubuntu Pro) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this specific card (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, live Ubuntu Pro Blackwell `sm_120` CUDA buffer measurements on the same build, and live Ubuntu Pro desktop VRAM readings). Confirm load, `nvidia-smi` VRAM & throttle telemetry (`0x0`), and first decode before a VS Code / Cline or Pi turn.

**Native Ubuntu Pro Desktop + CUDA (`sm_120`), Single-GPU System.** ASUS GeForce RTX 5070 Ti (**GB203-300**, 8,960 CUDA cores, **16 GB GDDR7** / 16,303 MiB = **15.92 GiB** product pool, 256-bit, **896 GB/s**, 300 W TDP, compute capability **12.0**). Requires NVIDIA **Open Kernel Modules** (`nvidia-driver-570-open` / `580-open` / `595-open` — legacy proprietary modules do not support Blackwell) and **CUDA Toolkit 12.8+** (13.x recommended). Because this RTX 5070 Ti is the **only GPU driving the desktop**, budget **~1.5–2.2 GiB** of VRAM for GNOME/Wayland + VS Code (Electron GPU process alone takes ~450–600 MiB unless disabled) + browser tabs — keeping `llama-server` at **`≤ 13.7 GiB`** (~2.2–3.2 GiB headroom) prevents desktop OOMs and compositor lag. Port **8080**. Before starting, `ss -ltn | grep ':8080'` should print nothing.

Paths: `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-inkling`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested on RTX 5070 Ti (researched 2026-11-28; native Ubuntu Pro single-GPU desktop, `sm_120` build **12843** / `918fe468d`) |
| **Weights (Primary — 4-Bit Hybrid)** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` (16.53 GB decimal, **15.39 GiB** → **11.95 GiB** on GPU with `-ot` tail `blk.18–23`; more headroom / DSpark / 2-lane alt: `AD-IQ4_XS` **14.04 GiB** → **10.96 GiB** on GPU; 100% all-GPU alt: `AD-IQ3_XXS` **11.79 GiB**) |
| **Projector** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) with **`--no-mmproj-offload`** (**0 MiB GPU VRAM** — runs on CPU only when an image is attached) |
| **Context (Primary)** | `--ctx-size 65536`, `--parallel 1`, `--batch-size 512 --ubatch-size 256` (~**13.54 GiB** est. GPU VRAM, **~2.38 GiB free** for Ubuntu Pro desktop + VS Code + Cline + browser; `ubatch 512` = ~13.73 GiB) |
| **Presets** | **Max Desktop Headroom** (`AD-IQ4_XS -ot` `1×64K` ~12.74 GiB / **+3.18 GiB free**) · **4-Bit + DSpark `n=3`** (`AD-IQ4_XS -ot` `1×64K` ~13.69 GiB / +2.23 GiB free) · **All-GPU `1×64K`** (`AD-IQ3_XXS` ~13.38 GiB / +2.54 GiB free) · **4-Bit `1×128K` / `2×64K` squad** (`AD-IQ4_XS -ot` ~13.97 GiB / +1.95 GiB free; see [Presets](#single-gpu-desktop-presets-1592-gib-pool)) |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/Documents/GitHub/llama.cpp-inkling`, `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `CMAKE_CUDA_ARCHITECTURES="120"` |

## Engineering for a Single-GPU Ubuntu Pro Desktop (VS Code + Cline + Pi)

On a dedicated headless GPU (like our Ubuntu Pro RTX PRO 5000/6000 cards idling at 21–23 MiB), you can spend ~95% of VRAM on `llama-server`. On a **single-GPU Ubuntu Pro desktop** running GNOME/Wayland + VS Code + Cline + terminal + browser, the desktop itself routinely consumes **~1.5–2.2 GiB** of VRAM (for reference, our own Ubuntu Pro 16 GB desktop GPU sits at **2,178 MiB / 2.13 GiB** with GNOME + VS Code + terminal, with VS Code's Electron GPU process alone taking **485 MiB**). That drives five deliberate choices here:

1. **Why 4-Bit Hybrid `AD-Q4_K` (`-ot` tail `blk.18–23`) is the Primary instead of 3-bit all-GPU:**
   - **Cline** and **Pi** depend on clean JSON tool calls and exact SEARCH/REPLACE code diffs — **4-bit `AD-Q4_K`** (`KLD 0.0115` / top-1 `95.6%`) is noticeably more reliable on code edits than 3-bit `AD-IQ3_XXS` (`KLD 0.0300` / `92.95%`).
   - Inkling 2 Mini's 24 physical layers execute as `blk.0–5` (1×), **`blk.6–17` (3× looped core)**, and `blk.18–23` (1×) = 48 passes. Offloading **only** the 6 single-pass tail layers' MoE experts (`-ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU' --no-op-offload`) trims **3.44 GiB** of VRAM (measured on our Ubuntu Pro `sm_120` card; `3.08 GiB` on `AD-IQ4_XS`, costing only **−11% decode** in AtomicChat's benchmark) while keeping **100% of the 3×-looped core, all attention, and all 64K KV on 896 GB/s GDDR7**!
   - Result: **~13.54 GiB** total VRAM (**+2.38 GiB free** for GNOME + VS Code + Cline + browser) with zero `--lora` tax!
   - Want **>3 GiB** free for heavy browser/Electron multitasking? Swap to **`AD-IQ4_XS`** (**~12.74 GiB** @ `1×64K / ub512`, **+3.18 GiB free**!). Want **zero CPU offload**? Use **`AD-IQ3_XXS`** (**~13.38 GiB** @ `1×64K / ub256`, **+2.54 GiB free**!).
2. **64K context (`65536`) is the right floor for VS Code + Cline:**
   - Cline injects a large system prompt + tool definitions (~8K–15K tokens) before your workspace files and diff history even start. With build `12843`'s **PR [#33063](https://github.com/ggml-org/llama.cpp/pull/33063)** (indexed-bias CUDA Flash Attention), `1 × 64K` non-weight CUDA VRAM (`KV + compute + CUDA ctx`) is only **1.59 GiB** (`ubatch 256`) or **1.78 GiB** (`ubatch 512`).
3. **Full Blackwell `sm_120` build `12843` stack + zero silent PCIe spill:**
   - Inherits `#33060` + `#33186` fused Inkling 2 CUDA ops (~+30% decode on Blackwell), `#33063` indexed-bias FA, and `#32218` mainline **DSpark** (`+1.14 GiB` at `1×64K / ub256` with `n=3`, fitting cleanly on `AD-IQ4_XS -ot` at **~13.69 GiB** / **+2.23 GiB free**!).
   - Unlike Windows WDDM/WSL2, native Ubuntu Pro CUDA has **no silent Shared-GPU-Memory PCIe spill** — `cudaMalloc` fails fast if you over-allocate instead of silently slowing to 10 t/s.
4. **Zero-VRAM Vision (`--no-mmproj-offload`) & `--n-predict 16384`:**
   - `--mmproj ... --no-mmproj-offload` keeps the vision encoder in system RAM (**0 MiB GPU VRAM** verified on build `12843`) so screenshots still work in Cline/Pi without stealing 710 MiB from your desktop budget.
   - `--n-predict 16384` prevents mid-thought truncation (`finish_reason: length`) since Inkling 2 Mini always emits thinking tokens even at `reasoning_effort: "none"`.
5. **Reclaim ~500–900 MiB of desktop VRAM from VS Code & your browser (optional but huge on 16 GB!):**
   - Run VS Code with `code --disable-gpu` — or make it permanent via Command Palette (`Ctrl+Shift+P`) → **Preferences: Configure Runtime Arguments** (`~/.vscode/argv.json`) → add `"disable-hardware-acceleration": true` and restart VS Code. That frees **~450–600 MiB** of VRAM immediately!
   - Disabling hardware acceleration in Chrome/Firefox frees another **~200–400 MiB**, easily dropping total Ubuntu Pro desktop VRAM from ~2.1 GiB down to **~0.5–0.8 GiB** and unlocking `1×128K`, `2×64K` squads, or `AD-IQ3_S` all-GPU with room to spare.

## Ubuntu Pro Prerequisites (Blackwell `sm_120`)

Blackwell RTX 50-series GPUs **require** the **NVIDIA Open Kernel Modules** (`nvidia-driver-570-open`, `580-open`, or `595-open`; legacy closed kernel modules will not bind to GB203) and **CUDA Toolkit 12.8+** (13.x recommended). Enable *Above 4G Decoding* / *Re-Size BAR* in BIOS; if Secure Boot is on, enroll the MOK key during driver install.

```bash
# Verify open kernel driver (570+), CUDA toolkit (12.8+ / 13.x), and current desktop VRAM baseline
nvidia-smi
nvcc --version

# Check which desktop apps are currently holding VRAM before launching llama-server
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# Optional: enable persistence mode (keeps driver initialized across restarts)
sudo nvidia-smi -pm 1

# Optional: gentle power cap if the 300 W card runs loud/hot in a desktop case (e.g., 250 W)
# sudo nvidia-smi -pl 250
```

## Weights

All baked uncensored files come from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (KLD / top-1 measured vs. original BF16):

1. **Primary (Best Quality for Cline/Pi + 2.38 GiB Desktop Headroom) — Baked Uncensored `AD-Q4_K`** (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`). With `-ot` tail offload (`blk.18–23`), only **11.95 GiB** sits on GPU → **~13.54 GiB** total at `1×64K / ub256` (**+2.38 GiB free**).
2. **Max Desktop Headroom / DSpark / 128K / 2-Lane Squad Alternative — Baked Uncensored `AD-IQ4_XS`** (**14.04 GiB**, KLD `0.0135` / top-1 `95.26%`). With `-ot` tail offload (`blk.18–23`), only **10.96 GiB** sits on GPU → **~12.74 GiB** at `1×64K / ub512` (**+3.18 GiB free**), **~13.69 GiB** at `1×64K + DSpark n=3` (**+2.23 GiB free**), or **~13.97 GiB** at `1×128K` / `2×64K` squad (**+1.95 GiB free**).
3. **100% All-GPU Alternative (Zero CPU Offload) — Baked Uncensored `AD-IQ3_XXS`** (**11.79 GiB**, KLD `0.0300` / top-1 `92.95%`). Fits `1×64K / ub256` at **~13.38 GiB** (**+2.54 GiB free**) or `1×32K + DSpark n=3` at **~13.68 GiB** (**+2.24 GiB free**). (If you turn off VS Code/browser GPU acceleration, **`AD-IQ3_S`** **12.42 GiB**, KLD `0.0235` / `93.8%` also fits all-GPU at `1×64K / ub256`, **~14.01 GiB**.)
4. **Optional — Censored Official Weights:** [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q4_K.gguf` 15.39 GiB / `AD-IQ4_XS` 13.97 GiB / `AD-IQ3_XXS` 11.71 GiB) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file`, 12.70 GiB). Original checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/Documents/AIML/models

# Primary (4-bit hybrid AD-Q4_K + 0-VRAM CPU vision projector)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional downloads (`AD-IQ4_XS` + mainline 504 MB DSpark drafter for >3 GiB desktop headroom / 64K+DSpark / 128K / 2×64K, or 100% all-GPU `AD-IQ3_XXS`):

```bash
# Optional: AD-IQ4_XS (max desktop headroom, 64K+DSpark, 128K, 2x64K) + 504 MB DSpark drafter
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional: 100% all-GPU AD-IQ3_XXS (zero CPU offload, 2.54 GiB desktop headroom)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Always use the **504 MB mainline-format DSpark drafter** (older 402 MB drafters fail on mainline with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)). `mmproj-Inkling-2-Mini-Uncensored-F16.gguf`, `mmproj-Inkling-2-Mini-F16.gguf`, and Unsloth's `mmproj-F16.gguf` hold identical vision weights.

## Build

Requires `ggml-org/llama.cpp` `master` at **build 12843 (`918fe468d`) or newer** (do not point at `llama-cpp-turboquant`) and **CUDA 12.8+** (`nvcc --version`).

```bash
cd ~/Documents/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

`"120"` is Blackwell GB203; CMake rewrites it to **`120a`** (confirm `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a` in configure output). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `no kernel image` means the `120a` rewrite did not happen; `unknown model architecture: 'inkling2_loop'` means the checkout is too old.

## Server

### Primary (Single-GPU Desktop + VS Code + Cline Ready) — 4-Bit Hybrid `AD-Q4_K` (`1 × 64K`, Zero-VRAM Vision)

True **4-bit coding quality** (`KLD 0.0115` / `95.6%`), **65,536** context for Cline & Pi, zero-VRAM CPU vision, and only 6 single-pass tail layers (`blk.18–23`) on CPU (**~13.54 GiB** GPU VRAM, leaving **~2.38 GiB free** for GNOME + VS Code + Cline + browser):

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  --mmproj ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --no-mmproj-offload \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  -ot 'blk.(1[89]|2[0-3]).ffn_.*_exps=CPU' \
  --no-op-offload \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 \
  --batch-size 512 \
  --ubatch-size 256 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Single-GPU Desktop Presets (15.92 GiB Pool)

All VRAM estimates sum exact GGUF weights + **live Ubuntu Pro `sm_120` build `12843` CUDA non-weight allocations** (with `--no-mmproj-offload` = 0 MiB GPU VRAM). Match Cline / Pi `contextWindow` to `n_ctx_slot`:

| Preset | Weights + Placement | Key Flags (vs. Primary) | `contextWindow` | Est. GPU VRAM | Free for Desktop | Best For |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **4-Bit Hybrid 64K (Primary)** | `AD-Q4_K` + `-ot` `18–23` | `--ctx-size 65536 --parallel 1 --ubatch-size 256` | **`65536`** | ~13.54 GiB | **~2.38 GiB** | Best Cline/Pi code-edit accuracy (`KLD 0.0115`) with GNOME + VS Code + browser open (`ub512` = ~13.73 GiB) |
| **4-Bit Max Desktop Headroom** | `AD-IQ4_XS` + `-ot` `18–23` | Swap to `AD-IQ4_XS`, `--ctx-size 65536 --ubatch-size 512` | **`65536`** | ~12.74 GiB | **~3.18 GiB** | Heavy desktop multitasking (multiple VS Code windows + 30 browser tabs + GUI apps) at full `ub512` |
| **4-Bit 64K + DSpark `n=3`** | `AD-IQ4_XS` + `-ot` `18–23` + DSpark `n=3` | Swap to `AD-IQ4_XS`, `--ctx-size 65536 --ubatch-size 256` + DSpark flags | **`65536`** | ~13.69 GiB | **~2.23 GiB** | Fastest 4-bit solo tok/s for Cline/Pi while keeping >2.2 GiB for desktop |
| **All-GPU 64K (Zero CPU Offload)** | `AD-IQ3_XXS` (all GPU) | Swap to `AD-IQ3_XXS`, **drop `-ot` and `--no-op-offload`**, `--ctx-size 65536 --ubatch-size 256` | **`65536`** | ~13.38 GiB | **~2.54 GiB** | 100% GDDR7 speed with zero CPU offload (`ub512` = ~13.57 GiB / +2.35 GiB free) |
| **All-GPU 32K + DSpark `n=3`** | `AD-IQ3_XXS` + DSpark `n=3` (all GPU) | Swap to `AD-IQ3_XXS`, drop `-ot`/`--no-op-offload`, `--ctx-size 32768 --batch-size 256 --ubatch-size 256` + DSpark | **`32768`** | ~13.68 GiB | **~2.24 GiB** | Fastest all-GPU solo tok/s (better for Pi than Cline's larger system prompt) |
| **4-Bit 128K Solo (`code --disable-gpu`)** | `AD-IQ4_XS` + `-ot` `18–23` | Swap to `AD-IQ4_XS`, `--ctx-size 131072 --parallel 1 --ubatch-size 256` | **`131072`** | ~13.96 GiB | **~1.96 GiB** | Deep 128K Cline/Pi sessions (disable VS Code GPU acceleration to keep ~1.2+ GiB margin) |
| **4-Bit 2-Lane `64K` Squad (`code --disable-gpu`)** | `AD-IQ4_XS` + `-ot` `18–23` | Swap to `AD-IQ4_XS`, `--ctx-size 131072 --parallel 2 --no-kv-unified --ubatch-size 256` | **`65536`** | ~13.97 GiB | **~1.95 GiB** | 2 private 64K slots for `pi-subagents` or Cline + Pi simultaneously (disable VS Code GPU accel) |
| **All-GPU `AD-IQ3_S` 64K (`code --disable-gpu`)** | `AD-IQ3_S` (all GPU) | Swap to `AD-IQ3_S`, drop `-ot`/`--no-op-offload`, `--ctx-size 65536 --ubatch-size 256` | **`65536`** | ~14.01 GiB | **~1.91 GiB** | Higher-bit 3-bit all-GPU (`KLD 0.0235`) once VS Code/browser GPU accel is off |

### Ready-to-Paste Snippets

- **DSpark `n=3` add-on flags** (add to `AD-IQ4_XS -ot @ 64K` or `AD-IQ3_XXS all-GPU @ 32K`):
  ```bash
  --model-draft ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --n-gpu-layers-draft all
  ```
- **100% All-GPU `AD-IQ3_XXS` command (`1 × 64K`, ~13.38 GiB, +2.54 GiB desktop headroom):**
  ```bash
  cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

  ./llama-server \
    --model ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf \
    --mmproj ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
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
- **Text-only:** drop `--mmproj` and `--no-mmproj-offload` (saves ~640 MB of system RAM, 0 MiB GPU VRAM).
- **Censored weights:** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q4_K.gguf` (15.39 GiB) or `Inkling-2-Mini-AD-IQ4_XS.gguf` (13.97 GiB). Avoid pairing Unsloth GGUFs + `--lora` unless hot-swapping adapters (~29–31% decode penalty measured on Blackwell).

### Flag Reference

| Flag | Why |
| --- | --- |
| `-ot 'blk.(1[89]\|2[0-3]).ffn_.*_exps=CPU' --no-op-offload` | Offloads **only** the 6 single-pass tail layers' MoE experts to host RAM — leaves 100% of the 3×-looped `blk.6–17` core, all attention, and all KV on GDDR7. Drops **3.44 GiB** on `AD-Q4_K` (measured on `sm_120`) while touching only 6 of 48 passes (12.5%) |
| `--no-mmproj-offload` | Keeps the 610 MiB vision projector in system RAM (**0 MiB GPU VRAM** verified on build `12843`). Vision only runs on turns where you attach a screenshot |
| `--ctx-size 65536 --parallel 1` | One **65,536-token** slot (gives Cline's ~8–15K system prompt plenty of room). Eight full-attention passes at `q8_0` take **1.06 GiB** (vs. 2.00 GiB at `f16`); 40 SWA passes (`1024 + 256 = 1280` cells) take ~106 MiB. Total non-weight CUDA VRAM is only **1.59 GiB** (`ub256`) / **1.78 GiB** (`ub512`) |
| `--batch-size 512 --ubatch-size 256` | Keeps compute buffer ~190 MiB leaner than `ubatch 512` (~590 MiB leaner with DSpark) to protect single-GPU desktop VRAM |
| `--fit off` | Keeps `--ctx-size` pinned instead of auto-shrinking context or triggering DSpark fitting probe warnings |
| `--n-gpu-layers all` | Offloads all layers except those explicitly matched by `-ot` |
| `--split-mode none` | Single GPU guard |
| `--load-mode` (default `auto`/`mmap`) | Fast native Linux ext4 `mmap` |
| `--cache-ram` (default `8192` MiB) | Stored in Linux system RAM (not VRAM). Add `--cache-ram 2048` only if system RAM is ≤16 GB |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented debugging loops while leaving headroom for always-on thinking tokens. Matches Cline / Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--cpu-moe` | Open [issue #32710](https://github.com/ggml-org/llama.cpp/issues/32710): offloading looped layers `blk.6–17` experts to CPU returns NaN on CUDA. Only non-looped tail layers (`blk.18–23` via `-ot`) are safe |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms per thinking block in Inkling 2. Pass `"chat_template_kwargs": {"reasoning_effort": "low"}` per request instead |

## Confirm

Expected startup lines on build **12843** for the Primary `1 × 64K` command:

```text
srv    load_model: initializing, n_slots = 1, n_ctx_slot = 65536, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8080
```

Verification order on this Ubuntu Pro desktop (since this guide is ⚠️ untested on RTX 5070 Ti):
1. Open VS Code + your normal desktop apps **first**, then launch `llama-server` and check live VRAM, temperature, power draw, and throttle status:
   ```bash
   nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,clocks_event_reasons.active --format=csv
   ```
   Expect **~15,000–15,800 MiB** total (desktop + `llama-server`, staying under 16,303 MiB with zero OOM) and `clocks_event_reasons.active` = **`0x0000000000000000`**. If total VRAM is above ~15,800 MiB, disable VS Code GPU acceleration (`~/.vscode/argv.json`: `"disable-hardware-acceleration": true`) or switch to `AD-IQ4_XS` (**−0.99 GiB** VRAM).
2. Run one short decode and check `slot print_timing` (`prompt eval` and `eval` tok/s). If using DSpark, confirm `adding speculative implementation 'draft-dspark'` and `- n_max=3` in the startup log.
3. Run a real read/edit turn in **Cline** or **Pi**.

## VS Code + Cline Extension Setup

In VS Code → **Cline → Settings (API Provider)**:

| Setting | Value |
| --- | --- |
| **API Provider** | `OpenAI Compatible` |
| **Base URL** | `http://127.0.0.1:8080/v1` |
| **API Key** | `1337` (any non-empty placeholder) |
| **Model ID** | `inkling-2-mini` (must match `--alias`) |
| **Context Window Size** | `65536` (must match per-slot `n_ctx_slot`; use `131072` only on `1×128K`) |
| **Max Output Tokens** | `16384` (matches `--n-predict 16384`) |
| **Temperature** | `1.0` (official Inkling 2 Mini sampling; override Cline's default `0.0`) |
| **Supports Images** | Checked (handled at 0 MiB GPU VRAM via `--no-mmproj-offload`) |

> **VRAM tip for VS Code on a single-GPU box:** Press `Ctrl+Shift+P` → **Preferences: Configure Runtime Arguments** (`~/.vscode/argv.json`), add `"disable-hardware-acceleration": true`, and restart VS Code. This frees ~450–600 MiB of Electron GPU VRAM with virtually no impact on text editing.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`65536`** for the Primary `1×64K` command (and all `1×64K` / `2×64K` presets; use `32768` for `1×32K + DSpark`, or `131072` for `1×128K`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Save to `~/.pi/agent/models.json` and restart Pi.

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
          "name": "Inkling 2 Mini Uncensored AD-Q4_K Hybrid (64k q8/q8) - RTX 5070 Ti Ubuntu",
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

```bash
PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi
```

`/model` reloads `models.json` inside a running session.

## Multi-Agent Squad Scaling on RTX 5070 Ti Ubuntu Pro (`pi-subagents`)

- **Primary (`AD-Q4_K -ot`, `1 × 64K`, ~13.54 GiB):** Single-slot daily driver for VS Code + Cline or solo Pi with comfortable desktop headroom.
- **2-Lane `64K` Squad (`AD-IQ4_XS -ot`, `2 × 64K`, ~13.97 GiB — use with `"disable-hardware-acceleration": true` in VS Code):** Runs either **Cline + Pi side-by-side without KV eviction** or the reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) with **`lanes: ["architect", "correctness"]`**.

## See Also

- Same card, Windows WSL2 sibling: [Windows-RTX5070Ti-Inkling-2-Mini.md](Windows-RTX5070Ti-Inkling-2-Mini.md)
- Full `pi-subagents` Squad Blueprint skeleton & Ubuntu Pro RTX PRO 5000 (48 GB `sm_120`) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- Ubuntu Pro RTX PRO 6000 Max-Q (96 GB `sm_120`) tested pin: [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on native Ubuntu Pro single-GPU desktop, `sm_120` build 12843 / `918fe468d`: baked Uncensored 4-bit hybrid `AD-Q4_K` `-ot` tail `blk.18–23` @ `1×64K` with 2.38 GiB desktop/VS Code/Cline headroom, `AD-IQ4_XS` 3.18 GiB headroom / DSpark `n=3` / `2×64K` presets, and all-GPU `AD-IQ3_XXS` alt, untested on RTX 5070 Ti)

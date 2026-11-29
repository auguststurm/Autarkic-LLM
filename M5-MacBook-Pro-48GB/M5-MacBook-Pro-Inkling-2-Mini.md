# M5 MacBook Pro (48 GB) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this machine (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, M5 Max PR `#33034` & M1 Pro PR `#32808` Metal measurements, and CUDA Blackwell findings). Confirm load, Activity Monitor memory pressure, and first decode before a Pi tool turn.

**Metal, not CUDA.** Apple M5 MacBook Pro with **48 GB** unified memory (~**36 GiB** default macOS Metal `recommendedMaxWorkingSetSize` cap, shared with macOS and desktop apps). Supports both **M5 Pro** (up to 20-core GPU, **307 GB/s**) and **M5 Max** (32-core / **460 GB/s** or 40-core / **614 GB/s**), with **in-core Neural Accelerators** in every GPU core (`ggml-metal` enables the Metal 4 Tensor API `has_tensor = true` by default on M5/M6). `uname -m` prints `arm64`. Build on this Mac. Port **8080**. Before starting, `lsof -nP -iTCP:8080 -sTCP:LISTEN` should print nothing.

Paths: `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-inkling`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested (researched 2026-11-28; stock `master` build **12843** / `918fe468d`) |
| **Weights (Primary)** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q5_K.gguf` (19.16 GB decimal, **17.84 GiB**; lighter alt: `AD-Q4_K` **15.39 GiB**; higher-bit alt: `AD-Q6_K` **22.23 GiB**) |
| **Projector** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) |
| **Streams / Context (Stock `master`)** | `--ctx-size 262144`, `--parallel 2 --no-kv-unified` → **2 private slots × 131,072 (128K)**, **`--ubatch-size 256`** (~29.3 GiB est., ~6.7 GiB under macOS's ~36 GiB default wired cap) |
| **Post-PR `#32808` Upgrade** | Once Metal indexed-bias FA ([#32808](https://github.com/ggml-org/llama.cpp/pull/32808)) merges, restore `--ubatch-size 512` and scale to `2 × 256K`, `4 × 128K`, or `1 × 512K` (~28.4–28.7 GiB est., see [Presets](#parallel-stream-presets)) |
| **DSpark Drafter** | Optional A/B test (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.47 GiB, `--spec-draft-n-max 3`) — strong candidate on M5's Neural Accelerators, verify speedup locally |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `-DGGML_METAL=ON` |

## What Changes for a 48 GB M5 MacBook Pro

Compared to our tested Blackwell cards (48–96 GB dedicated VRAM) and the 64 GB M1 Max Studio, a **48 GB M5 laptop** has four specific engineering constraints and advantages:

1. **48 GB unified memory means ~36 GiB default Metal wired cap — so `AD-Q5_K` beats `AD-Q6_K` as the primary pin:**
   - macOS reserves ~25% of unified RAM for the OS, putting `recommendedMaxWorkingSetSize` at **~36 GiB** on a 48 GB MacBook Pro (12 GiB less than a 64 GB M1 Max Studio).
   - On stock `master` (build `12843`, before PR `#32808` merges), `AD-Q6_K` (22.23 GiB) at `2 × 128K / ubatch 256` lands at **~33.7 GiB** — only ~2.3 GiB under the 36 GiB cap with no room for optional DSpark or Metal allocator spikes.
   - AtomicChat's baked **`Inkling-2-Mini-Uncensored-AD-Q5_K.gguf`** (**17.84 GiB**, KLD `0.00925` / top-1 `96.07%` vs. BF16 — within `0.001` KLD of `AD-Q6_K`'s `0.00828` / `96.29%`) keeps `output.weight`, embeddings, attention, and loop controllers in **Q8_0** (no BF16 bandwidth tax, no `--lora` 73-op/token tax) while using `Q5_1` / `Q5_K` on experts. It saves **4.39 GiB** vs. `AD-Q6_K`, bringing `2 × 128K / ubatch 256` down to **~29.3 GiB** (~6.7 GiB below the 36 GiB default cap, ~18.7 GiB of total RAM free for macOS/IDE/Pi) — and improves decode speed on M5 Pro's 307 GB/s bus.
2. **CRITICAL — Metal still lacks indexed-bias Flash Attention on `master` (2026-11-28):**
   - Unlike CUDA (`#33063`), Metal's indexed-bias PR (**[#32808](https://github.com/ggml-org/llama.cpp/pull/32808)**) is **still OPEN** as of build `12843`. Until it merges, `build_attn_mha()` in `src/llama-graph.cpp` falls back to `dense_bias_mask()`, allocating `~12.8 GiB` at `128K / ubatch 512` (measured on M1 Pro in `#32808`, dropping 12× to `1.03 GiB` once indexed bias lands).
   - The previous guide's `--ctx-size 524288 --ubatch-size 512` pin asked for **~51 GiB** of compute buffer alone — guaranteed OOM on 48 GB.
   - **Fix on stock `master`:** Pin **`--ctx-size 262144 --parallel 2 --no-kv-unified --ubatch-size 256`** (`n_ctx_slot = 131,072`, dense bias **~6.4 GiB**, total **~29.3 GiB**). For a single 256K slot on stock `master`, use `--ubatch-size 128` (**~29.2 GiB**) so dense bias stays at ~6.4 GiB instead of ~12.8 GiB.
3. **M5 Neural Accelerators (`Metal 4 Tensor API`) make prefill & DSpark much stronger than on M1:**
   - In `ggml-metal-device.m`, **M5/M6** is the only Apple Silicon family with `has_tensor = true` enabled by default, using Apple's in-core GPU Neural Accelerators. In PR [#33034](https://github.com/ggml-org/llama.cpp/pull/33034), an **M5 Max** hit **1,052 t/s** `pp512`, **894 t/s** `pp2048`, and **50.0 t/s** `tg128` on `UD-Q4_K_XL` (before DSpark).
   - That extra matrix-compute headroom makes **DSpark (`--spec-draft-n-max 3`)** a strong A/B candidate on M5 — test it after your baseline load is green (`~30.8 GiB` with `AD-Q5_K` at `2 × 128K`, still inside the 36 GiB default cap).
   - **M5 escape hatch:** If an upstream Metal 4 tensor kernel ever throws a compute error on M5, prefix `GGML_METAL_TENSOR_DISABLE=1 ./llama-server ...` to fall back cleanly to `simdgroup_mm` without rebuilding.
4. **Output cap raised from `8192` → `16384`:**
   - Unlike Qwen3.6 with `--reasoning off`, Inkling 2 Mini **always emits thinking tokens** even at `reasoning_effort: "none"`, and thinking tokens count against `--n-predict`. Keeping `--n-predict 16384` / Pi `maxTokens: 16384` avoids mid-thought truncation (`finish_reason: length`) at zero VRAM cost while still stopping runaway debugging loops.

## Weights

1. **Primary — Baked Uncensored `AD-Q5_K`** from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (**17.84 GiB**, KLD `0.00925` / top-1 `96.07%` vs. BF16). Best fit for a 48 GB laptop's ~36 GiB default wired limit and M5 Pro's 307 GB/s bus.
2. **Ultra-Light / Battery Alternative — Baked Uncensored `AD-Q4_K`** from the same repo (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`). Saves another 2.45 GiB (~26.9 GiB at `2 × 128K`) and lets post-`#32808` `1 × 1M` fit inside the default 36 GiB wired cap without `sysctl`.
3. **Post-`#32808` Quality Alternative — Baked Uncensored `AD-Q6_K`** (**22.23 GiB**, KLD `0.00828` / top-1 `96.29%`). Tight on stock `master` (~33.7 GiB at `2 × 128K / ubatch 256`), comfortable once `#32808` lands (~32.9 GiB at `524288`).
4. **Optional — Censored Official Weights** from [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q5_K.gguf`, 17.76 GiB, KLD `0.0052` / top-1 `97.1%`) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, native NVFP4+BF16, 21.30 GiB). Original reference checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/Documents/AIML/models

# Primary: AtomicChat baked uncensored AD-Q5_K + F16 vision projector
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q5_K.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional downloads (lighter `AD-Q4_K` + mainline 504 MB DSpark drafter, or censored `AD-Q5_K`):

```bash
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional censored base weights (AtomicChat AD-Q5_K)
hf download AtomicChat/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-AD-Q5_K.gguf \
  mmproj-Inkling-2-Mini-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-GGUF
```

`mmproj-Inkling-2-Mini-Uncensored-F16.gguf`, `mmproj-Inkling-2-Mini-F16.gguf`, and Unsloth's `mmproj-F16.gguf` hold identical vision weights. For DSpark on mainline `llama.cpp`, always use the **504 MB mainline-format drafter** (older 402 MB drafters fail with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)).

## Build

Requires `ggml-org/llama.cpp` `master` at **build 12843 (`918fe468d`) or newer** (do not point at `llama-cpp-turboquant`). Key Metal merges included:
- **PR [#32947](https://github.com/ggml-org/llama.cpp/pull/32947):** chunked Metal command-buffer commits (cuts per-token CPU→GPU encoding stalls on Inkling 2's thousands of small ops).
- **PR [#33034](https://github.com/ggml-org/llama.cpp/pull/33034):** short mat-vec lane spreading for Inkling 2 depth mix (benchmarked on M5 Max: `pp512` 888 → 1,052 t/s, `pp2048` 771 → 894 t/s).
- **PR [#33217](https://github.com/ggml-org/llama.cpp/pull/33217) & [#33186](https://github.com/ggml-org/llama.cpp/pull/33186):** batch-independent Metal ADD chain fusion and `tau` expansion fix.
- **PR [#32218](https://github.com/ggml-org/llama.cpp/pull/32218):** mainline DSpark speculative decoding support.
- **Watch PR [#32808](https://github.com/ggml-org/llama.cpp/pull/32808):** already tested on M5 `fa_tensor`; once merged, pull & rebuild to drop the compute buffer ~12× and unlock the post-`#32808` presets below.

```bash
cd ~/Documents/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.logicalcpu)" --target llama-server llama-bench
```

On Apple, `GGML_METAL` and `GGML_METAL_EMBED_LIBRARY` default to `ON`; `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `unknown model architecture: 'inkling2_loop'` means the checkout is too old. Confirm the Metal device before launching:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin
./llama-server --list-devices
```

## Server

### Primary (Stock `master`) — 2-Lane Squad / Subagent Ready: Baked `AD-Q5_K` (`2 × 128K`)

Safe on stock `master` (build `12843`, before PR `#32808` merges): **2 private 131,072-token slots** at `--ubatch-size 256` (~29.3 GiB estimated Metal footprint, comfortably ~6.7 GiB under macOS's default ~36 GiB wired GPU cap with ~18.7 GiB of total RAM free for macOS and laptop apps).

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q5_K.gguf \
  --mmproj ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 262144 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 2 --no-kv-unified \
  --batch-size 512 \
  --ubatch-size 256 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel` (drop `--no-kv-unified` when switching to 1 slot), and `--ubatch-size` — and match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Build Requirement | Replace `--ctx-size` / `--parallel` / `--ubatch-size` with | Pi `contextWindow` | Est. GPU Memory (`AD-Q5_K`, no DSpark) | Best For |
| --- | --- | --- | ---: | ---: | --- |
| **2-Lane Squad (Primary)** | Stock `master` (b12843+) | `--ctx-size 262144 --parallel 2 --no-kv-unified --ubatch-size 256` | **`131072`** | ~29.3 GiB | Parent + `pi-subagents` (warm parent KV) or 2-lane squads; safe under 36 GiB cap |
| **1-Lane Solo 256K** | Stock `master` (b12843+) | `--ctx-size 262144 --parallel 1 --ubatch-size 128` | **`262144`** | ~29.2 GiB | Single deep Pi session on stock `master` (`ubatch 128` keeps dense bias at ~6.4 GiB) |
| **2-Lane 256K** | After PR `#32808` merges | `--ctx-size 524288 --parallel 2 --no-kv-unified --ubatch-size 512` | **`262144`** | ~28.5 GiB | Upgraded M5 48 GB daily driver once Metal indexed-bias FA lands |
| **4-Lane 128K** | After PR `#32808` merges | `--ctx-size 524288 --parallel 4 --no-kv-unified --ubatch-size 512` | **`131072`** | ~28.7 GiB | Full 4-lane `rust-squad` fan-out (best on M5 Max 460–614 GB/s; good tool-wait overlap on M5 Pro) |
| **1-Lane Solo 512K** | After PR `#32808` merges | `--ctx-size 524288 --parallel 1 --ubatch-size 512` | **`524288`** | ~28.4 GiB | Single deep session with half-million context, still ~7.6 GiB under default 36 GiB cap |
| **1-Lane Native 1M** | After PR `#32808` merges | `--ctx-size 1048576 --parallel 1 --ubatch-size 512` | **`1048576`** | ~37.1 GiB | Full native 1M solo window (use `AD-Q4_K` at ~34.6 GiB, or raise `wired_limit_mb` to 40 GiB) |

### Optional Alternatives & A/B Tests

- **Optional DSpark speculative decoding A/B test (`~+1.5 GiB`, ~30.8 GiB total at Primary `2 × 128K`):** M5's in-core Neural Accelerators give it much better verification compute than pre-M5 Macs. Once the baseline command decodes cleanly, A/B test adding these four flags and keep them if `temp=1.0` tok/s improves:
  ```bash
  --model-draft ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --n-gpu-layers-draft all
  ```
- **Lighter / faster decode (`AD-Q4_K`, 15.39 GiB):** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` (saves ~2.45 GiB from every estimate above — ~26.9 GiB at Primary, ~34.6 GiB at post-`#32808` `1 × 1M` without touching `sysctl`).
- **Higher precision (`AD-Q6_K`, 22.23 GiB):** adds +4.39 GiB (~33.7 GiB at stock-`master` `2 × 128K / ubatch 256` — drop `--ubatch-size` to `128` for ~30.5 GiB, or wait for `#32808` where `2 × 256K` sits at ~32.9 GiB).
- **Censored weights:** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q5_K.gguf` (17.76 GiB) or Unsloth's `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (21.30 GiB, native NVFP4+BF16). Avoid combining `UD-Q8_K_XL` + `--lora` unless hot-swapping adapters (~29–31% decode penalty measured on Blackwell).
- **Text-only:** drop `--mmproj` (~0.60 GiB saved).
- **macOS wired GPU memory cap (only needed if pushing past ~36 GiB, e.g., post-`#32808` `AD-Q5_K` @ `1 × 1M`):** macOS defaults Metal's `recommendedMaxWorkingSetSize` to ~75% of RAM (~36 GiB on 48 GB). To raise it temporarily until reboot (40 GiB wired, leaving 8 GiB for macOS — never set to `49152`/48 GiB or macOS can lock up): `sudo sysctl iogpu.wired_limit_mb=40960` (restore default with `sudo sysctl iogpu.wired_limit_mb=0`). Not needed for any 262K or post-`#32808` 512K `AD-Q5_K` preset.

### Flag Reference

| Flag | Why |
| --- | --- |
| `--ctx-size 262144 --parallel 2 --no-kv-unified` | Two private **131,072-token** slots (`n_ctx_seq = 262144 / 2`). Eight full-attention passes at 262K total take **4.25 GiB** at `q8_0` (vs. 8 GiB at `f16`); 40 SWA passes (`1024 + 256 = 1280` cells × 2 streams) take ~213 MiB. `--no-kv-unified` keeps one slot from evicting the other. Do not use `f8_e4m3` KV on Metal (aborts at load, [issue #32270](https://github.com/ggml-org/llama.cpp/issues/32270)) |
| `--batch-size 512 --ubatch-size 256` | Keeps prompt batches modest on a 48 GB laptop and halves the stock-`master` dense attention-bias buffer (`~12.8 GiB → ~6.4 GiB` at `128K` slot) until PR `#32808` merges |
| `--fit off` | Keeps `--ctx-size` pinned (prevents auto-shrinking context or DSpark fitting probe warnings) |
| `--n-gpu-layers all` | Keeps all 24 physical layers (48 looped passes) on the Metal GPU |
| `--split-mode none` | Single unified GPU |
| no `--load-mode none` | Keep default `mmap`: Metal maps weights zero-copy via `newBufferWithBytesNoCopy`. Passing `--load-mode none` copies 17.8 GiB weights into a second unified-RAM buffer |
| `--cache-ram` (default `8192` MiB) | Saved prompt caches draw from the same 48 GB unified pool (not pre-allocated at load). Add `--cache-ram 2048` or `--cache-ram 0` if Activity Monitor memory pressure turns yellow during laptop multitasking |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented debugging loops while leaving headroom for always-on thinking tokens (`8192` can truncate long agent turns). Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms per thinking block in Inkling 2. Use `"chat_template_kwargs": {"reasoning_effort": "low"}` per request instead |

## Confirm

Expected startup lines on build **12843** for the Primary `2 × 128K` command:

```text
srv    load_model: initializing, n_slots = 2, n_ctx_slot = 131072, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8080
```

Verification order on this Mac (since this guide is ⚠️ untested):
1. Confirm `llama-server` loads with no Metal allocation errors and **Activity Monitor → Memory** stays green (~30–32 GiB wired/app footprint). If testing optional DSpark (`n=3`), also expect `adding speculative implementation 'draft-dspark'` and `- n_max=3` in the startup log.
2. Run one short decode and check `slot print_timing` (`prompt eval` and `eval` tok/s), then A/B test optional DSpark (`n=3`) and/or `AD-Q4_K` on the same prompt.
3. Start a fresh Pi session with a real `ls` / `read` tool turn.

> **Metal recovery & M5 fallback notes:**
> - **Permanent `Compute error.` ([issue #32759](https://github.com/ggml-org/llama.cpp/issues/32759)):** If Metal hits a command-buffer or memory error during a run, `llama-server` stays stuck on `Compute error.` until restarted. Relaunch with lower pressure in order: `--ubatch-size 128` → `--cache-ram 0` → `AD-Q4_K`.
> - **M5 Metal 4 Tensor API escape hatch:** If an upstream Metal 4 tensor kernel misbehaves on M5, relaunch with `GGML_METAL_TENSOR_DISABLE=1 ./llama-server ...` to fall back cleanly to `simdgroup_mm`.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`131072`** for the Primary `2 × 128K` command (and post-`#32808` `4×128K`; `262144` for `1×256K` or post-`#32808` `2×256K`; `524288` for post-`#32808` `1×512K`; `1048576` for post-`#32808` `1×1M`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Save to `~/.pi/agent/models.json` and restart Pi.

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
          "name": "Inkling 2 Mini Uncensored AD-Q5_K (2x128k q8/q8) - M5 48GB",
          "contextWindow": 131072,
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
      "/Users/<user>/.pi/agent/skills/<your-squad>/agents"
    ]
  }
}
```

```bash
PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi
```

`/model` reloads `models.json` inside a running session.

## Multi-Agent Squad Scaling on M5 48 GB (`pi-subagents`)

This MacBook Pro runs the exact same reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — match `lanes` to your slot count:
- **Primary (`2 × 128K`):** Pass **`lanes: ["architect", "correctness"]`** (or any 2-lane pair keeping `architect`). Keeps `architect`'s KV cache hot for Phase 2 synthesis and overlaps `cargo`/`pytest`/`bash` waits without crowding 48 GB unified RAM.
- **After PR `#32808` merges:** Step up to **`2 × 256K`** (~28.5 GiB) on M5 Pro (307 GB/s), or **`4 × 128K`** (~28.7 GiB) on M5 Max (460–614 GB/s) to run all 4 specialist lanes concurrently on a laptop!

## See Also

- This machine, Qwen3.6 (tested): [M5-MacBook-Pro-Qwen3.6.md](M5-MacBook-Pro-Qwen3.6.md) · Qwen3.8: [M5-MacBook-Pro-Qwen3.8.md](M5-MacBook-Pro-Qwen3.8.md)
- Full `pi-subagents` Squad Blueprint skeleton & RTX PRO 5000 (48 GB) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- M1 Max Studio (64 GB) Metal pin: [M1-Max-Studio-Inkling-2-Mini.md](../M1-Max-Studio-64GB/M1-Max-Studio-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on build 12843 / `918fe468d`, Metal 4 / M5: baked Uncensored `AD-Q5_K` @ `2 × 128K`, `ubatch 256` safe for 36 GiB default wired cap pre-#32808, optional `AD-Q4_K`/`AD-Q6_K` & DSpark `n=3` A/B, untested)

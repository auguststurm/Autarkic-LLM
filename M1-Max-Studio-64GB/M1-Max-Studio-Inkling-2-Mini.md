# M1 Max Mac Studio (64 GB) — Inkling 2 Mini

> ⚠️ **Not yet tested** on this machine (researched 2026-11-28 against `llama.cpp` master `918fe468d` / build **12843**, PR `#32808` M1 Pro measurements, and CUDA Blackwell findings). Confirm load, Activity Monitor memory pressure, and first decode before a Pi tool turn.

**Metal.** Apple M1 Max in the 2022 Mac Studio: 10-core CPU, 24-core or 32-core GPU (pre-M5 `simdgroup_mm` / vec kernels, no Metal 4 Tensor API), **400 GB/s** unified memory, **64 GB** pool (~**48 GiB** default macOS Metal wired-memory cap). `uname -m` prints `arm64`. Build on this Mac. Port **8080**. Before starting, `lsof -nP -iTCP:8080 -sTCP:LISTEN` should print nothing.

Paths: `~/Documents/AIML/models` and `~/Documents/GitHub/llama.cpp-inkling`.

| Pin | Value |
| --- | --- |
| **Status** | ⚠️ Untested (researched 2026-11-28; stock `master` build **12843** / `918fe468d`) |
| **Weights (Primary)** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf` (23.87 GB decimal, **22.23 GiB**; faster/lighter alt: `AD-Q4_K`, **15.39 GiB**) |
| **Projector** | `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) |
| **Streams / Context (Stock `master`)** | `--ctx-size 262144`, `--parallel 2 --no-kv-unified` → **2 private slots × 131,072 (128K)**, **`--ubatch-size 256`** (~33.7 GiB est., safely under macOS's ~48 GiB default wired cap) |
| **Post-PR `#32808` Upgrade** | Once Metal indexed-bias FA ([#32808](https://github.com/ggml-org/llama.cpp/pull/32808)) merges, restore `--ubatch-size 512` and scale to `2 × 256K`, `4 × 128K`, or `1 × 1M` (see [Presets](#parallel-stream-presets)) |
| **DSpark Drafter** | Optional A/B test (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.47 GiB, `--spec-draft-n-max 3`) — verify speedup on M1 Max before keeping |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `ggml-org/llama.cpp` **master** (`918fe468d` / build **12843**+), `-DGGML_METAL=ON` |

## What Transfers from Blackwell — and What Changes on Apple Metal

This guide applies our verified workstation lessons while accounting for **four critical differences** between CUDA Blackwell (48–96 GB, 1.3–1.8 TB/s) and an M1 Max Mac Studio (64 GB unified, 400 GB/s, Metal):

1. **CRITICAL — Metal does NOT yet have indexed-bias Flash Attention on `master` (2026-11-28):**
   - CUDA got indexed-bias Flash Attention in PR `#33063` (Nov 26), which eliminated Inkling 2's massive dense attention-bias compute buffer.
   - The Metal equivalent (**PR [#32808](https://github.com/ggml-org/llama.cpp/pull/32808)**) is **still OPEN** as of build `12843` (`918fe468d`). Until it merges, Metal falls back to `dense_bias_mask()` in `src/llama-graph.cpp`, which allocates an F32/F16 `[n_kv, n_ubatch, 24 heads]` buffer that grows linearly with `n_ctx_slot × n_ubatch`.
   - On PR `#32808`, an **M1 Pro** benchmark measured that dense Metal compute buffer at **13,118 MiB (12.8 GiB)** at just `128K / ubatch 512` (dropping 12× to **1,057 MiB / 1.03 GiB** with indexed bias!). At the old guide's `1048576 / ubatch 512`, that dense buffer balloons past **~100 GiB** and **OOMs a 64 GB Mac immediately**.
   - **Fix on stock `master`:** Pin **`--ubatch-size 256`** and **`--ctx-size 262144 --parallel 2 --no-kv-unified`** (`n_ctx_slot = 131,072`). Halving `ubatch` cuts the dense buffer to **~6.4 GiB**, keeping total GPU memory around **~33.7 GiB** — well inside macOS's default **~48 GiB** Metal wired cap.
2. **Baked uncensored weights (`AD-Q6_K` or `AD-Q4_K`) beat `UD-Q8_K_XL + --lora` even harder at 400 GB/s:**
   - Runtime `--lora` executes **73 extra adapter ops per token** across the 3 looped passes (−29% to −31% decode on Blackwell).
   - Unsloth's `UD-Q8_K_XL` keeps layers 20–23, attention, and the 201K-vocab `output.weight` (~883 MiB read every token) in **BF16** — a heavy tax on a 400 GB/s memory bus.
   - AtomicChat's baked **`Inkling-2-Mini-Uncensored-AD-Q6_K.gguf`** (22.23 GiB, KLD `0.00828` / top-1 `96.29%`) keeps `output.weight`, attention, and `ffn_down_exps` in **Q8_0** (half the BF16 bandwidth) and `ffn_gate_up_exps` in **Q6_K**. If you want noticeably faster tok/s or lower memory pressure on 400 GB/s, **`AD-Q4_K`** (15.39 GiB, KLD `0.0115` / top-1 `95.6%`) saves another 6.84 GiB and cuts active expert bandwidth by ~30%.
3. **2 streams (`2 × 128K`), not 4 or 8:**
   - At 400 GB/s (~3.3×–4.5× lower bandwidth than RTX PRO 5000/6000), 4–8 simultaneous decode streams split per-stream speed too thin.
   - **`--parallel 2 --no-kv-unified`** hits the M1 Max sweet spot: keeps your parent Pi session's KV cache warm when spawning `pi-subagents`, overlaps `bash`/test/search tool waits, cuts the stock-`master` dense-bias buffer in half vs. `1 × 256K` (~6.4 GiB vs. ~12.8 GiB), and runs 2-lane squads (`lanes: ["architect", "correctness"]`) cleanly.
4. **DSpark is an optional A/B test on M1 Max, not an automatic default:**
   - Mainline build `12843` (`#32218`) supports `--spec-type draft-dspark` on Metal, and it gave massive gains on 300 W Blackwell GPUs.
   - However, M1 Max's 24/32-core pre-M5 GPU has far less parallel verification compute headroom than a discrete Blackwell card. Keep DSpark **off** for your first clean load, then A/B test `--spec-draft-n-max 3` (smaller verification batch) and only keep it if it improves your real `temp=1.0` decode speed.

## Weights

1. **Primary — Baked Uncensored `AD-Q6_K`** from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (**22.23 GiB**, KLD `0.00828` / top-1 `96.29%` vs. BF16). Best quality-per-byte without BF16 `output.weight` or `--lora` overhead.
2. **Speed / Headroom Alternative — Baked Uncensored `AD-Q4_K`** from the same repo (**15.39 GiB**, KLD `0.0115` / top-1 `95.6%`). Saves 6.84 GiB of unified memory and boosts bandwidth-bound decode on M1 Max's 400 GB/s bus.
3. **Optional — Censored Official Weights** from [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q6_K.gguf`, 22.16 GiB) or [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, native NVFP4+BF16, 21.30 GiB). Original reference checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p ~/Documents/AIML/models

# Primary: AtomicChat baked uncensored AD-Q6_K + F16 vision projector
# (Add Inkling-2-Mini-Uncensored-AD-Q4_K.gguf for faster 400 GB/s decode / extra RAM headroom,
#  and dspark-Inkling-2-Mini-Q8_0.gguf if you want to A/B test DSpark speculative decoding)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional downloads (faster `AD-Q4_K` + mainline 504 MB DSpark drafter, or censored `AD-Q6_K`):

```bash
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF

# Optional censored base weights (AtomicChat AD-Q6_K; or use unsloth/Inkling-2-Mini-GGUF Mainline_Support/)
hf download AtomicChat/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-AD-Q6_K.gguf \
  mmproj-Inkling-2-Mini-F16.gguf \
  --local-dir ~/Documents/AIML/models/Inkling-2-Mini-GGUF
```

`mmproj-Inkling-2-Mini-Uncensored-F16.gguf` and Unsloth's `mmproj-F16.gguf` hold identical vision weights. If testing DSpark on mainline `llama.cpp`, always use the **504 MB mainline-format drafter** (older 402 MB drafters fail with `markov_w1.weight has wrong shape`, [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)).

## Build

Requires `ggml-org/llama.cpp` `master` at **build 12843 (`918fe468d`) or newer**. Recent Metal merges specifically relevant to Inkling 2 Mini on Apple Silicon:
- **PR [#32947](https://github.com/ggml-org/llama.cpp/pull/32947):** chunked Metal command-buffer commits (cuts per-token CPU→GPU encoding stalls on Inkling 2's thousands of small ops).
- **PR [#33034](https://github.com/ggml-org/llama.cpp/pull/33034):** short mat-vec lane spreading for Inkling 2's depth-mix layers (+18% Metal prefill on M5 Max).
- **PR [#33217](https://github.com/ggml-org/llama.cpp/pull/33217) & [#33186](https://github.com/ggml-org/llama.cpp/pull/33186):** batch-independent Metal ADD chain fusion and `tau` expansion fix.
- **PR [#32218](https://github.com/ggml-org/llama.cpp/pull/32218):** mainline DSpark speculative decoding support.
- **Watch PR [#32808](https://github.com/ggml-org/llama.cpp/pull/32808):** once merged, pull & rebuild to shrink the Metal compute buffer ~12× and unlock the post-`#32808` presets below.

```bash
cd ~/Documents/GitHub
gh repo clone ggml-org/llama.cpp llama.cpp-inkling
cd llama.cpp-inkling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)" --target llama-server llama-bench
```

To update an existing checkout:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)" --target llama-server llama-bench
```

On Apple, `GGML_METAL` and `GGML_METAL_EMBED_LIBRARY` default to `ON`; `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. `unknown model architecture: 'inkling2_loop'` means the checkout is too old. Confirm the Metal device before launching:

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin
./llama-server --list-devices
```

## Server

### Primary (Stock `master`) — 2-Lane Squad / Subagent Ready: Baked `AD-Q6_K` (`2 × 128K`)

Safe on stock `master` (build `12843`, before PR `#32808` merges): **2 private 131,072-token slots** at `--ubatch-size 256` (~33.7 GiB estimated Metal footprint, comfortably under macOS's default ~48 GiB wired GPU limit).

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

./llama-server \
  --model ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  --mmproj ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 262144 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 2 --no-kv-unified \
  --ubatch-size 256 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, and `--ubatch-size` (and match Pi `models.json` `"contextWindow"` to `n_ctx_slot`):

| Preset | Build Requirement | Replace `--ctx-size` / `--parallel` / `--ubatch-size` with | Pi `contextWindow` | Est. GPU Memory (`AD-Q6_K`, no DSpark) | Best For |
| --- | --- | --- | ---: | ---: | --- |
| **2-Lane Squad (Primary)** | Stock `master` (b12843+) | `--ctx-size 262144 --parallel 2 --no-kv-unified --ubatch-size 256` | **`131072`** | ~33.7 GiB | Parent + `pi-subagents` (warm parent KV) or 2-lane squads; lowest compute buffer on stock `master` |
| **1-Lane Solo 256K** | Stock `master` (b12843+) | `--ctx-size 262144 --parallel 1 --ubatch-size 256` | **`262144`** | ~40.0 GiB | Single deep Pi session on stock `master` (fits default ~48 GiB wired cap) |
| **2-Lane 256K** | After PR `#32808` merges | `--ctx-size 524288 --parallel 2 --no-kv-unified --ubatch-size 512` | **`262144`** | ~33–34 GiB | Upgraded M1 Max daily driver once Metal indexed-bias FA lands |
| **4-Lane 128K** | After PR `#32808` merges | `--ctx-size 524288 --parallel 4 --no-kv-unified --ubatch-size 512` | **`131072`** | ~33–34 GiB | Full 4-lane `rust-squad` fan-out (slower per stream on 400 GB/s, strong tool-wait overlap) |
| **1-Lane Native 1M** | After PR `#32808` merges | `--ctx-size 1048576 --parallel 1 --ubatch-size 512` | **`1048576`** | ~41–42 GiB | Full native 1M solo window (near default ~48 GiB wired cap; see `wired_limit_mb` note below) |

### Optional Alternatives & A/B Tests

- **Faster decode / lower memory pressure (`AD-Q4_K`):** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` (**15.39 GiB** — cuts ~6.8 GiB from every estimate above and improves decode tok/s on 400 GB/s).
- **Optional DSpark speculative decoding A/B test:** add these four flags to the Primary command (adds ~0.47 GiB drafter weights + ~0.5–1 GiB drafter KV; benchmark against no-DSpark at `temp=1.0` and keep only if your M1 Max speeds up):
  ```bash
  --model-draft ~/Documents/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --n-gpu-layers-draft all
  ```
- **Censored weights:** swap `--model` to `~/Documents/AIML/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q6_K.gguf` (22.16 GiB, downloaded above) or Unsloth's `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (21.30 GiB, native NVFP4+BF16 — `ggml-metal` has native NVFP4 kernels). Avoid combining `UD-Q8_K_XL` + `--lora` unless hot-swapping adapters (~29–31% decode penalty measured on Blackwell).
- **Text-only:** drop `--mmproj` (~0.60 GiB saved).
- **macOS wired GPU memory cap (only if pushing past ~48 GiB, e.g., `1 × 1M` + desktop apps after `#32808`):** macOS defaults Metal's `recommendedMaxWorkingSetSize` to ~75% of RAM (~48 GiB on 64 GB). To raise it temporarily until reboot (54 GiB wired, leaving 10 GiB for macOS — never set it to 64 GiB/`65536` or macOS can lock up): `sudo sysctl iogpu.wired_limit_mb=55296` (restore default with `sudo sysctl iogpu.wired_limit_mb=0`). Not needed for the Primary `2 × 128K` (~33.7 GiB) or `1 × 256K` (~40.0 GiB) commands.

### Flag Reference

| Flag | Why |
| --- | --- |
| `--ctx-size 262144 --parallel 2 --no-kv-unified` | Two private **131,072-token** slots (`n_ctx_seq = 262144 / 2`). Eight full-attention passes at 262K total take **4.25 GiB** at `q8_0` (vs. 8 GiB at `f16`); 40 SWA passes (`1024 + 256 = 1280` cells × 2 streams) take ~213 MiB. `--no-kv-unified` keeps one slot from evicting the other. Do not use `f8_e4m3` KV on Metal (aborts at load, [issue #32270](https://github.com/ggml-org/llama.cpp/issues/32270)) |
| `--ubatch-size 256` | Required on stock `master` until PR `#32808` merges: halves the dense attention-bias compute buffer (`~12.8 GiB → ~6.4 GiB` at `128K` slot). Raise back to `512` once `#32808` lands |
| `--fit off` | Keeps `--ctx-size` pinned (prevents auto-shrinking context or DSpark fitting probe warnings) |
| `--n-gpu-layers all` | Keeps all 24 physical layers (48 looped passes) on the Metal GPU |
| `--split-mode none` | Single unified GPU |
| no `--load-mode none` | Keep default `mmap`: Metal maps weights zero-copy via `newBufferWithBytesNoCopy`. Passing `--load-mode none` copies 22.2 GiB weights into a second unified-RAM buffer |
| `--cache-ram` (default `8192` MiB) | Saved prompt caches draw from the same 64 GB unified pool (not pre-allocated at load). Add `--cache-ram 2048` or `--cache-ram 0` if Activity Monitor memory pressure turns yellow during heavy multitasking |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented tendency to loop while debugging. Matches Pi `maxTokens` |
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
1. Confirm `llama-server` loads with no Metal allocation errors and **Activity Monitor → Memory** stays green (~34–36 GiB wired/app footprint). If testing optional DSpark (`n=3`), also expect `adding speculative implementation 'draft-dspark'` and `- n_max=3` in the startup log.
2. Run one short decode and check `slot print_timing` (`prompt eval` and `eval` tok/s). If `AD-Q6_K` feels slow on your 24-core or 32-core M1 Max, A/B test `AD-Q4_K` and optional DSpark (`n=3`) on the same prompt.
3. Start a fresh Pi session with a real `ls` / `read` tool turn.

> **Metal recovery note ([issue #32759](https://github.com/ggml-org/llama.cpp/issues/32759)):** If Metal hits a command-buffer or memory allocation error during a run, `llama-server` stays stuck returning `Compute error.` until you restart it. Restart the server with lower memory pressure in order: `--ubatch-size 128` → `--cache-ram 0` → `AD-Q4_K`.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`131072`** for the Primary `2 × 128K` command (and post-`#32808` `4×128K`; `262144` for `1×256K` or post-`#32808` `2×256K`; `1048576` for post-`#32808` `1×1M`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Save to `~/.pi/agent/models.json` and restart Pi.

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
          "name": "Inkling 2 Mini Uncensored AD-Q6_K (2x128k q8/q8) - M1 Max",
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

## Multi-Agent Squad Scaling on M1 Max (`pi-subagents`)

This Mac runs the exact same reusable 5-phase **Multi-Agent Squad Blueprint** documented in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — just match the `lanes` count to your 2 slots:
- **Primary (`2 × 128K`):** Pass **`lanes: ["architect", "correctness"]`** (or any 2-lane pair keeping `architect`). Both analysis and cross-review phases run in parallel with zero queueing, `architect`'s KV cache stays warm for Phase 2 synthesis, and solo phases (`synthesize`, `implement`, `fix-pass`) get the full 400 GB/s bus.
- **After PR `#32808` merges:** You can raise context to **`2 × 256K`** (same 2-lane squad, double the headroom) or step up to **`4 × 128K`** if you want all 4 specialist lanes active simultaneously (lower per-stream tok/s at 400 GB/s, but full tool-wait overlap).

## See Also

- Full `pi-subagents` Squad Blueprint skeleton & RTX PRO 5000 (48 GB) tested pin: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- RTX PRO 6000 Max-Q (96 GB) tested pin (`4×512K`, `8×256K`, `2×1M`): [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (researched on build 12843 / `918fe468d`, Metal: baked Uncensored `AD-Q6_K` @ `2 × 128K`, `ubatch 256` safe for pre-#32808 dense bias, optional `AD-Q4_K` & DSpark `n=3` A/B, untested)

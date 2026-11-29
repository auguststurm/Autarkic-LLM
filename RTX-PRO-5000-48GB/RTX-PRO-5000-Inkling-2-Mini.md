# RTX PRO 5000 Blackwell (48 GB) — Inkling 2 Mini

> ✅ **Tested** on this card (2026-11-28, build **12843** / `918fe468d`). Primary command (**baked Uncensored `AD-Q6_K` + DSpark `n=5`**) loaded and decoded cleanly across **1, 2, and 4 concurrent streams** (`--ubatch-size 512`, `--fit off`) and passed live OpenAI `ls` tool calls under the 270 W cap (**67–71 °C**, zero thermal throttling).

GPU index **1**, NVIDIA RTX PRO 5000 Blackwell, **48935 MiB**, compute capability **12.0**, bus `00000000:21:00.0`, power cap **270 W** (already applied and persisted via `nvidia-rtx-pro-5000-power.service`). Port **8083**. Stop the Qwen server on 8081 before starting this one — both use GPU 1. Ports 8080–8082 belong to Forge Trinity on the other GPUs. Before starting, `ss -ltn | grep -E ':8083\b'` should print nothing and `nvidia-smi -i 00000000:21:00.0` should show GPU 1 idle (~21 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf` (23.87 GB decimal, **22.23 GiB**) |
| **Drafter (DSpark)** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (503.9 MB decimal, 0.47 GiB), `--spec-type draft-dspark --spec-draft-n-max 5` |
| **Projector** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) |
| **Streams / Context (Primary)** | `--ctx-size 524288`, `--parallel 4 --no-kv-unified` → **4 private slots × 131,072 (128K)** (**38,826 MiB / 37.9 GiB** VRAM, **9.9 GiB** headroom on 47.8 GiB; see [Stream Presets](#parallel-stream-presets) for `4×192K`, `2×256K`, `2×384K`, `1×512K`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/Documents/GitHub/llama.cpp-inkling/build/bin/llama-server`, build **12843** (`918fe468d`, CUDA 13.5, `sm_120a`) |

## Measured on This Card (RTX PRO 5000 48 GB @ 270 W)

Tested 2026-11-28 on `llama.cpp` build **12843** (`918fe468d`), `CUDA_VISIBLE_DEVICES=1`, `q8_0/q8_0` KV, `--ubatch-size 512`:

### Raw `llama-bench` (no LoRA, no DSpark, `pp512` / `tg128`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Quality vs original BF16 (AtomicChat eval) |
| --- | ---: | ---: | ---: | --- |
| **`Inkling-2-Mini-Uncensored-AD-Q6_K.gguf`** | **22.22 GiB** | **4,120.7** | **101.11** | KLD `0.00828` · top-1 `96.29%` (baked uncensored) |
| `Inkling-2-Mini-Uncensored-Q8_0.gguf` | 25.90 GiB | 4,338.5 | 96.89 | KLD `0.00812` · top-1 `96.39%` (baked uncensored) |
| `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` | 15.38 GiB | 4,384.0 | 99.15 | KLD `0.0115` · top-1 `95.6%` (baked uncensored) |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (Unsloth, censored) | 21.29 GiB | 5,448.6 | 86.19 | Native NVFP4 (L0–19 experts) + BF16 (L20–23, attn, output) |

### Live `llama-server` — Single-Stream Comparison (512-token code prompt + vision projector)

| Configuration | Context | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | ---: | --- |
| **Baked `Uncensored-AD-Q6_K` + DSpark (`n=5`)** | 524288 | 39,504 MiB | **169.7 t/s** *(at 262k)* | **118.3 t/s** *(34.3% acc)* | 265–271 W / 67–70 °C |
| Baked `Uncensored-Q8_0` + DSpark (`n=5`) | 524288 | 43,270 MiB | 150.3 t/s *(at 262k)* | 117.7 t/s *(36.9% acc)* | 260–270 W / 68–71 °C |
| Baked `Uncensored-AD-Q6_K` (no DSpark) | 262144 | 29,932 MiB | 99.4 t/s | — | 216 W / 60 °C |
| Baked `Uncensored-Q8_0` (no DSpark) | 262144 | 33,700 MiB | 95.5 t/s | — | 217 W / 62 °C |
| Unsloth `UD-Q8_K_XL` (censored, no LoRA) | 262144 | 28,560 MiB | 85.2 t/s | — | 200 W / 54 °C |
| Unsloth `UD-Q8_K_XL` + `--lora` (no DSpark) | 262144 | 28,620 MiB | **60.7 t/s** *(−29%)* | — | 171 W / 57 °C |
| Unsloth `UD-Q8_K_XL` + `--lora` + DSpark (`n=5`) | 262144 | 31,010 MiB | 113.9 t/s *(51.5% acc)* | — | 208 W / 68 °C |

### Live `llama-server` — Concurrent Streams (`AD-Q6_K` + DSpark `n=5`, `temp=1.0`, `--no-kv-unified`)

| Profile | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed |
| --- | --- | ---: | ---: | --- | ---: |
| **4-Lane Squad (Primary)** ✅ | `--ctx-size 524288 --parallel 4 --no-kv-unified` | **131,072** (128K) | **38,826 MiB** | **40–67 t/s** each *(118–170 t/s solo)* | **153.6 t/s** |
| **4-Lane Large Repo** ✅ | `--ctx-size 786432 --parallel 4 --no-kv-unified` | **196,608** (192K) | **45,540 MiB** | **40–51 t/s** each *(118–170 t/s solo)* | **152.4 t/s** |
| **2-Lane Duo / Research** ✅ | `--ctx-size 524288 --parallel 2 --no-kv-unified` | **262,144** (256K) | **38,886 MiB** | **60–64 t/s** each *(118–170 t/s solo)* | **112.9 t/s** |
| **2-Lane Extra Context** ✅ | `--ctx-size 786432 --parallel 2 --no-kv-unified` | **393,216** (384K) | **45,790 MiB** | **70–79 t/s** each *(118–170 t/s solo)* | **125.7 t/s** |
| **1-Lane Solo Deep Dive** ✅ | `--ctx-size 524288 --parallel 1` | **524,288** (512K) | **39,504 MiB** | **118.3 t/s** *(up to 169.7 t/s greedy)* | 118.3 t/s |

*(Why 4 slots use slightly less VRAM than 1 slot at the same 524288 total: the DSpark drafter sizes its own KV buffer to `n_ctx_slot`, so splitting 524288 across 4 slots saves ~0.66 GiB of drafter KV. Tested ceiling: `--ctx-size 1048576` OOMs on this 47.8 GiB / 48,935 MiB card with DSpark enabled because the combined target (~17 GiB) and DSpark drafter KV caches exceed free VRAM (`failed to create MTP context`).)*

**Why baked `AD-Q6_K` + DSpark (`n=5`) + `--parallel 4` wins on this 5000:**
1. **No LoRA runtime tax:** Applying `Inkling-2-Mini-Uncensored-LoRA.gguf` at runtime adds 49 rank-1 adapter matmuls per pass — across the 3 looped passes of layers 6–17, that's 73 extra adapter ops every token, cutting `UD-Q8_K_XL` decode by **29%** (`85.2 → 60.7 t/s`). Unless you actively hot-swap adapters, a baked uncensored GGUF is strictly faster.
2. **Faster Blackwell bandwidth than `UD-Q8_K_XL`:** Unsloth's `UD-Q8_K_XL` uses native NVFP4 for layers 0–19 experts but keeps layers 20–23, attention, and the 201K-vocab `output.weight` (~883 MiB / 926 MB read every token) in **BF16**. AtomicChat's `AD-Q6_K` keeps attention, loop controllers, embeddings, `output.weight`, and `ffn_down_exps` in **Q8_0** (half the BF16 bandwidth) and `ffn_gate_up_exps` in **Q6_K** — hitting **101.1 t/s** raw decode (beating both `Q8_0` at 96.9 t/s and `AD-Q4_K` at 99.2 t/s), staying within `0.00016` KLD of `Q8_0`, and saving **3.68 GiB** of VRAM.
3. **DSpark (`n=5`) is lossless speed:** Speculative decoding verifies every drafted token against the exact target model distribution; rejected tokens resample identically to running without a drafter. `n=5` beat both `n=3` and `n=7` on this card (**+19%** at `temp=1.0`, **+71%** greedy, **2.80×** the old `UD-Q8_K_XL + LoRA` setup).
4. **Why `--parallel 4 --no-kv-unified` saves real wall-clock time for agent teams:**
   - **Aggregate throughput climbs +30%** (`118 → 154 t/s`) because batching 4 decode streams amortizes reading the 22.2 GiB weights once per step across all 4 streams.
   - **Tool I/O overlap:** While Agent A waits on `cargo test`, `bash`, `rg`, or file I/O, Agents B/C/D keep GPU 1 saturated instead of idling.
   - **Hot KV cache across resumes:** With 4 private slots, a 4-lane analysis phase keeps the chair's (`architect`) KV cache warm in VRAM when Phase 2 resumes it — zero re-prefill.
   - **Zero penalty during solo phases:** Whenever only 1 agent is talking (synthesis, build, fix pass), it automatically gets the full **~118–170 t/s**.

## Weights

All files below are already under `/data/AIML/models` on this workstation.

1. **Primary — Baked Uncensored `AD-Q6_K` + DSpark** from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (22.23 GiB + 481 MiB drafter). Best speed, quality, and multi-slot VRAM headroom.
2. **Optional — Baked Uncensored `Q8_0` + DSpark** from the same repo (25.91 GiB). Virtually identical KLD (`0.00812` vs `0.00828`), +3.68 GiB more VRAM (**41.7 GiB** at `4 × 128K`, **42.3 GiB** at `1 × 512K`).
3. **Optional — Censored Official Weights** from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, native NVFP4+BF16, 21.30 GiB) or [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-AD-Q6_K.gguf`, 22.16 GiB). Original reference checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

```bash
mkdir -p /data/AIML/models

# Primary: AtomicChat baked uncensored AD-Q6_K + DSpark drafter + F16 vision projector
# (Add Inkling-2-Mini-Uncensored-Q8_0.gguf if you also want the pure Q8_0 file)
hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
  Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --local-dir /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF
```

Optional censored Unsloth files (only needed if you want unedited Thinking Machines weights or A/B testing with `--lora`):

```bash
hf download unsloth/Inkling-2-Mini-GGUF \
  Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file \
  Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file \
  mmproj-F16.gguf \
  --local-dir /data/AIML/models/Inkling-2-Mini-GGUF
```

`mmproj-Inkling-2-Mini-Uncensored-F16.gguf` and Unsloth's `mmproj-F16.gguf` hold identical vision weights. For DSpark on mainline `llama.cpp`, always use the **504 MB mainline-format drafter** (`AtomicChat`'s `dspark-Inkling-2-Mini-Q8_0.gguf` or Unsloth's `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`). Older 402 MB drafters fail to load with `markov_w1.weight has wrong shape` ([issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)).

## Build

Requires `ggml-org/llama.cpp` `master` at **build 12843 (`918fe468d`) or newer** for:
- **CUDA fused Inkling 2 ops** ([#33060](https://github.com/ggml-org/llama.cpp/pull/33060) + [#33186](https://github.com/ggml-org/llama.cpp/pull/33186)): cuts CUDA kernel launches per decode token from 5,745 → 2,584 on Blackwell (`sm_120`).
- **CUDA Flash Attention indexed bias** ([#33053](https://github.com/ggml-org/llama.cpp/pull/33053) + [#33063](https://github.com/ggml-org/llama.cpp/pull/33063)): removes the old 25,532 MiB (24.9 GiB) dense attention-bias compute buffer that previously forced `--ubatch-size 256` and `262144` max context.
- **Mainline Inkling 2 DSpark support** ([#32218](https://github.com/ggml-org/llama.cpp/pull/32218)).

Skip the build when `~/Documents/GitHub/llama.cpp-inkling/build/bin/llama-server --version` already prints build **12843** (`918fe468d`) or newer.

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

`"120"` targets Blackwell; CMake rewrites it to `120a` (`Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. This workstation builds with CUDA 13.5 (`nvcc` 13.5.37) on driver `595.99.02`. `no kernel image` means the arch rewrite did not happen; `unknown model architecture: 'inkling2_loop'` means the tree is too old.

## Power Limit (Already Applied on This Box)

GPU **1** (`00000000:21:00.0`, VBIOS `98.02.92.00.05`, legal range **250–300 W**) is already capped at **270 W** with persistence mode enabled via `/etc/systemd/system/nvidia-rtx-pro-5000-power.service`. Full systemd setup instructions live in [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md#power-limit).

Quick check before or during a run (always pass `-i 00000000:21:00.0` so you only query/touch GPU 1):

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,persistence_mode,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expected idle output: `1, NVIDIA RTX PRO 5000 Blackwell, Enabled, ~40, ~16 W, 270.00 W, 0x0000000000000001`.
Measured under DSpark decode on this card: **260–270.6 W**, **67–71 °C**, `clocks_event_reasons.active` = `0x0000000000000004` (gentle SW Power Cap only — zero thermal throttling). Without DSpark, decode sits around **200–217 W / 54–62 °C**.

> If `nvidia-smi` ever prints `Unable to determine the device handle for GPU1: 0000:21:00.0`, the card dropped off PCIe (`Xid 79`). Check `journalctl -k -b | grep -E 'NVRM: Xid|fallen off the bus'`. A full power cycle clears it; the watt cap does not.

## Server

Check `nvidia-smi` first. If the RTX PRO 5000 is no longer index 1, change `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` — that kills every server on this multi-GPU workstation.

### Primary — 4-Lane Squad: Baked Uncensored `AD-Q6_K` + DSpark (`4 × 128K`)

Tuned for 4-lane `pi-subagents` workflows (see [Multi-Agent Squad Blueprint](#multi-agent-squad-blueprint-pi-subagents) below): **4 private 131,072-token slots** in **37.9 GiB VRAM** (`38,826 MiB`, **9.9 GiB** headroom on this 47.8 GiB card), **~154 t/s aggregate** across 4 live lanes, and automatic **~118–170 t/s** during single-lane phases.

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

CUDA_VISIBLE_DEVICES=1 ./llama-server \
  --model /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  --model-draft /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 5 \
  --n-gpu-layers-draft all \
  --mmproj /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini-gpu1 \
  --host 127.0.0.1 --port 8083 \
  --ctx-size 524288 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

### Parallel Stream Presets

Swap only `--ctx-size` and `--parallel` (plus Pi `models.json` `"contextWindow"` to match `n_ctx_slot`) depending on your workload:

| Preset | Replace `--ctx-size` / `--parallel` with | Pi `contextWindow` | VRAM (`AD-Q6_K` + DSpark) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane Squad (Primary)** | `--ctx-size 524288 --parallel 4 --no-kv-unified` | **`131072`** | 37.9 GiB (`38,826 MiB`) | 4-lane `pi-subagents` squads (`rust-squad`), parallel reviews/refactors, max GPU efficiency |
| **4-Lane Large Repo** | `--ctx-size 786432 --parallel 4 --no-kv-unified` | **`196608`** | 44.5 GiB (`45,540 MiB`) | Same 4-lane squad when a large repo / verbose test log needs >128K per slot |
| **2-Lane Duo / Research** | `--ctx-size 524288 --parallel 2 --no-kv-unified` | **`262144`** | 38.0 GiB (`38,886 MiB`) | Parent + 1 specialist subagent, or 2-way `parallel()` workflows (`search-topic-research`) |
| **2-Lane Extra Context** | `--ctx-size 786432 --parallel 2 --no-kv-unified` | **`393216`** | 44.7 GiB (`45,790 MiB`) | 2-lane workflows with very large packs or monorepo contexts (>256K per slot) |
| **1-Lane Solo Deep Dive** | `--ctx-size 524288 --parallel 1` | **`524288`** | 38.6 GiB (`39,504 MiB`) | One interactive Pi session with no subagents and maximum 512K single-session context |

### Alternative Weights (Same Flags, Same Port 8083 & Alias)

- **Baked Uncensored `Q8_0` + DSpark:** swap `--model` to `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-Q8_0.gguf` — live-tested at `4 × 128K` (**41.7 GiB / `42,712 MiB`** VRAM, **41–57 t/s** per stream, **153.6 t/s** aggregate; **42.3 GiB / `43,270 MiB`** at `1 × 512K`). Keep `--ctx-size 524288` with `Q8_0` (`786432` would need ~48.3 GiB / ~49,400 MiB > 48,935 MiB).
- **Censored Original (Unsloth `UD-Q8_K_XL` NVFP4+BF16) + DSpark:** swap `--model` to `/data/AIML/models/Inkling-2-Mini-GGUF/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, `--model-draft` to `/data/AIML/models/Inkling-2-Mini-GGUF/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`, and `--mmproj` to `/data/AIML/models/Inkling-2-Mini-GGUF/mmproj-F16.gguf`. Adding `--lora /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-LoRA.gguf` works, but costs ~29% decode speed on `UD-Q8_K_XL` alone (`85.2 → 60.7 t/s`) and runs ~33–39% slower than baked `AD-Q6_K`.
- **Text-only:** drop `--mmproj` (~0.60 GiB saved). **Without DSpark:** drop `--model-draft`, `--spec-type`, `--spec-draft-n-max`, and `--n-gpu-layers-draft`.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=1` | GPU 1, RTX PRO 5000 Blackwell, 48935 MiB (47.8 GiB), CC 12.0, bus `00000000:21:00.0`, 270 W cap. Index 0 is the 16 GB desktop card |
| `--split-mode none` | Guard against accidental layer splitting across the other GPUs if the mask is ever dropped |
| `--fit off` | Keeps `--ctx-size` pinned and avoids the harmless `dflash requires ctx_other` probe warning during memory fitting |
| `--n-gpu-layers all` / `--n-gpu-layers-draft all` | Keeps all 24 physical layers (48 looped passes) and all DSpark drafter layers on GPU 1 |
| `--spec-type draft-dspark --spec-draft-n-max 5` | Speculative decoding with Thinking Machines' DSpark drafter (`block_size=8`). `n=5` beat `n=3` and `n=7` on this card (`+19%` at `temp=1.0`, `+71%` greedy) with zero quality loss |
| `--ctx-size 524288 --parallel 4 --no-kv-unified` | Total KV budget divided into **4 private slots of 131,072** (`n_ctx_seq = n_ctx / parallel`). `--no-kv-unified` prevents one long lane from evicting or failing sibling lanes |
| `--ubatch-size 512` | Restored to default 512 thanks to PR `#33053` + `#33063` (indexed-bias CUDA Flash Attention), which removed the old 25,532 MiB (24.9 GiB) compute buffer |
| `--cache-type-k q8_0 --cache-type-v q8_0` | Eight full-context layers (physical layers 5 and 23 once; looped layers 11 and 17 × 3 passes) at 524288 total take ~8.5 GiB at `q8_0` vs ~16 GiB at `f16`; the 40 sliding-window layers (`1024 + 512 = 1536` cells per stream) stay small |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented tendency to loop while debugging. Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor/GGUF sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms on each new thinking block in Inkling 2. Control reasoning per request with `"chat_template_kwargs": {"reasoning_effort": "low"}` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`); note `none` still does light reasoning and does not turn off the 3-pass layer loop |
| no `--cpu-moe` | Open [issue #32710](https://github.com/ggml-org/llama.cpp/issues/32710): CPU-offloaded looped experts 6–17 can NaN on CUDA. Everything stays on GPU 1 here |

## Confirm

Expected startup lines on build **12843** for the Primary `4 × 128K` command:

```text
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 131072, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dspark'
common_speculative_impl_draft_dflash: - n_max=5, n_min=0, p_min=0.00
common_speculative_impl_draft_dflash: - block_size=8, mask_token_id=0, n_extract=4
common_speculative_impl_draft_dspark: - sample_from_anchor=false, has_markov_context=true
init: DFlash target features via device buffer
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8083
```

After a run, confirm `slot print_timing` shows healthy `draft acceptance` (~25–54% depending on prompt entropy) and `nvidia-smi` shows GPU 1 at ~38,826 MiB (37.9 GiB) with GPU 0 unchanged.

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`131072`** for the Primary `4 × 128K` command (`196608` for `4×192K`, `262144` for `2×256K`, `393216` for `2×384K`, `524288` for `1×512K`). Never set `contextWindow` to the combined total `--ctx-size` when `--parallel > 1`. Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8083/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "inkling-2-mini-gpu1",
          "name": "Inkling 2 Mini Uncensored AD-Q6_K + DSpark (4x128k q8/q8) - RTX PRO 5000",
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

Write the JSON above to `.pi/agent/models.json` and write `.pi/agent/settings.json` (the `subagents` block is what `pi-subagents` children inherit — note `defaultModel` uses the `provider/id` form, and because `PI_CODING_AGENT_DIR` replaces `~/.pi/agent`, include `packages` or run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents`):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "inkling-2-mini-gpu1",
  "subagents": {
    "defaultModel": "llama-cpp/inkling-2-mini-gpu1",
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

## Multi-Agent Squad Blueprint (`pi-subagents`)

A reusable, hardware-adaptable skeleton extracted from the field-tested **Rust Squad** pattern. It turns a single local Inkling 2 Mini server into a 4-specialist engineering team using [`pi-subagents`](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md#core-stack) scripted workflows — designed specifically to keep prompts small, eliminate file-write collisions, overlap tool I/O, and play to a fast local MoE model's strengths.

### 1. Five-Phase Topology (Why It Matches `--parallel 4`)

```text
Phase 1: Parallel Analysis (4 streams)   ──►  [Architect] [Correctness] [Concurrency] [Performance]
                                                   │  (read-only, 200w cap each, cross-lane risk)
Phase 2: Synthesis (1 stream, RESUME)    ──►  [Architect resumed]  ◄── KV cache stays HOT in VRAM!
                                                   │  (1 unified plan, 400w cap, no code)
Phase 3: Implement + Gate (1 stream)     ──►  [Sole Writer / Builder] ──► Host-verified build/test gate
                                                   │  (only agent with edit/write tools, 250w cap)
Phase 4: Parallel Cross-Review (4 streams) ►  [Architect] [Correctness] [Concurrency] [Performance]
                                                   │  (read git diff, MUST/SHOULD/CONSIDER, 150w cap)
Phase 5: Fix Pass (1 stream, RESUME)     ──►  [Builder resumed] ──► Apply MUST/SHOULD, re-run gate
                                                   │  (one pass max — no infinite fix loops)
Parent Session                           ──►  Executive summary to operator (human reviews & commits)
```

- **Why Inkling 2 Mini thrives here:** Scoping each agent to one narrow charter + a 150–400 word cap avoids the long, unconstrained debugging loops Thinking Machines warns about, while the **sole-writer** rule prevents concurrent edit clobbering.
- **Why `--parallel 4 --no-kv-unified` shines:** Phases 1 and 4 fan out across all 4 slots (~154 t/s aggregate + full tool-wait overlap). Phase 2 resumes `architect` while its Phase-1 KV cache is still warm in VRAM, and Phases 2, 3, and 5 automatically run at full single-stream speed (~118–170 t/s).
- **Scaling to other hardware:** Keep the exact same skill files and only adjust the `lanes` array to match your GPU's `--parallel` slots:
  - **4 slots** (RTX PRO 5000 `4×128K`/`4×192K`, RTX PRO 6000 `4×512K`, DGX Spark `4×512K`): run all 4 lanes.
  - **2 slots** (`2×256K` or mid-VRAM GPUs): pass `lanes: ["architect", "correctness"]` (2 minimum, always keep `architect`).
  - **1 slot** (16–24 GB GPUs): use `mode: "review"` with 1–2 lanes or accept sequential phases.

### 2. Skill Directory Skeleton

Install under `~/.pi/agent/skills/<your-squad>/` and add its `agents/` folder to `subagents.agentScanDirs` in Pi settings (then `/reload` so `subagent({ action: "list", options: { search: "<your-squad>" } })` discovers all five agents):

```text
~/.pi/agent/skills/<your-squad>/
├── SKILL.md                    # Operator entrypoints (auto build / plan-first / review) & guardrails
├── squad.js                    # 5-phase scripted orchestrator (runs.all + runs.run + host gate)
└── agents/
    ├── <squad>-architect.md    # Read-only: module boundaries, API contracts, chairs synthesis
    ├── <squad>-correctness.md  # Read-only: invariants, error paths, edge cases, tests
    ├── <squad>-concurrency.md  # Read-only: async/locks/state/cancellation (or security/API for web)
    ├── <squad>-performance.md  # Read-only: allocations, hot paths, query/build cost
    └── <squad>-builder.md      # Sole writer: implements plan, passes host gate, runs fix pass
```

*(Adapt the 4 specialist lanes to any stack — e.g. for Python/TypeScript, swap `concurrency` for `security` or `types-api`, and swap the `cargo` gate for `ruff`/`pytest` or `tsc`/`vitest`.)*

### 3. Agent Frontmatter Pattern

Keep personas inside `agents/*.md` and **never hardcode `model`** — children inherit `subagents.defaultModel` from Pi so one squad works on any server/GPU.

**Read-only specialist lane (`agents/<squad>-architect.md`):**

```markdown
---
name: my-squad-architect
description: Architecture lane. Module boundaries, API contracts, dependency restraint; chairs synthesis
tools: read, grep, find, ls, bash
acceptanceRole: read-only
thinking: high
systemPromptMode: replace
inheritProjectContext: true
inheritSkills: false
---

You are the architect lane of a four-lane squad; sibling lanes cover correctness, concurrency, and performance in parallel.

Own structure: module boundaries, public interfaces, error design, and dependency restraint.
Cross-lane duty: always flag one concrete risk belonging to a sibling lane.

Rules: read real code before claiming anything; cite file:line. Never edit files. Plain text only, within the task's word cap.
```

**Sole writer (`agents/<squad>-builder.md`):**

```markdown
---
name: my-squad-builder
description: Implementation lane. Sole writer; implements the plan, passes the build/test gate, applies review findings
tools: read, grep, find, ls, bash, edit, write
acceptanceRole: writer
thinking: high
systemPromptMode: replace
inheritProjectContext: true
inheritSkills: false
---

You are the sole writer of the squad; the four read-only specialist lanes review your diff after every pass.

Standards: smallest clean change that satisfies the plan; no drive-by refactors. Before every handoff, run and pass the repo's format, lint, and test gate. On review findings, apply MUST and SHOULD, take CONSIDER only if trivial, and re-run the gate. Report changes per file:line, gate results, and deviations within the word cap. When a step defines a host-verified `acceptance` gate, end the final message with a complete fenced `acceptance-report` JSON block (`criteriaSatisfied` entries carrying `status`: `satisfied` | `not-satisfied` | `not-applicable`, plus `changedFiles`, `commandsRun`, `validationOutput`, `residualRisks`).
```

### 4. Minimal `squad.js` Orchestrator Skeleton

```javascript
// Scripted pi-subagents orchestrator skeleton.
// args: { task: string, context?: string, lanes?: string[], mode?: 'build'|'plan'|'review', plan?: string }
const LANES = ['architect', 'correctness', 'concurrency', 'performance'];
const AGENT = (id) => 'my-squad-' + id;

const task = String((args && args.task) || '').trim();
if (!task) throw new Error('args.task required: outcome + concrete done condition');
const ctx = args && args.context ? 'Context: ' + String(args.context).trim() + '. ' : '';
const mode = String((args && args.mode) || 'build');
if (!['build', 'plan', 'review'].includes(mode)) throw new Error('args.mode must be build, plan, or review');
const ids = (Array.isArray(args?.lanes) ? args.lanes : LANES).filter((id, i, a) => LANES.includes(id) && a.indexOf(id) === i);
if (ids.length < 1) throw new Error('args.lanes must include at least one valid lane');
if (mode !== 'review' && (ids.length < 2 || !ids.includes('architect'))) throw new Error('build/plan modes need architect + at least one sibling');

const textOf = (r, fb) => {
  const out = r && typeof r.output === 'string' ? r.output.trim() : '';
  if (!out) return fb;
  if (r.ok === false) {
    const err = r && typeof r.error === 'string' ? r.error.trim().slice(0, 200) : '';
    return out + '\n(child reported failure' + (err ? ': ' + err : '') + ')';
  }
  return out;
};
let plan = mode === 'build' ? String(args?.plan || '').trim() : '';
let implementation = '', fixPass = '', reviewsOut = {};

// Phase 1 + 2: Parallel analysis -> resume architect to synthesize ONE plan
if (mode !== 'review' && !plan) {
  const analyses = await runs.all(ids.map((id) => ({
    key: 'analyze-' + id, label: 'Analyze ' + id, agent: AGENT(id),
    task: `TASK: ${task} ${ctx}Lane-only constraints, risks, concrete recs, + 1 sibling-lane risk. Cap 200 words.`,
  })));
  const dossier = ids.map((id, i) => `--- ${id} ---\n${textOf(analyses[i], '(no analysis)')}`).join('\n');
  const arch = analyses[ids.indexOf('architect')];
  plan = textOf(await runs.run('synthesize', {
    label: 'Synthesize squad plan',
    ...(arch?.runId ? { resume: arch.runId } : { agent: AGENT('architect') }),
    task: `Lane analyses:\n${dossier}\nMerge into ONE plan: Approach (<=3 sentences), numbered Steps (files + done check), Open questions. Cap 400 words, no code.`,
  }), 'Synthesis failed.');
}

// Phase 3 + 4 + 5: Sole writer + host gate -> 4 parallel reviews -> 1 builder fix pass
if (mode === 'build') {
  const builder = await runs.run('implement', {
    label: 'Implement plan + run gate', agent: 'my-squad-builder',
    task: `Implement in order.\nPLAN:\n${plan}\n${ctx}Pass format/lint/test gate. Report per file:line + gate results. Cap 250 words.`,
    acceptance: {
      level: 'verified',
      // Swap these commands for your stack (Rust example shown; use pytest/ruff, tsc/vitest, go test, etc.)
      verify: [
        { id: 'fmt',    command: 'cargo fmt --check',          timeoutMs: 120000 },
        { id: 'lint',   command: 'cargo clippy -- -D warnings', timeoutMs: 600000 },
        { id: 'test',   command: 'cargo test',                  timeoutMs: 1200000 },
      ],
    },
  });
  implementation = textOf(builder, 'Implementation returned no summary.');

  const reviews = await runs.all(ids.map((id) => ({
    key: 'review-' + id, label: 'Review ' + id, agent: AGENT(id),
    task: `Review git diff strictly as your lane. TASK: ${task}\nBUILD REPORT:\n${implementation.slice(0, 2000)}\nOne-line findings prefixed MUST, SHOULD, or CONSIDER with file:line (or CLEAN). Cap 150 words.`,
  })));
  ids.forEach((id, i) => { reviewsOut[id] = textOf(reviews[i], '(no review)'); });

  if (builder?.runId) {
    const block = ids.map((id) => `--- ${id} ---\n${reviewsOut[id]}`).join('\n');
    fixPass = textOf(await runs.run('fix-pass', {
      resume: builder.runId, label: 'Fix pass',
      task: `Review findings:\n${block.slice(0, 2600)}\nApply MUST and SHOULD (CONSIDER only if trivial). Re-run gate. Report per finding + residual risk. Cap 150 words.`,
    }), 'Fix pass returned no summary.');
  }
}

// Review-only mode (cheap 4-lane audit of any working-tree diff)
if (mode === 'review') {
  const reviews = await runs.all(ids.map((id) => ({
    key: 'review-' + id, label: 'Review ' + id, agent: AGENT(id),
    task: `Review git diff strictly as your lane. TASK: ${task} ${ctx}Prefix MUST, SHOULD, or CONSIDER with file:line (or CLEAN). Cap 150 words.`,
  })));
  ids.forEach((id, i) => { reviewsOut[id] = textOf(reviews[i], '(no review)'); });
}

const openMustFindings = [];
for (const id of ids) {
  for (const line of (reviewsOut[id] || '').match(/^\s*(?:[-*]\s*)?MUST\b.*$/gm) || []) {
    openMustFindings.push(id + ': ' + line.slice(0, 180));
  }
}

return { mode, lanes: ids, plan: plan.slice(0, 2800), implementation: implementation.slice(0, 1800), reviews: reviewsOut, fixPass: fixPass.slice(0, 1200), openMustFindings };
```

### 5. Operational Guardrails (Lessons Learned in Production)

- **Always pass `cwd` (absolute repo root) and full `task`:** Host acceptance legs inherit `cwd`; omitting it runs format/test gates in the wrong directory.
- **Pin repo state before dispatch:** Run `git status` right before launching and include the current branch/state in `args.context` so all 4 analysis lanes read the same tree.
- **Plan-first for nontrivial work:** Run `mode: "plan"` (5 children), review the approach, then launch `mode: "build"` passing the approved text in `args.plan` (skips Phase 1–2: only 6 children instead of 11).
- **Name missing coverage honestly:** If a child fails or returns `(no review)`, report that lane as missing coverage rather than assuming zero findings. Never auto-commit — leave `git commit` to the operator.
- **Validate once per script edit:** Run `subagent({ action: "validate", workflow: "<skill dir>/squad.js" })` before launching after changing `squad.js`.

## See Also

- Same model on the RTX PRO 6000s (96 GB): [Dual-RTX6000-Inkling-2-Mini.md](../Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md)
- Qwen3.8 on this card + full 270 W systemd unit: [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (build 12843 / `918fe468d`: baked Uncensored `AD-Q6_K` + DSpark `n=5`, Primary `4 × 128K` squad mode + stream presets + reusable `pi-subagents` squad blueprint, tested on GPU 1)

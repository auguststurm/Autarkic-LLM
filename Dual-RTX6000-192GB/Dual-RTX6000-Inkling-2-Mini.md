# RTX PRO 6000 Blackwell Max-Q (96 GB) — Inkling 2 Mini

> ✅ **Tested** on GPU 2 (2026-11-28, build **12843** / `918fe468d`). Primary command (**baked Uncensored `AD-Q6_K` + DSpark `n=3`**, **`4 × 512K`**) and presets up to **`8 × 256K`** (**228.7 t/s** aggregate) and **`2 × 1M`** (full native 1M context × 2) loaded, decoded, and passed live OpenAI `ls` tool calls cleanly at **35–38 °C** (300 W Max-Q default limit, zero thermal throttling).

This guide targets **one** RTX PRO 6000 Blackwell Max-Q Workstation Edition on Forge: GPU index **2**, **97,887 MiB (95.6 GiB)**, compute capability **12.0**, bus `00000000:C1:00.0`, VBIOS `98.02.6A.00.03`, default/active power limit **300 W** (legal range 250–325 W — no custom power-cap unit needed). Port **8084**, alias `inkling-2-mini-gpu2`.

To mirror on the second 6000 (index **3**, bus `00000000:E1:00.0`, same 97,887 MiB), use the same command with `CUDA_VISIBLE_DEVICES=3`, `--port 8085`, and `--alias inkling-2-mini-gpu3`. Index 0 is the 16 GB desktop card; index 1 is the RTX PRO 5000 (port 8083). Stop any Qwen3.8 or Forge Trinity server using GPU 2 first. Before starting, `ss -ltn | grep -E ':8084\b'` should print nothing and `nvidia-smi -i 00000000:C1:00.0` should show GPU 2 idle (~23 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf` (23.87 GB decimal, **22.23 GiB**) |
| **Drafter (DSpark)** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (503.9 MB decimal, 0.47 GiB), `--spec-type draft-dspark --spec-draft-n-max 3` |
| **Projector** | `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf` (639 MB decimal, 0.60 GiB) |
| **Streams / Context (Primary)** | `--ctx-size 2097152`, `--parallel 4 --no-kv-unified` → **4 private slots × 524,288 (512K)** (**78,720 MiB / 76.9 GiB** VRAM, **18.7 GiB** headroom on 95.6 GiB; see [Stream Presets](#parallel-stream-presets) for `8×256K`, `2×1M`, `1×1M`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` |
| **Output** | `--n-predict 16384` |
| **Sampling** | temp **1.0** · top_p **1.0** · top_k **0** · min_p **0.0** |
| **Binary** | `~/Documents/GitHub/llama.cpp-inkling/build/bin/llama-server`, build **12843** (`918fe468d`, CUDA 13.5, `sm_120a`) |

## What Changes vs. the RTX PRO 5000 (48 GB)

Doubling VRAM from **47.8 GiB** to **95.6 GiB** and moving to the wider 512-bit GB202 Max-Q die (300 W) changes three concrete pins — do not blindly copy the 5000's flags:

1. **DSpark `n_max` drops from `5` → `3`:** On the 6000 Max-Q, `--spec-draft-n-max 3` beat `n=5` and `n=7` across single-stream (**192.3 vs. 180.1 t/s** greedy; **159.4 vs. 131.1 t/s** at `temp=1.0`), 4-stream `Q8_0` (**186.0 vs. 168.7 t/s**), and 8-stream `AD-Q6_K` (**228.7 vs. 190.1 t/s**, **+20%**). Verifying 4 tokens per step (`n=3`) stays completely under the 300 W Max-Q power limit (**256 W**, `0x0` zero throttle) with higher draft acceptance, whereas `n=5`/`n=7` hit `0x4` (SW Power Cap) and burn FLOPs verifying low-probability tail tokens.
2. **4× deeper context per squad lane (`4 × 512K`):** Each of the 4 parallel squad lanes gets **524,288 tokens** (vs. `131,072` on the 5000) in **76.9 GiB** with **18.7 GiB** free — and pure **`Q8_0`** also fits every 2M-total preset (`4×512K`, `8×256K`, `2×1M`) with 13.5–15.2 GiB free.
3. **Unlocks full native 1M (`1,048,576`) context and 8-agent swarms:** One 6000 Max-Q runs **`2 × 1M`** (two simultaneous agents at full 1M context, **90–104 t/s** each), **`1 × 1M`** solo (**53.2 GiB**), or **`8 × 256K`** (**8 simultaneous agents** at **228.7 t/s aggregate**).

## Measured on This Card (GPU 2, RTX PRO 6000 Max-Q @ 300 W)

Tested 2026-11-28 on `llama.cpp` build **12843** (`918fe468d`), `CUDA_VISIBLE_DEVICES=2`, `q8_0/q8_0` KV, `--ubatch-size 512`:

### Raw `llama-bench` (no LoRA, no DSpark, `pp512` / `tg128`)

| File | Size | `pp512` (t/s) | `tg128` (t/s) | Quality vs original BF16 (AtomicChat eval) |
| --- | ---: | ---: | ---: | --- |
| **`Inkling-2-Mini-Uncensored-AD-Q6_K.gguf`** | **22.22 GiB** | **5,113.3** | **106.48** | KLD `0.00828` · top-1 `96.29%` (baked uncensored) |
| `Inkling-2-Mini-Uncensored-Q8_0.gguf` | 25.90 GiB | 5,340.1 | 103.44 | KLD `0.00812` · top-1 `96.39%` (baked uncensored) |
| `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` | 15.38 GiB | 5,354.6 | 101.65 | KLD `0.0115` · top-1 `95.6%` (baked uncensored) |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf_file` (Unsloth, censored) | 21.29 GiB | 6,618.2 | 92.34 | Native NVFP4 (L0–19 experts) + BF16 (L20–23, attn, output) |

### Live `llama-server` — Single-Stream Comparison (`524288` ctx, 512-token code prompt + vision projector)

| Configuration | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | --- |
| **`Uncensored-AD-Q6_K` + DSpark (`n=3`)** ✅ **Fastest** | 39,868 MiB (38.9 GiB) | **192.3 t/s** *(65.8% acc)* | **159.4 t/s** *(62.5% acc)* | **256 W / 36 °C** *(0x0)* |
| `Uncensored-AD-Q6_K` + DSpark (`n=5`) | 39,876 MiB (38.9 GiB) | 180.1 t/s *(47.4% acc)* | 131.1 t/s *(34.9% acc)* | 269 W / 37 °C *(0x4)* |
| `Uncensored-AD-Q6_K` + DSpark (`n=7`) | 39,882 MiB (38.9 GiB) | 169.8 t/s *(38.1% acc)* | 131.4 t/s *(31.6% acc)* | 283 W / 38 °C *(0x4)* |
| `Uncensored-Q8_0` + DSpark (`n=3`) ✅ | 43,634 MiB (42.6 GiB) | 159.1 t/s *(51.8% acc)* | 154.3 t/s *(62.4% acc)* | 231 W / 36 °C *(0x0)* |
| `Uncensored-Q8_0` + DSpark (`n=5`) ✅ | 43,642 MiB (42.6 GiB) | 171.8 t/s *(53.5% acc)* | 153.1 t/s *(50.6% acc)* | 249 W / 37 °C *(0x0)* |
| `Uncensored-AD-Q6_K` (no DSpark) | 36,342 MiB (35.5 GiB) | 104.7 t/s | 95.8 t/s | 209 W / 35 °C |
| `Uncensored-Q8_0` (no DSpark) | 40,108 MiB (39.2 GiB) | 101.7 t/s | 93.2 t/s | 208 W / 35 °C |
| Unsloth `UD-Q8_K_XL` (censored, no LoRA) | 34,968 MiB (34.1 GiB) | 90.9 t/s | 84.1 t/s | 200 W / 35 °C |
| Unsloth `UD-Q8_K_XL` + `--lora` (no DSpark) | 35,016 MiB (34.2 GiB) | **63.1 t/s** *(−31%)* | 59.6 t/s | 165 W / 34 °C |
| Unsloth `UD-Q8_K_XL` + `--lora` + DSpark (`n=5`) | 38,538 MiB (37.6 GiB) | 115.0 t/s *(49.8% acc)* | 96.8 t/s *(43.2% acc)* | 191 W / 35 °C |

### Live `llama-server` — Concurrent Streams (`DSpark n=3`, `temp=1.0`, `--no-kv-unified`)

| Profile | Weights | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **4-Lane Squad (Primary)** ✅ | `AD-Q6_K` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **524,288** (512K) | **78,720 MiB (76.9 GiB)** | **46–64 t/s** each *(159–192 solo)* | **164.9 t/s** *(176.7 @ `n=5`)* |
| **4-Lane Squad (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **524,288** (512K) | **82,484 MiB (80.6 GiB)** | **52–56 t/s** each *(154–159 solo)* | **186.0 t/s** *(168.7 @ `n=5`)* |
| **8-Lane Swarm** ✅ | `AD-Q6_K` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | **262,144** (256K) | **78,580 MiB (76.7 GiB)** | **30–36 t/s** each *(159–192 solo)* | **228.7 t/s** *(190.1 @ `n=5`)* |
| **8-Lane Swarm (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | **262,144** (256K) | **82,348 MiB (80.4 GiB)** | **28–41 t/s** each *(154–159 solo)* | **213.9 t/s** |
| **2-Lane Native 1M** ✅ | `AD-Q6_K` | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **1,048,576** (1M) | **80,254 MiB (78.4 GiB)** | **90–104 t/s** each | **143.9 t/s** |
| **2-Lane Native 1M (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **1,048,576** (1M) | **84,020 MiB (82.1 GiB)** | **77–83 t/s** each | **127.6 t/s** |
| **1-Lane Native 1M Solo** ✅ | `AD-Q6_K` | `--ctx-size 1048576 --parallel 1` | **1,048,576** (1M) | **54,510 MiB (53.2 GiB)** | **136.9 t/s** | 136.9 t/s *(decode)* |
| **1-Lane Native 1M Solo (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 1048576 --parallel 1` | **1,048,576** (1M) | **58,274 MiB (56.9 GiB)** | **131.4 t/s** | 131.4 t/s *(decode)* |

*(Tested ceiling: `--ctx-size 3145728` (`4 × 768K`) and `4194304` (`4 × 1M`) OOM on 95.6 GiB with DSpark enabled — target + drafter KV caches exceed `97,887 MiB`. Note also why `8 × 256K` (`76.7 GiB`) uses less VRAM than `2 × 1M` (`78.4 GiB`) at the same 2,097,152 total: the DSpark drafter sizes its KV buffer to `n_ctx_slot`.)*

## Weights

All files below are already under `/data/AIML/models` on this workstation (shared with the RTX PRO 5000).

1. **Primary — Baked Uncensored `AD-Q6_K` + DSpark** from [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (22.23 GiB + 481 MiB drafter). Fastest overall across solo (**192.3 t/s** greedy / **159.4 t/s** `temp=1.0`), `2 × 1M` (**143.9 t/s**), and `8 × 256K` (**228.7 t/s**), with KLD within `0.00016` of `Q8_0` (`0.00828` vs. `0.00812`) and **18.7 GiB** free at `4 × 512K`.
2. **Optional — Baked Uncensored `Q8_0` + DSpark** from the same repo (25.91 GiB). Pure 8-bit weights, fits all 2M-total presets cleanly (**80.4–82.1 GiB**, 13.5–15.2 GiB free) and hit **186.0 t/s** aggregate at `4 × 512K`.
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

Optional censored Unsloth files (only needed for unedited Thinking Machines weights or A/B testing with `--lora`):

```bash
hf download unsloth/Inkling-2-Mini-GGUF \
  Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file \
  Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file \
  mmproj-F16.gguf \
  --local-dir /data/AIML/models/Inkling-2-Mini-GGUF
```

`mmproj-Inkling-2-Mini-Uncensored-F16.gguf` and Unsloth's `mmproj-F16.gguf` hold identical vision weights. Always use the **504 MB mainline-format DSpark drafter** (older 402 MB drafters hit [issue #33091](https://github.com/ggml-org/llama.cpp/issues/33091)).

## Build

Shared `sm_120` tree with the RTX PRO 5000 (`~/Documents/GitHub/llama.cpp-inkling`). Requires **build 12843 (`918fe468d`) or newer** for CUDA Inkling 2 op fusions ([#33060](https://github.com/ggml-org/llama.cpp/pull/33060), [#33186](https://github.com/ggml-org/llama.cpp/pull/33186)), CUDA indexed-bias Flash Attention ([#33053](https://github.com/ggml-org/llama.cpp/pull/33053), [#33063](https://github.com/ggml-org/llama.cpp/pull/33063)), and mainline DSpark ([#32218](https://github.com/ggml-org/llama.cpp/pull/32218)).

Skip when `~/Documents/GitHub/llama.cpp-inkling/build/bin/llama-server --version` already prints build **12843** (`918fe468d`) or newer:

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

`"120"` is rewritten by CMake to `120a` (`Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`). `-DCMAKE_BUILD_TYPE=Release` is required because Unix Makefiles ignore `--config`. Built on this workstation with CUDA 13.5 (`nvcc` 13.5.37) and driver `595.99.02`. `no kernel image` means the arch rewrite did not happen; `unknown model architecture: 'inkling2_loop'` means the tree is too old.

## Server

Check `nvidia-smi` first. If the target 6000 Max-Q is no longer index 2, change `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` — that kills every server on this multi-GPU workstation.

### Primary — 4-Lane Squad: Baked Uncensored `AD-Q6_K` + DSpark `n=3` (`4 × 512K`)

Gives every lane of a 4-agent squad **524,288 private tokens** in **76.9 GiB VRAM** (`78,720 MiB`, **18.7 GiB** free), **~165 t/s aggregate** across 4 live lanes, and **~159–192 t/s** during single-lane phases — running cool at **35–36 °C**.

```bash
cd ~/Documents/GitHub/llama.cpp-inkling/build/bin

CUDA_VISIBLE_DEVICES=2 ./llama-server \
  --model /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q6_K.gguf \
  --model-draft /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 3 \
  --n-gpu-layers-draft all \
  --mmproj /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
  --alias inkling-2-mini-gpu2 \
  --host 127.0.0.1 --port 8084 \
  --ctx-size 2097152 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --n-predict 16384
```

*(Second 6000 mirror: change `CUDA_VISIBLE_DEVICES=2` → `3`, `--port 8084` → `8085`, and `--alias inkling-2-mini-gpu2` → `inkling-2-mini-gpu3`.)*

### Parallel Stream Presets

Swap only `--ctx-size` and `--parallel` (and set Pi `models.json` `"contextWindow"` to `n_ctx_slot`):

| Preset | Replace `--ctx-size` / `--parallel` with | Pi `contextWindow` | VRAM (`AD-Q6_K` + DSpark `n=3`) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane Squad (Primary)** | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | **`524288`** | 76.9 GiB (`78,720 MiB`) | 4-lane `pi-subagents` squads (`rust-squad`) with huge 512K headroom per lane |
| **8-Lane Swarm** | `--ctx-size 2097152 --parallel 8 --no-kv-unified` | **`262144`** | 76.7 GiB (`78,580 MiB`) | Two concurrent 4-lane squads or 8 parallel agents (**228.7 t/s** aggregate, 256K each) |
| **2-Lane Native 1M** | `--ctx-size 2097152 --parallel 2 --no-kv-unified` | **`1048576`** | 78.4 GiB (`80,254 MiB`) | 2 parallel agents each with Inkling 2 Mini's full **1M** native window (**90–104 t/s** each) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1` | **`1048576`** | 53.2 GiB (`54,510 MiB`) | Single deep interactive Pi session at full **1M** native window (42.4 GiB VRAM free) |

### Alternative Weights (Same Flags, Same Port 8084 & Alias)

- **Baked Uncensored `Q8_0` + DSpark `n=3`:** swap `--model` to `/data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-Q8_0.gguf`. Live-tested across every preset above: `4 × 512K` in **80.6 GiB (`82,484 MiB`, 186.0 t/s agg)**, `8 × 256K` in **80.4 GiB (`82,348 MiB`, 213.9 t/s agg)**, `2 × 1M` in **82.1 GiB (`84,020 MiB`, 127.6 t/s agg)**, and `1 × 1M` in **56.9 GiB (`58,274 MiB`, 131.4 t/s decode)**.
- **Censored Original (Unsloth `UD-Q8_K_XL` NVFP4+BF16) + DSpark `n=3`:** swap `--model` to `/data/AIML/models/Inkling-2-Mini-GGUF/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, `--model-draft` to `/data/AIML/models/Inkling-2-Mini-GGUF/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`, and `--mmproj` to `/data/AIML/models/Inkling-2-Mini-GGUF/mmproj-F16.gguf`. Adding `--lora /data/AIML/models/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-LoRA.gguf` works, but costs ~31% decode speed on `UD-Q8_K_XL` alone (`90.9 → 63.1 t/s`) and runs ~39–40% slower than baked `AD-Q6_K` (both with and without DSpark).
- **Text-only:** drop `--mmproj` (~0.60 GiB saved). **Without DSpark:** drop `--model-draft`, `--spec-type`, `--spec-draft-n-max`, and `--n-gpu-layers-draft`.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2` | GPU 2, RTX PRO 6000 Blackwell Max-Q, 97,887 MiB (95.6 GiB), CC 12.0, bus `00000000:C1:00.0`, 300 W default limit. Index 0 is the desktop GPU; index 3 (`00000000:E1:00.0`) is the second 6000 |
| `--split-mode none` | Guard against accidental layer splitting across the other GPUs if the mask is ever dropped |
| `--fit off` | Keeps `--ctx-size 2097152` pinned and avoids the harmless `dflash requires ctx_other` probe warning during memory fitting |
| `--n-gpu-layers all` / `--n-gpu-layers-draft all` | Keeps all 24 physical layers (48 looped passes) and all DSpark drafter layers on GPU 2 |
| `--spec-type draft-dspark --spec-draft-n-max 3` | Tuned specifically for the 300 W Max-Q card: `n=3` stays under the 300 W power cap (`256 W`, `0x0`, 36 °C) and beat `n=5`/`n=7` on solo (`192.3 t/s` greedy, `159.4 t/s` `temp=1.0`), 4-stream `Q8_0` (`186.0 t/s`), and 8-stream `AD-Q6_K` (`228.7 t/s`) with zero output quality loss |
| `--ctx-size 2097152 --parallel 4 --no-kv-unified` | Total KV budget divided into **4 private slots of 524,288** (`n_ctx_seq = n_ctx / parallel`). `--no-kv-unified` prevents one long stream from evicting or failing sibling streams |
| `--ubatch-size 512` | Default physical micro-batch, enabled cleanly by PR `#33053` + `#33063` (indexed-bias CUDA Flash Attention) |
| `--cache-type-k q8_0 --cache-type-v q8_0` | Eight full-context layers (physical layers 5 and 23 once; looped layers 11 and 17 × 3 passes) at 2,097,152 total take **34.00 GiB** at `q8_0` vs. **64 GiB** at `f16`; the 40 sliding-window layers (`1536` cells per stream) take ~510 MiB across 4 slots |
| `--n-predict 16384` | Guards against Inkling 2 Mini's documented tendency to loop while debugging. Matches Pi `maxTokens` |
| Sampling (`1.0 / 1.0 / 0 / 0.0`) | Official vendor/GGUF sampling (no truncation). `--jinja` is enabled by default in build 12843 |
| no `--reasoning-budget` | Open [issue #32836](https://github.com/ggml-org/llama.cpp/issues/32836): `--reasoning-budget` re-arms on each new thinking block in Inkling 2. Use `"chat_template_kwargs": {"reasoning_effort": "low"}` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) per request |
| no `--cpu-moe` | Open [issue #32710](https://github.com/ggml-org/llama.cpp/issues/32710): CPU-offloaded looped experts 6–17 can NaN on CUDA. Everything stays on GPU 2 here |

## Confirm

Expected startup lines on build **12843** for the Primary `4 × 512K` command:

```text
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 524288, kv_unified = 'false'
common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dspark'
common_speculative_impl_draft_dflash: - n_max=3, n_min=0, p_min=0.00
common_speculative_impl_draft_dflash: - block_size=8, mask_token_id=0, n_extract=4
common_speculative_impl_draft_dspark: - sample_from_anchor=false, has_markov_context=true
init: DFlash target features via device buffer
srv  server_run_i: model loaded
srv  server_on_li: listening on http://127.0.0.1:8084
```

Check GPU 2 under load:

```bash
nvidia-smi -i 00000000:C1:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expect `~78,720 MiB` (76.9 GiB) on `AD-Q6_K` `4 × 512K`, `35–38 °C`, `200–256 W / 300.00 W`, and `0x0000000000000000` under decode (GPU 0 unchanged).

## Pi `models.json`

`id` must match `--alias`, and **`contextWindow` must match the per-slot size (`n_ctx_slot`)** — **`524288`** for the Primary `4 × 512K` command (`262144` for `8×256K`, `1048576` for `2×1M` or `1×1M`). Never set `contextWindow` to the combined total `2097152`. Save to `~/.pi/agent/models.json` and restart Pi.

*(For the second 6000 on GPU 3, change port `8084` → `8085` and `id` → `inkling-2-mini-gpu3`.)*

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8084/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "inkling-2-mini-gpu2",
          "name": "Inkling 2 Mini Uncensored AD-Q6_K + DSpark n=3 (4x512k q8/q8) - RTX PRO 6000",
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

Write the JSON above to `.pi/agent/models.json` and write `.pi/agent/settings.json` (the `subagents` block is what `pi-subagents` children inherit — note `defaultModel` uses `provider/id`, and because `PI_CODING_AGENT_DIR` replaces `~/.pi/agent`, include `packages` or run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents`):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "inkling-2-mini-gpu2",
  "subagents": {
    "defaultModel": "llama-cpp/inkling-2-mini-gpu2",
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

## Multi-Agent Squad Scaling on 96 GB (`pi-subagents`)

This card runs the exact same reusable 5-phase **Multi-Agent Squad Blueprint** (`4× parallel read-only analysis` → `resumed architect synthesis` → `sole writer + host-verified gate` → `4× parallel cross-review` → `resumed builder fix pass`) documented in full in [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md#multi-agent-squad-blueprint-pi-subagents) — with zero edits to `squad.js` or `agents/*.md` because children inherit `subagents.defaultModel`.

What 96 GB adds on top of the 5000:
- **Zero context pressure at `4 × 512K`:** Every specialist lane and `builder` gets **524,288 private tokens** (4× the 5000's primary slot), so even huge monorepos, multi-crate Cargo workspaces, or long test logs never approach the context ceiling — and Phase 2 still resumes `architect` with its Phase-1 KV cache hot in VRAM.
- **Two simultaneous squads or an 8-lane fan-out (`8 × 256K`):** Switching to `--parallel 8 --no-kv-unified` (`contextWindow: 262144`) lets one 6000 Max-Q run **8 concurrent agents at 228.7 t/s aggregate** (~30–36 t/s per agent) — e.g. two independent 4-lane squads working on separate branches/worktrees, or a 7-specialist review fan-out + hot parent session.
- **Full native 1M reasoning (`2 × 1M`):** For workflows that ingest entire codebases or giant research packs (>512K tokens), `--parallel 2 --no-kv-unified` (`contextWindow: 1048576`) gives two parallel agents Inkling 2 Mini's full 1,048,576-token window at **90–104 t/s** each.

## See Also

- Same model on the RTX PRO 5000 (48 GB) + full `pi-subagents` Squad Blueprint skeleton: [RTX-PRO-5000-Inkling-2-Mini.md](../RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md)
- Qwen3.8 on these cards: [Dual-RTX6000-Qwen3.8.md](Dual-RTX6000-Qwen3.8.md)
- Pi workflows & `pi-subagents` setup: [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-11-28 (build 12843 / `918fe468d`: baked Uncensored `AD-Q6_K` + DSpark `n=3`, Primary `4 × 512K` squad mode + `8×256K` / `2×1M` / `1×1M` presets, tested on GPU 2)

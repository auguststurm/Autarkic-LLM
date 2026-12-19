# RTX PRO 5000 Blackwell (48 GB) - Qwen4-35B-A3B Uncensored

> ✅ **Tested** on GPU 1 (2026-12-19, upstream `llama.cpp` `master` **`055a5ff`**, post-`b13522` with `#33995` CUDA QSA FlashAttention grouping). Primary command (**v6 `AD-Q5_K_M` + Repair LoRA + built-in `draft-mtp n=1` + BF16 vision + `--lazy-mode off`**, **`4 × 192K`**) ran at **41.9 GiB** VRAM (**467.0 t/s** aggregate, **75 °C**, 264.5 W under the 270 W blower cap). Verified presets reach **`4 × 128K`** (**446.2 t/s** agg, 10.6 GiB free), **`2 × 384K`** (**320.0 t/s** agg), and full native **`1 × 1M`** solo (**211.0 t/s**, 45.6 GiB VRAM). Live checks passed `reasoning_effort` (`off`/`low`/`high`/`xhigh`), multi-step OpenAI `ls` tool calls, executable Python generation, and BF16 image recognition.

This guide targets Forge GPU index **1**: NVIDIA RTX PRO 5000 Blackwell, **48,935 MiB (47.8 GiB)** VRAM, compute capability **12.0**, bus `00000000:21:00.0`, software power cap **270 W** (range 250–300 W, persisted via `nvidia-rtx-pro-5000-power.service`; see [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md)). Port **8090**, alias `qwen4-35b-gpu1`.

Stop any server currently using GPU 1 (port 8081 Qwen3.8 or port 8083 Inkling 2 Mini) before launch. Before starting, confirm `ss -ltn | grep -E ':8090\b'` returns nothing and `nvidia-smi -i 00000000:21:00.0` shows GPU 1 idle (~21 MiB). Do **not** run blanket `pkill llama-server` on this multi-GPU workstation.

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf` (+ shard 2 PLE; 43.65 GB decimal, **40.64 GiB** total; **~26.3 GiB** GPU weights + **~14.3 GiB** host-RAM `Q5_1` PLE) |
| **Repair Adapter** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (uses Qwen4's baked `Q8_0` layer-40 MTP head; raise to `n=2` for `--parallel 1` solo) |
| **Projector (Vision)** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB decimal, **0.84 GiB**) |
| **PLE Placement** | `--lazy-mode off` (keeps the `per_layer_token_embd.weight` lookup table in host RAM mmap; requires ~16–24 GiB free host RAM) |
| **Streams / Context (Primary)** | `--ctx-size 786432`, `--parallel 4 --no-kv-unified` -> **4 private slots × 196,608 (192K)** (**42,930 MiB / 41.9 GiB** VRAM, **5.9 GiB** headroom on 47.8 GiB; see [Parallel Stream Presets](#parallel-stream-presets) for `4×128K`, `2×384K`, `2×256K`, `1×512K`, `1×768K`, and `1×1M`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0** · top_p **0.95** · top_k **20** (Non-thinking: temp **0.7** · top_p **0.80** · top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Do **not** mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (post-`b13522`, CUDA 13.5, `sm_120a`) |

## What Changes vs. the RTX PRO 6000 (96 GB)

Halving VRAM from **95.6 GiB** to **47.8 GiB** shifts the primary quant from `Q8_0` to **`AD-Q5_K_M`**, while keeping the exact same `sm_120a` binary, `--lazy-mode off`, Repair LoRA, and built-in `draft-mtp` strategy:

1. **`AD-Q5_K_M` beats `Q8_0` and `AD-Q6_K` on 48 GB:** `AD-Q5_K_M` keeps dense attention, output head, and MTP in full **`Q8_0`** (`Q5_1` PLE in host RAM) and tops AtomicChat's 300-task panel (**264/300** vs. `263/300` `AD-Q6_K` and `259/300` `Q8_0`). Saving **9.3 GiB** VRAM over `Q8_0` unlocks **`4 × 192K`** squad mode (**41.9 GiB**, 5.9 GiB free, **467.0 t/s** agg) and full native **`1 × 1M`** solo (**45.6 GiB**, 211.0 t/s) on a single 48 GB card.
2. **All three AD v6 quants fit cleanly with `--lazy-mode off`:** `AD-Q6_K` fits `4 × 128K` (**41.0 GiB**, 457.9 t/s agg) and `1 × 512K` (**40.4 GiB**, 205.9 t/s). Pure `Q8_0` fits `2 × 128K` (**41.7 GiB**, 282.6 t/s agg), `1 × 384K` (**43.6 GiB**, 214.9 t/s), and `1 × 512K` tight (**45.8 GiB**, 193.2 t/s).
3. **Blower thermals under the 270 W cap:** Sustained multi-stream decode draws **258–269 W** at **70–78 °C** (brief SW Power Cap `0x4` spikes under 4-stream load, zero thermal throttling). Solo `1 × 256K` draws **229–260 W** at **56–70 °C** with `0x0` zero throttling.

## Measured on This Card (GPU 1, RTX PRO 5000 48 GB @ 270 W)

Tested 2026-12-19 on upstream `llama.cpp` `master` **`055a5ff`** (post-`b13522` with `#33995`), `CUDA_VISIBLE_DEVICES=1`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, `--lazy-mode off`, Repair LoRA + BF16 vision projector loaded:

### Raw `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 3 -sm none`)

| File | Size | Dense Attn / PLE / MTP | `pp512` (t/s) | `tg128` (t/s) | AtomicChat Quality (v6+Repair) |
| --- | ---: | --- | ---: | ---: | --- |
| **`Qwen4-35B-A3B-Uncensored-AD-Q5_K_M`** *(2 shards)* | **40.64 GiB** | **`Q8_0` / `Q5_1` / `Q8_0`** | **7,690.8** | **174.49** | **264/300** · Top-1 `89.664%` |
| `Qwen4-35B-A3B-Uncensored-AD-Q6_K` *(2 shards)* | 50.41 GiB | `Q8_0` / `Q8_0` / `Q8_0` | 6,185.0 | 178.06 | 263/300 · Top-1 `89.706%` |
| `Qwen4-35B-A3B-Uncensored-Q8_0` *(2 shards)* | 55.86 GiB | `Q8_0` / `Q8_0` / `Q8_0` | 7,314.7 | 178.24 | 259/300 · Mean KL `0.09288` |

### Live `llama-server` - Single-Stream Sweep (`262144` ctx, Rust SPSC prompt + Repair LoRA + BF16 vision)

| Configuration | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | --- |
| **`AD-Q5_K_M` + LoRA + `MTP n=2`** ✅ **Fastest Solo** | **32,834 MiB (32.1 GiB)** | **226.4 t/s** *(57.9% acc)* | **236.8 t/s** *(63.2% acc)* | 247.8 W / 59 °C *(0x0)* |
| `AD-Q5_K_M` + LoRA + `MTP n=1` ✅ | 32,832 MiB (32.1 GiB) | 223.9 t/s *(80.6% acc)* | **234.8 t/s** *(91.0% acc)* | 229.0 W / 56 °C *(0x0)* |
| `AD-Q5_K_M` + LoRA + `MTP n=3` | 32,834 MiB (32.1 GiB) | 190.3 t/s *(38.1% acc)* | 196.3 t/s *(40.4% acc)* | 256.1 W / 62 °C *(0x0)* |
| `AD-Q5_K_M` + LoRA (no MTP) | 31,252 MiB (30.5 GiB) | 166.7 t/s | 166.6 t/s | 218.4 W / 53 °C *(0x0)* |
| `AD-Q6_K` + LoRA + `MTP n=2` | 36,730 MiB (35.9 GiB) | **231.4 t/s** *(62.2% acc)* | 202.4 t/s *(48.0% acc)* | 257.0 W / 66 °C *(0x0)* |
| `AD-Q6_K` + LoRA + `MTP n=1` | 36,728 MiB (35.9 GiB) | 196.2 t/s *(71.7% acc)* | 202.4 t/s *(75.9% acc)* | 228.2 W / 64 °C *(0x0)* |
| `Q8_0` + LoRA + `MTP n=2` | 42,310 MiB (41.3 GiB) | **243.0 t/s** *(69.4% acc)* | 200.9 t/s *(48.3% acc)* | 259.9 W / 70 °C *(0x0)* |
| `Q8_0` + LoRA + `MTP n=1` | 42,308 MiB (41.3 GiB) | 227.5 t/s *(90.3% acc)* | 203.4 t/s *(70.0% acc)* | 240.6 W / 67 °C *(0x0)* |

### Live `llama-server` - Concurrent & Long-Context Sweep (`--lazy-mode off`, Repair LoRA, BF16 vision, `temp=1.0`)

| Profile | Weights | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **4-Lane 192K Squad (Primary)** ✅ | `AD-Q5_K_M` | `--ctx-size 786432 --parallel 4 --no-kv-unified` (`MTP n=1`) | **196,608** (192K) | **42,930 MiB (41.9 GiB)** | **122.6–130.0 t/s** each | **467.0 t/s** *(70.6% acc, 75 °C)* |
| **4-Lane 128K Squad (High Headroom)** ✅ | `AD-Q5_K_M` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`MTP n=1`) | **131,072** (128K) | **38,086 MiB (37.2 GiB)** | **118.0–128.5 t/s** each | **446.2 t/s** *(68.5% acc, 70 °C)* |
| *4-Lane 128K (`MTP n=2` / no MTP)* | `AD-Q5_K_M` | `--ctx-size 524288 --parallel 4 --no-kv-unified` | 131,072 (128K) | 38,094 / 35,858 MiB | 109–134 / 105–106 t/s | 416.1 / 403.6 t/s *(71–74 °C)* |
| **2-Lane 384K Duo** ✅ | `AD-Q5_K_M` | `--ctx-size 786432 --parallel 2 --no-kv-unified` (`MTP n=1`) | **393,216** (384K) | **42,994 MiB (42.0 GiB)** | **166.9–172.9 t/s** each | **320.0 t/s** *(79.9% acc, 77 °C)* |
| **2-Lane 256K Duo** ✅ | `AD-Q5_K_M` | `--ctx-size 524288 --parallel 2 --no-kv-unified` (`MTP n=1`) | **262,144** (256K) | **38,084 MiB (37.2 GiB)** | **161.7–166.3 t/s** each | **310.7 t/s** *(73.9% acc, 76 °C)* |
| **1-Lane Native 1M Solo** ✅ | `AD-Q5_K_M` | `--ctx-size 1048576 --parallel 1` (`MTP n=2`) | **1,048,576** (1M) | **46,694 MiB (45.6 GiB)** | **211.0 t/s** | 211.0 t/s *(52.8% acc, 77 °C)* |
| **1-Lane 768K Solo** ✅ | `AD-Q5_K_M` | `--ctx-size 786432 --parallel 1` (`MTP n=2`) | **786,432** (768K) | **42,074 MiB (41.1 GiB)** | **212.6 t/s** | 212.6 t/s *(52.3% acc, 77 °C)* |
| **1-Lane 512K Solo** ✅ | `AD-Q5_K_M` | `--ctx-size 524288 --parallel 1` (`MTP n=2`) | **524,288** (512K) | **37,454 MiB (36.6 GiB)** | **218.8 t/s** | 218.8 t/s *(54.3% acc, 77 °C)* |
| **4-Lane 128K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 524288 --parallel 4 --no-kv-unified` (`MTP n=1`) | **131,072** (128K) | **41,982 MiB (41.0 GiB)** | **120.7–133.0 t/s** each | **457.9 t/s** *(75.0% acc, 76 °C)* |
| **4-Lane 192K (`AD-Q6_K` tight)** ✅ | `AD-Q6_K` | `--ctx-size 786432 --parallel 4 --no-kv-unified` (`MTP n=1`) | **196,608** (192K) | 46,826 MiB (45.7 GiB) | 122.8–128.3 t/s each | **460.2 t/s** *(2.1 GiB free, 78 °C)* |
| **2-Lane 256K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 524288 --parallel 2 --no-kv-unified` (`MTP n=1`) | **262,144** (256K) | 41,980 MiB (41.0 GiB) | 159.5–161.0 t/s each | 305.5 t/s *(77 °C)* |
| **1-Lane 512K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 524288 --parallel 1` (`MTP n=2`) | **524,288** (512K) | 41,350 MiB (40.4 GiB) | 205.9 t/s | 205.9 t/s *(77 °C)* |
| **2-Lane 128K (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 262144 --parallel 2 --no-kv-unified` (`MTP n=1`) | **131,072** (128K) | 42,650 MiB (41.7 GiB) | 147.2–153.8 t/s each | 282.6 t/s *(77 °C)* |
| **1-Lane 384K (`Q8_0` alt)** ✅ | `Q8_0` | `--ctx-size 393216 --parallel 1` (`MTP n=2`) | **393,216** (384K) | 44,620 MiB (43.6 GiB) | 214.9 t/s | 214.9 t/s *(77 °C)* |
| **1-Lane 512K (`Q8_0` tight)** ✅ | `Q8_0` | `--ctx-size 524288 --parallel 1` (`MTP n=2`) | **524,288** (512K) | 46,930 MiB (45.8 GiB) | 193.2 t/s | 193.2 t/s *(2.0 GiB free, 77 °C)* |

*(Live quality and coherence checks passed on Primary `AD-Q5_K_M 4 × 192K`: `reasoning_effort` scaled cleanly across `off` [0 chars], `low`, `high`, and `xhigh` with exact answer `401`; multi-step OpenAI `ls` tool call emitted exact JSON `{"path":"/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF"}` and accurately counted 4 files in Turn 2; generated Kahn's topological sort compiled and passed all Python assertions; BF16 vision identified the synthetic 256×256 split red/blue PNG accurately with zero repetition.)*

## Weights

Store all files under `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` (shared with the RTX PRO 6000s).

1. **Primary - v6 `AD-Q5_K_M` (2 shards) + Repair LoRA + BF16 Vision Projector** from [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (43.65 GB weights + 4 MB LoRA + 0.90 GB projector). Best speed, highest 300-task panel score (`264/300`), and unlocks `4 × 192K` and full `1 × 1M` solo on 48 GB.
2. **Optional - v6 `AD-Q6_K` (2 shards, 54.14 GB):** Keeps PLE in `Q8_0`; fits `4 × 128K` (**41.0 GiB**, 457.9 t/s agg) and `1 × 512K` (**40.4 GiB**).
3. **Optional - v6 `Q8_0` (2 shards, 59.99 GB):** Full 8-bit weights across every layer; fits `2 × 128K` (**41.7 GiB**), `1 × 384K` (**43.6 GiB**), and `1 × 512K` tight (**45.8 GiB**).

```bash
mkdir -p /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

# Primary: AtomicChat v6 AD-Q5_K_M (both shards) + Repair LoRA + BF16 vision projector
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

## Build

Reuses the shared `sm_120a` binary at `/data/AIML/llama.cpp-muse/build/bin/llama-server` (upstream `master` **`055a5ff`**, post-`b13522` with `#33995`). Zero separate build needed when already built for the RTX PRO 6000; see [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md#build) for the exact CMake command and [local-setup.md](../local-setup.md#1-prerequisites) for prerequisites.

## Server

Check `nvidia-smi -i 00000000:21:00.0` first and confirm GPU 1 is idle (~21 MiB) and capped at 270 W.

### Primary - 4-Lane 192K Squad: v6 `AD-Q5_K_M` + Repair LoRA + Built-in `MTP n=1` (`4 × 192K`)

Allocates **4 private 196,608-token slots** in **41.9 GiB VRAM** (`42,930 MiB`, **5.9 GiB** free), delivering **467.0 t/s aggregate** (**123–130 t/s** per stream) at **75 °C** under the 270 W cap with BF16 vision active.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=1 ./llama-server \
  --model /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf \
  --lora /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-gpu1 \
  --host 127.0.0.1 --port 8090 \
  --ctx-size 786432 \
  --fit off \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --lazy-mode off \
  --parallel 4 --no-kv-unified \
  --ubatch-size 512 \
  --jinja \
  --reasoning-effort high \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --n-predict 32768
```

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, and `--spec-draft-n-max`, then match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` / `n-max` with | Pi `contextWindow` | VRAM (`AD-Q5_K_M`) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane 192K Squad (Primary)** | `--ctx-size 786432 --parallel 4 --no-kv-unified --spec-draft-n-max 1` | **`196608`** | 41.9 GiB (`42,930 MiB`) | 4-lane `pi-subagents` squads (**467.0 t/s** agg, 5.9 GiB free) |
| **4-Lane 128K Squad (Headroom)** | `--ctx-size 524288 --parallel 4 --no-kv-unified --spec-draft-n-max 1` | **`131072`** | 37.2 GiB (`38,086 MiB`) | Cooler 4-lane squads with **10.6 GiB** free (**446.2 t/s** agg, 70 °C) |
| **2-Lane 384K Duo** | `--ctx-size 786432 --parallel 2 --no-kv-unified --spec-draft-n-max 1` | **`393216`** | 42.0 GiB (`42,994 MiB`) | 2 deep parallel sessions (**167–173 t/s** each, 320.0 t/s agg) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 2` *(drop `--no-kv-unified`)* | **`1048576`** | 45.6 GiB (`46,694 MiB`) | Single interactive Pi session at full **1M** native context (**211.0 t/s**, 2.2 GiB free) |
| **1-Lane 512K Solo** | `--ctx-size 524288 --parallel 1 --spec-draft-n-max 2` *(drop `--no-kv-unified`)* | **`524288`** | 36.6 GiB (`37,454 MiB`) | Fast solo session with **11.2 GiB** free (**218.8 t/s**) |

### Alternative Weights & Modes (Same Port 8090 & Alias)

- **`AD-Q6_K`:** Swap `--model` to `Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf` and use `--ctx-size 524288 --parallel 4 --no-kv-unified` (`4 × 128K`, **41.0 GiB**, **457.9 t/s** agg) or `--ctx-size 524288 --parallel 1 --spec-draft-n-max 2` (`1 × 512K`, **40.4 GiB**, 205.9 t/s).
- **`Q8_0`:** Swap `--model` to `Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf` and use `--ctx-size 393216 --parallel 1 --spec-draft-n-max 2` (`1 × 384K`, **43.6 GiB**, 214.9 t/s) or `--ctx-size 262144 --parallel 2 --no-kv-unified --spec-draft-n-max 1` (`2 × 128K`, **41.7 GiB**, 282.6 t/s agg).
- **Non-thinking mode:** Change `--reasoning-effort high` to `--reasoning-effort off` and use `--temp 0.7 --top-p 0.80 --top-k 20` (keep `--presence-penalty 0` for Pi tool loops).
- **Text-only:** Drop `--mmproj ...` to save ~0.9 GiB VRAM.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=1` | Pins GPU 1 (RTX PRO 5000 Blackwell, 48,935 MiB, bus `00000000:21:00.0`, 270 W blower cap) |
| `--split-mode none` | Prevents accidental layer splitting across other Forge GPUs |
| `--lora ...Repair-LoRA.gguf` | AtomicChat rank-8 v6 output adapter; reduces output tokens and improves panel accuracy |
| `--spec-type draft-mtp --spec-draft-n-max 1` | Uses Qwen4's baked `Q8_0` MTP head; `n=1` wins multi-stream (`467.0 t/s`), `n=2` wins solo (`211–237 t/s`) |
| `--lazy-mode off` | Keeps the `Q5_1` PLE lookup table (~14.3 GiB) in host RAM mmap instead of VRAM or lazy disk reads |
| `--ctx-size 786432 --parallel 4 --no-kv-unified` | Divides 768K total KV into **4 private slots of 196,608** (`n_ctx_slot = n_ctx / parallel`) |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | Full `q8_0` KV across Qwen4's 10 QSA layers + MTP layer |
| `--jinja --reasoning-effort high` | Embedded Qwen4 template (`off` / `low` / `high` / `xhigh`); override per request via top-level `"reasoning_effort"`, never conflicting `"enable_thinking": false` |
| `--temp 1.0 --top-p 0.95 --top-k 20` | Official Qwen4 thinking-mode sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 32768` | Thinking tokens count against the output cap |

## Confirm

Expected startup lines on `055a5ff` for the Primary `4 × 192K` command (~2.1 s warm load):

```text
srv    load_model: loading model '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf'
common_speculative_init_result: creating MTP draft context against the target model '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 196608, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8090
```

Verify reasoning split and `reasoning_effort` override:

```bash
curl -s --noproxy '*' http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-gpu1",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23 + 10? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 1 under load:

```bash
nvidia-smi -i 00000000:21:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expect `~42,930 MiB` (41.9 GiB) on `AD-Q5_K_M` `4 × 192K`, `70–77 °C`, and `~230–265 W / 270.00 W`.

## Pi `models.json`

Match `id` to `--alias` (`qwen4-35b-gpu1`) and match **`contextWindow`** to per-slot `n_ctx_slot` (**`196608`** for Primary `4 × 192K`; `131072` for `4 × 128K`; `393216` for `2 × 384K`; `1048576` for `1 × 1M`; `524288` for `1 × 512K`). Never set `contextWindow` to the combined total `786432`. Save to `~/.pi/agent/models.json` and restart Pi.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8090/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "qwen4-35b-gpu1",
          "name": "Qwen4-35B-A3B Uncensored v6 AD-Q5_K_M + Repair LoRA + MTP (4x192K q8/q8) - RTX PRO 5000",
          "contextWindow": 196608,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### Directory Instance (`pi-subagents`)

Isolate per-project Pi models, settings, and sessions with `PI_CODING_AGENT_DIR`:

```bash
mkdir -p .pi/agent
```

Save the JSON above to `.pi/agent/models.json` and save the block below to `.pi/agent/settings.json` (run `PI_CODING_AGENT_DIR="$PWD/.pi/agent" pi install npm:pi-subagents` once if needed):

```json
{
  "packages": [
    "npm:pi-subagents"
  ],
  "defaultProvider": "llama-cpp",
  "defaultModel": "qwen4-35b-gpu1",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-gpu1",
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

## See Also

- Companion 96 GB guide: [Dual-RTX6000-Qwen4-35B-A3B.md](../Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md)
- Sibling RTX PRO 5000 guides & 270 W blower cap unit: [RTX-PRO-5000-Inkling-2-Mini.md](RTX-PRO-5000-Inkling-2-Mini.md) · [RTX-PRO-5000-Qwen3.8.md](RTX-PRO-5000-Qwen3.8.md)
- Collection and model repos: [AtomicChat/qwen4-35b-a3b-uncensored](https://huggingface.co/collections/AtomicChat/qwen4-35b-a3b-uncensored) · [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Pi harness rules and multi-agent workflows: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent) · [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-12-19 (upstream `llama.cpp` `master` `055a5ff` post-`b13522` with `#33995`: tested `AD-Q5_K_M`, `AD-Q6_K`, and `Q8_0` on GPU 1 @ 270 W; Primary v6 `AD-Q5_K_M` + Repair LoRA + built-in `draft-mtp n=1` + BF16 vision + `--lazy-mode off` @ `4 × 192K` [467.0 t/s agg], plus `4×128K`, `2×384K`, `1×1M` solo [211.0 t/s], and `AD-Q6_K` / `Q8_0` alts)

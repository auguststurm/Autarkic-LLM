# RTX PRO 6000 Blackwell Max-Q (96 GB) - Qwen4-35B-A3B Uncensored

> ✅ **Tested** on GPU 2 (2026-12-19, upstream `llama.cpp` `master` **`055a5ff`**, post-`b13522` with `#33995` CUDA QSA FlashAttention grouping). Primary command (**v6 `Q8_0` + Repair LoRA + built-in `draft-mtp n=1` + BF16 vision + `--lazy-mode off`**, **`4 × 512K`**) ran at **75.3 GiB** VRAM (**399.3–433.7 t/s** aggregate, **37 °C**, zero throttling). Verified presets reach **579.5 t/s** aggregate at **`8 × 256K`**, **274.7 t/s** at **`2 × 1M`**, and **247.6 t/s** greedy / **229.5 t/s** `temp=1.0` at **`1 × 1M`** solo (`n=2`). Live checks passed `reasoning_effort` (`off`/`low`/`high`/`xhigh`), multi-step OpenAI `ls` tool calls, executable Python generation, and BF16 image recognition.

This guide targets **one** RTX PRO 6000 Blackwell Max-Q Workstation Edition on Forge: GPU index **2**, **97,887 MiB (95.6 GiB)**, compute capability **12.0**, bus `00000000:C1:00.0`, default power limit **300 W** (range 250–325 W). Port **8088**, alias `qwen4-35b-gpu2`.

To mirror on the second 6000 (index **3**, bus `00000000:E1:00.0`, same 97,887 MiB), change `CUDA_VISIBLE_DEVICES=2` to `3`, `--port 8088` to `8089`, and `--alias qwen4-35b-gpu2` to `qwen4-35b-gpu3`. Index 0 is the 16 GB desktop GPU; index 1 is the RTX PRO 5000 (port 8083); ports 8084–8085 are Inkling 2 Mini; ports 8086–8087 are Muse Glimmer 1.5. If GPU 2 is occupied, stop that server first. Before launch, confirm `ss -ltn | grep -E ':8088\b'` returns nothing and `nvidia-smi -i 00000000:C1:00.0` shows GPU 2 idle (~23 MiB).

| Pin | Value |
| --- | --- |
| **Weights (Primary)** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf` (+ shard 2 PLE; 59.99 GB decimal, **55.86 GiB** total; **35.61 GiB** GPU weights + **20.27 GiB** host-RAM PLE) |
| **Repair Adapter** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4.0 MB, rank-8 v6 output adapter) |
| **Speculation (Built-in MTP)** | `--spec-type draft-mtp --spec-draft-n-max 1` (uses Qwen4's baked `Q8_0` layer-40 MTP head; raise to `n=2` for `--parallel 1` solo) |
| **Projector (Vision)** | `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB decimal, **0.84 GiB**) |
| **PLE Placement** | `--lazy-mode off` (keeps the 20.27 GiB `per_layer_token_embd.weight` lookup table in host RAM mmap; saves 20.3 GiB VRAM and beats GPU placement) |
| **Streams / Context (Primary)** | `--ctx-size 2097152`, `--parallel 4 --no-kv-unified` -> **4 private slots × 524,288 (512K)** (**77,100 MiB / 75.3 GiB** VRAM, **20.3 GiB** headroom; see [Parallel Stream Presets](#parallel-stream-presets) for `8×256K`, `2×1M`, `1×1M`, and `4×768K`) |
| **Batch / Fit** | `--ubatch-size 512`, `--fit off` |
| **KV** | `q8_0` / `q8_0` (`--flash-attn on`) |
| **Output** | `--n-predict 32768` (thinking tokens count against this cap) |
| **Sampling** | Thinking: temp **1.0** · top_p **0.95** · top_k **20** (Non-thinking: temp **0.7** · top_p **0.80** · top_k **20**) |
| **Thinking** | Toggleable via `--reasoning-effort` (`off` / `low` / `high` / `xhigh`; Primary uses `high`). Do **not** mix `enable_thinking: false` with `--reasoning-effort high` |
| **Binary** | `/data/AIML/llama.cpp-muse/build/bin/llama-server`, upstream `master` **`055a5ff`** (post-`b13522`, CUDA 13.5, `sm_120a`) |

## Why v6 `Q8_0` Wins the Collection

We downloaded and benchmarked seven top GGUFs across both CUDA-compatible repos in [AtomicChat/qwen4-35b-a3b-uncensored](https://huggingface.co/collections/AtomicChat/qwen4-35b-a3b-uncensored) (the other six collection repos are Apple Silicon MLX builds). Five findings set this pin:

1. **AD v6 `Q8_0` has zero precision compromise; GSQ-RCO downgrades attention without saving VRAM:** Tensor inspection revealed that `v6-Q8_0-RCO` and `v6-Q8_0-GSQ` quantize dense attention (`blk.3.attn_q.weight`) to `IQ4_XS`, PLE (`per_layer_token_embd.weight`) to `IQ4_NL`, the output head to `Q6_K`, and MTP (`blk.40`) to `Q4_K`, bumping only routed MoE experts to `Q8_0`. Because PLE stays in host RAM automatically, `v6-Q8_0-RCO` uses **40.6 GiB** VRAM at 262K — nearly identical to real **`Q8_0`** (**41.6 GiB**) — while dropping `pp512` from **7,264 t/s** to **5,967 t/s**. Real v6 **`Q8_0`** keeps every layer (`attn`, MoE, PLE, output head, and MTP) at full `Q8_0` (lowest Mean KL `0.09288` vs. original BF16).
2. **`--lazy-mode off` saves 20.3 GiB VRAM and beats GPU-resident PLE:** Qwen4-35B-A3B holds a 20B n-gram embedding table (`per_layer_token_embd.weight`, 20.27 GiB in `Q8_0`) queried by one row lookup per token at layer 2. With `--lazy-mode off`, `llama-server` keeps PLE in fast host RAM mmap (**41.6 GiB** VRAM, **247.6 / 218.9 t/s**) instead of burning 20.3 GiB of VRAM (`61.8 GiB`, `245.5 / 218.6 t/s`) or paying on-demand disk read overhead (`--lazy-mode auto`, `239.9 / 211.3 t/s`). This requires ~24 GiB free host RAM (Forge has 122 GiB RAM).
3. **Built-in `draft-mtp` beats external `DFlash-2` with zero extra download:** Qwen4 GGUFs include a baked 1-layer multi-step MTP head (`blk.40`, `qwen4exp.nextn_predict_layers = 1`) at full `Q8_0` matching the uncensored v6 weights. Built-in `draft-mtp` outpaces the collection's base-trained `dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf` on both greedy (**247.6 vs. 232.1 t/s**) and `temp=1.0` (**218.9 vs. 200.5 t/s**). Under multi-stream load (`4×512K`), **`--spec-draft-n-max 1`** wins (**433.7 t/s** agg, 69–72% acceptance vs. `397.3 t/s` at `n=2`). For solo `1×1M`, **`n=2`** wins (**247.6 t/s** greedy / **229.5 t/s** `temp=1.0`).
4. **v6 + Repair LoRA cuts total completion time and raises accuracy:** Loading `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` costs ~5.5% raw tok/s (`175.1` vs. `185.9 t/s` vanilla), while AtomicChat's 2,400-run paired benchmark measured **14.7% fewer output tokens** on `Q8_0` (**21.0% fewer** on `AD-Q6_K`) and higher panel accuracy (`259/300` vs. `254/300` on `Q8_0`; `263/300` vs. `256/300` on `AD-Q6_K`).
5. **Use `reasoning_effort`, never mixed `enable_thinking`:** Qwen4's chat template supports `reasoning_effort` levels `off`, `low`, `high`, and `xhigh`. Sending `"chat_template_kwargs": {"enable_thinking": false}` to a server launched with `--reasoning-effort high` raises **HTTP 500** (`Conflicting thinking settings`). Override thinking per request with top-level `"reasoning_effort": "off"` instead.

## Measured on This Card (GPU 2, RTX PRO 6000 Max-Q @ 300 W)

Tested 2026-12-19 on upstream `llama.cpp` `master` **`055a5ff`** (post-`b13522`, includes `#33995` CUDA QSA indexed FlashAttention grouping), `CUDA_VISIBLE_DEVICES=2`, CUDA 13.5.79, driver `595.112.07`, `q8_0/q8_0` KV, `--ubatch-size 512`, BF16 vision projector loaded:

### Raw `llama-bench` (all 7 collection candidates, `-p 512 -n 128 -ngl 99 -fa 1 -r 3 -sm none`)

| File | Repo | Size | Dense Attn / PLE / MTP | `pp512` (t/s) | `tg128` (t/s) | AtomicChat Quality (v6+Repair / v1.8) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| **`Qwen4-35B-A3B-Uncensored-Q8_0`** *(2 shards)* | AD v6 | **55.86 GiB** | **`Q8_0` / `Q8_0` / `Q8_0`** | **7,264.2** | **194.39** | 259/300 · Mean KL `0.09288` (lowest) |
| `Qwen4-35B-A3B-Uncensored-AD-Q6_K` *(2 shards)* | AD v6 | 50.41 GiB | `Q8_0` / `Q8_0` / `Q8_0` | 7,061.1 | 193.37 | 263/300 · Top-1 `89.706%` (highest) |
| `Qwen4-35B-A3B-Uncensored-AD-Q5_K_M` *(2 shards)* | AD v6 | 40.64 GiB | `Q8_0` / `Q5_1` / `Q8_0` | **7,602.0** | **195.19** | 264/300 · Top-1 `89.664%` |
| `Qwen4-35B-A3B-Uncensored-v6-Q8_0-RCO.gguf` | GSQ-RCO | 45.85 GiB | `IQ4_XS` / `IQ4_NL` / `Q4_K` | 5,966.9 | 208.13 | Top-1 `94.46%` vs. Strata (downgraded attn) |
| `Qwen4-35B-A3B-Uncensored-v6-Q8_0-GSQ.gguf` | GSQ-RCO | 45.85 GiB | `IQ4_XS` / `IQ4_NL` / `Q4_K` | 6,371.2 | 208.49 | Top-1 `94.37%` vs. Strata (downgraded attn) |
| `Qwen4-35B-A3B-Uncensored-v6-Q6_K-GSQ.gguf` | GSQ-RCO | 41.49 GiB | `IQ4_XS` / `IQ4_NL` / `Q4_K` | 5,159.8 | 205.56 | Top-1 `94.48%` vs. Strata (downgraded attn) |
| `Qwen4-35B-A3B-Uncensored-v6-Q5_K_M-RCO.gguf` | GSQ-RCO | 37.32 GiB | `IQ4_XS` / `IQ4_NL` / `Q4_K` | 6,165.6 | 205.89 | Top-1 `94.58%` vs. Strata (downgraded attn) |

### Live `llama-server` - Single-Stream Sweep (`262144` ctx, Rust SPSC prompt + BF16 vision)

| Configuration | VRAM | Decode `temp=0.0` | Decode `temp=1.0` | Peak Power / Temp |
| --- | ---: | ---: | ---: | --- |
| **`Q8_0` + LoRA + `MTP n=2` (`--lazy-mode off`)** ✅ **Fastest Solo (Full Quality)** | **42,556 MiB (41.6 GiB)** | **247.6 t/s** *(60.3% acc)* | **218.9 t/s** *(46.6% acc)* | 246.8 W / 37 °C |
| `Q8_0` + LoRA + `MTP n=2` (`PLE=CUDA0`, `--lazy-mode off`) | 63,310 MiB (61.8 GiB) | 245.5 t/s *(60.3% acc)* | 218.6 t/s *(46.6% acc)* | 247.7 W / 37 °C |
| `Q8_0` + LoRA + `MTP n=2` (default `--lazy-mode auto`) | 42,556 MiB (41.6 GiB) | 239.9 t/s *(60.3% acc)* | 211.3 t/s *(46.6% acc)* | 243.0 W / 37 °C |
| `Q8_0` + LoRA + `MTP n=1` (default) | 42,554 MiB (41.6 GiB) | 225.3 t/s *(78.9% acc)* | 210.5 t/s *(63.5% acc)* | 225.9 W / 36 °C |
| `Q8_0` + LoRA + `MTP n=3` (default) | 42,556 MiB (41.6 GiB) | 236.6 t/s *(50.5% acc)* | 189.7 t/s *(32.8% acc)* | 253.1 W / 37 °C |
| `Q8_0` + LoRA + `MTP n=5` (default) | 42,560 MiB (41.6 GiB) | 186.1 t/s *(28.0% acc)* | 154.7 t/s *(20.0% acc)* | 249.6 W / 37 °C |
| `Q8_0` + LoRA + `DFlash-2 n=2` (`Q4-K-Mixed`) | 41,514 MiB (40.5 GiB) | 225.2 t/s *(49.2% acc)* | 200.5 t/s *(37.4% acc)* | 238.5 W / 37 °C |
| `Q8_0` + LoRA + `DFlash-2 n=3` (`Q4-K-Mixed`) | 41,514 MiB (40.5 GiB) | 232.1 t/s *(41.9% acc)* | 179.3 t/s *(24.0% acc)* | 244.6 W / 37 °C |
| `Q8_0` + LoRA + `DFlash-2 n=7` (`Q4-K-Mixed`) | 41,522 MiB (40.5 GiB) | 181.4 t/s *(16.2% acc)* | 164.5 t/s *(13.2% acc)* | 245.8 W / 37 °C |
| `Q8_0` + LoRA (no speculation) | 40,974 MiB (40.0 GiB) | 175.1 t/s | 174.7 t/s | 220.9 W / 36 °C |
| `Q8_0` (no LoRA, no speculation) | 40,970 MiB (40.0 GiB) | 185.9 t/s | 184.5 t/s | 227.6 W / 36 °C |
| `Q8_0` (no LoRA) + `MTP n=2` / `n=3` | 42,552 MiB (41.6 GiB) | 229.8 / **257.5 t/s** | **231.0** / 217.6 t/s | 260.3 W / 37 °C |
| `AD-Q6_K` + LoRA + `MTP n=1` / `n=2` | 36,976 MiB (36.1 GiB) | 234.9 / 245.9 t/s | 211.7 / 210.2 t/s | 243.0 W / 37 °C |
| `AD-Q5_K_M` + LoRA + `MTP n=1` / `n=2` | 33,080 MiB (32.3 GiB) | 237.4 / 254.7 t/s | 212.3 / 213.2 t/s | 243.2 W / 37 °C |
| `v6-Q8_0-RCO` + LoRA + `MTP n=3` | 41,612 MiB (40.6 GiB) | 203.7 t/s *(35.3% acc)* | 217.7 t/s *(39.0% acc)* | 235.1 W / 37 °C |
| `v6-Q8_0-GSQ` + LoRA + `DFlash-2 n=7` | 40,986 MiB (40.0 GiB) | 181.9 t/s *(15.8% acc)* | 157.5 t/s *(11.5% acc)* | 246.1 W / 37 °C |

### Live `llama-server` - Concurrent Streams (`--lazy-mode off`, Repair LoRA, BF16 vision, `temp=1.0`)

| Profile | Weights | Flags | Private Context / Stream | VRAM | Per-Stream Speed | Aggregate Speed |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **4-Lane 512K Squad (Primary)** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` (`MTP n=1`) | **524,288** (512K) | **77,100 MiB (75.3 GiB)** | **113.3–132.6 t/s** each | **399.3–433.7 t/s** *(69–72% acc, 37 °C)* |
| *4-Lane 512K (`MTP n=2` / `n=3`)* | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | 524,288 (512K) | 77,114 MiB (75.3 GiB) | 114.8–129.9 t/s each | 397.3–397.4 t/s *(36 °C)* |
| *4-Lane 512K (no MTP baseline)* | `Q8_0` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` | 524,288 (512K) | 70,926 MiB (69.3 GiB) | 113.2 t/s each | 394.2 t/s *(37 °C)* |
| **8-Lane 256K Swarm** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` (`MTP n=1`) | **262,144** (256K) | **75,838 MiB (74.1 GiB)** | **82.7–92.9 t/s** each | **579.5 t/s** *(71.9% acc, 36 °C)* |
| **2-Lane Native 1M** ✅ | `Q8_0` | `--ctx-size 2097152 --parallel 2 --no-kv-unified` (`MTP n=1`) | **1,048,576** (1M) | **77,490 MiB (75.7 GiB)** | **165.8–170.0 t/s** each | **274.7 t/s** *(67.5% acc, 37 °C)* |
| **1-Lane Native 1M Solo** ✅ | `Q8_0` | `--ctx-size 1048576 --parallel 1` (`MTP n=2`) | **1,048,576** (1M) | **56,662 MiB (55.3 GiB)** | **229.5 t/s** (`temp=1.0`) | 229.5 t/s *(247.6 greedy, 37 °C)* |
| **4-Lane 768K Stretch** *(tight)* ✅ | `Q8_0` | `--ctx-size 3145728 --parallel 4 --no-kv-unified` (`MTP n=1`) | **786,432** (768K) | 96,480 MiB (94.2 GiB) | 117.4–126.6 t/s each | 398.0 t/s *(1.4 GiB free, 37 °C)* |
| **4-Lane 768K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 3145728 --parallel 4 --no-kv-unified` (`MTP n=1`) | **786,432** (768K) | **90,906 MiB (88.8 GiB)** | **123.1–134.3 t/s** each | **430.0 t/s** *(6.8 GiB free, 37 °C)* |
| **4-Lane 512K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 2097152 --parallel 4 --no-kv-unified` (`MTP n=1`) | **524,288** (512K) | 71,520 MiB (69.8 GiB) | 115.2–129.8 t/s each | 396.8 t/s *(37 °C)* |
| **8-Lane 256K (`AD-Q6_K` alt)** ✅ | `AD-Q6_K` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` (`MTP n=1`) | **262,144** (256K) | 70,260 MiB (68.6 GiB) | 84.7–97.6 t/s each | **585.3 t/s** *(36 °C)* |
| **8-Lane 256K (`AD-Q5_K_M` alt)** ✅ | `AD-Q5_K_M` | `--ctx-size 2097152 --parallel 8 --no-kv-unified` (`MTP n=1`) | **262,144** (256K) | 66,364 MiB (64.8 GiB) | 85.3–98.4 t/s each | **618.6 t/s** *(36 °C)* |
| **2-Lane Native 1M (`AD-Q5_K_M`)** ✅ | `AD-Q5_K_M` | `--ctx-size 2097152 --parallel 2 --no-kv-unified` (`MTP n=1`) | **1,048,576** (1M) | 68,014 MiB (66.4 GiB) | 171.5–179.2 t/s each | **307.6 t/s** *(37 °C)* |

*(All runs reported `clocks_event_reasons.active = 0x0000000000000000` [zero throttling] at 221–260 W and 36–37 °C. Note: `4 × 1M` [`--ctx-size 4194304`] exceeds 95.6 GiB at `q8_0/q8_0` KV because each 1M QSA + MTP KV slot costs ~20.4 GiB.)*

*(Live functional verification on Primary `Q8_0` `4 × 512K`: `reasoning_effort` scaled cleanly across `off` [0 reasoning chars] -> `low` [131 chars] -> `high` [192 chars] -> `xhigh` [272 chars], returning exact answer `401` with `finish_reason: stop`; multi-step OpenAI `ls` tool call emitted exact JSON `{"path":"/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF"}` with `finish_reason: tool_calls` and completed Turn 2 accurately; BF16 vision identified a synthetic 256×256 split red/blue PNG accurately on the first try with zero repetition; generated Kahn's topological sort with cycle detection compiled and passed all Python assertions.)*

## Weights

Store all files under `/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF` on the fast secondary NVMe.

1. **Primary - v6 `Q8_0` (2 shards) + Repair LoRA + BF16 Vision Projector** from [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (59.99 GB weights + 4 MB LoRA + 0.90 GB projector). Keeps 100% of attention, MoE, PLE, output head, and MTP tensors in `Q8_0` with lowest Mean KL (`0.09288`). Download both shards into the same directory and pass shard 1 (`00001-of-00002`) to `llama-server`.
2. **Optional - v6 `AD-Q6_K` (2 shards, 54.14 GB):** Saves **5.5 GiB** VRAM across every preset while keeping dense attention, PLE, output head, and MTP at `Q8_0`. Best pick if you want **`4 × 768K`** with 6.8 GiB VRAM free (**430.0 t/s** agg).
3. **Optional - v6 `AD-Q5_K_M` (2 shards, 43.65 GB):** Saves **9.3 GiB** VRAM, tops AtomicChat's 300-task panel (`264/300`), and reaches **618.6 t/s** at `8 × 256K` (`Q5_1` PLE).
4. **Skip on 96 GB cards - `GSQ-RCO` (`v6-Q8_0-RCO` / `GSQ`):** Uses nearly the same GPU VRAM as real `Q8_0` (~41 GiB at 262K) because PLE already resides in host RAM, while downgrading dense attention to `IQ4_XS` and MTP to `Q4_K`.

```bash
mkdir -p /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF

# Primary: AtomicChat v6 Q8_0 (both shards) + Repair LoRA + BF16 vision projector
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF
```

## Build

Reuse the shared upstream `sm_120` tree at `/data/AIML/llama.cpp-muse` on the secondary NVMe (serves both Muse Glimmer 1.5 and Qwen4-35B-A3B). Requires upstream `master` **`055a5ff`** (post-`b13522`) or newer for `#33995` (CUDA grouped-Q indexed FlashAttention for Qwen4 QSA), `#34462` (NextN MTP hidden state), and `#33695` (Qwen4 DFlash-2 support). See [local-setup.md](../local-setup.md#1-prerequisites) for system prerequisites.

```bash
cd /data/AIML
# Clone once if /data/AIML/llama.cpp-muse does not exist:
# gh repo clone ggml-org/llama.cpp llama.cpp-muse
cd llama.cpp-muse
git switch master
git pull --ff-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120"
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-bench
```

CMake rewrites `"120"` to `120a` and builds CUDA FlashAttention kernels for `f16`, `bf16`, `q8_0`, `q4_0`, and `f8_e4m3`. Verified on CUDA 13.5 (`nvcc` 13.5.79, GCC 15.2.0) and driver `595.112.07`.

## Server

Check `nvidia-smi` first. If the target RTX PRO 6000 Max-Q is not index 2, update `CUDA_VISIBLE_DEVICES`. Do **not** run `pkill llama-server` on this multi-GPU workstation.

### Primary - 4-Lane 512K Squad: v6 `Q8_0` + Repair LoRA + Built-in `MTP n=1` (`4 × 512K`)

Allocates **4 private 524,288-token slots** in **75.3 GiB VRAM** (`77,100 MiB`, **20.3 GiB** free), delivering **399.3–433.7 t/s aggregate** (**113–133 t/s** per stream) at **37 °C** with full `Q8_0` precision and BF16 vision active.

```bash
cd /data/AIML/llama.cpp-muse/build/bin

CUDA_VISIBLE_DEVICES=2 ./llama-server \
  --model /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
  --lora /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj /data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --alias qwen4-35b-gpu2 \
  --host 127.0.0.1 --port 8088 \
  --ctx-size 2097152 \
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

*(Second 6000 mirror: change `CUDA_VISIBLE_DEVICES=2` -> `3`, `--port 8088` -> `8089`, and `--alias qwen4-35b-gpu2` -> `qwen4-35b-gpu3`.)*

### Parallel Stream Presets

Swap only `--ctx-size`, `--parallel`, and `--spec-draft-n-max`, then match Pi `models.json` `"contextWindow"` to `n_ctx_slot`:

| Preset | Replace `--ctx-size` / `--parallel` / `n-max` with | Pi `contextWindow` | VRAM (`Q8_0` + LoRA + MTP) | Best For |
| --- | --- | ---: | ---: | --- |
| **4-Lane 512K Squad (Primary)** | `--ctx-size 2097152 --parallel 4 --no-kv-unified --spec-draft-n-max 1` | **`524288`** | 75.3 GiB (`77,100 MiB`) | 4-lane `pi-subagents` squads (**399–434 t/s** agg, 20.3 GiB free) |
| **8-Lane 256K Swarm** | `--ctx-size 2097152 --parallel 8 --no-kv-unified --spec-draft-n-max 1` | **`262144`** | 74.1 GiB (`75,838 MiB`) | 8 concurrent agents at peak throughput (**579.5 t/s** agg, 21.5 GiB free) |
| **2-Lane Native 1M** | `--ctx-size 2097152 --parallel 2 --no-kv-unified --spec-draft-n-max 1` | **`1048576`** | 75.7 GiB (`77,490 MiB`) | 2 parallel full-1M agents at **166–170 t/s** each (**274.7 t/s** agg) |
| **1-Lane Native 1M Solo** | `--ctx-size 1048576 --parallel 1 --spec-draft-n-max 2` *(drop `--no-kv-unified`)* | **`1048576`** | 55.3 GiB (`56,662 MiB`) | Single interactive Pi session at full **1M** (**229.5 t/s** `temp=1.0`, **247.6 t/s** greedy, 40.3 GiB free) |
| **4-Lane 768K (`AD-Q6_K`)** | Swap `--model` to `AD-Q6_K`, `--ctx-size 3145728 --parallel 4 --no-kv-unified --spec-draft-n-max 1` | **`786432`** | 88.8 GiB (`90,906 MiB`) | Deeper 4-lane squads with 6.8 GiB free (**430.0 t/s** agg; `Q8_0` fits tightly at 94.2 GiB) |

### Alternative Weights & Modes (Same Port 8088 & Alias)

- **v6 `AD-Q6_K`:** Download both `AD-Q6_K` shards and swap `--model` to `Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf`. Saves **5.5 GiB** VRAM while keeping `Q8_0` attention, PLE, output head, and MTP (`585.3 t/s` on `8×256K`, `430.0 t/s` on `4×768K`).
- **v6 `AD-Q5_K_M`:** Swap `--model` to `Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf`. Saves **9.3 GiB** VRAM and reaches **618.6 t/s** on `8×256K` and **307.6 t/s** on `2×1M`.
- **Non-thinking mode:** Change `--reasoning-effort high` to `--reasoning-effort off` and use `--temp 0.7 --top-p 0.80 --top-k 20` (keep `--presence-penalty 0` for path-heavy Pi tool loops).
- **Without Repair LoRA:** Drop `--lora ...` for ~5.5% higher raw tok/s (`231.0 t/s` solo `temp=1.0`), at the cost of ~15% longer average responses on reasoning tasks.
- **Text-only:** Drop `--mmproj ...` to save ~0.9 GiB VRAM.

### Flag Reference

| Flag | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2` | Pins GPU 2 (RTX PRO 6000 Max-Q, 97,887 MiB, bus `00000000:C1:00.0`, 300 W). Use `3` (`00000000:E1:00.0`) for the second 6000 |
| `--split-mode none` | Prevents layer splitting across other GPUs if the CUDA mask is omitted |
| `--lora ...Repair-LoRA.gguf` | AtomicChat rank-8 v6 output adapter; cuts average output tokens by 14.7–21.0% and raises task accuracy |
| `--spec-type draft-mtp --spec-draft-n-max 1` | Uses Qwen4's baked `Q8_0` layer-40 MTP head. `n=1` wins multi-stream (`433.7` / `579.5 t/s`); raise to `n=2` for `--parallel 1` solo (`229.5–247.6 t/s`) |
| `--lazy-mode off` | Keeps the 20.27 GiB PLE table in host RAM mmap instead of lazy disk reads or VRAM; saves 20.3 GiB VRAM and runs faster than GPU-resident PLE |
| `--mmproj ...-BF16.gguf` | Qwen4 vision projector (0.84 GiB) |
| `--ctx-size 2097152 --parallel 4 --no-kv-unified` | Divides 2M total KV into **4 private slots of 524,288** (`n_ctx_slot = n_ctx / parallel`). `--no-kv-unified` prevents cross-slot eviction |
| `--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on` | Full `q8_0` KV across Qwen4's 10 QSA layers + MTP layer; ~20.4 GiB per 1M tokens |
| `--jinja --reasoning-effort high` | Embedded Qwen4 template (`off` / `low` / `high` / `xhigh`). Override per request with top-level `"reasoning_effort"`; do not send conflicting `"enable_thinking": false` |
| `--temp 1.0 --top-p 0.95 --top-k 20` | Official Qwen4 thinking-mode sampling defaults. **No DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| `--n-predict 32768` | Thinking tokens count against the output cap; prevents mid-thought truncation |

## Confirm

Expected startup lines on `055a5ff` for the Primary `4 × 512K` command (~3 s warm load, ~12 s cold):

```text
srv    load_model: loading model '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf'
common_speculative_init_result: creating MTP draft context against the target model '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf'
srv    load_model: loaded multimodal model, '/data/AIML/models/Qwen4-35B-A3B-Uncensored-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf'
srv    load_model: initializing, n_slots = 4, n_ctx_slot = 524288, kv_unified = 'false'
srv  server_run_i: model loaded
srv  server_on_li: listening on http://localhost:8088
```

Verify reasoning split and `reasoning_effort` override (`off` vs. `low`):

```bash
curl -s --noproxy '*' http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-gpu2",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 17 * 23? Reply with just the number."}]}' \
| python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; \
print('content:', m.get('content')); print('reasoning chars:', len(m.get('reasoning_content') or ''))"
```

Check GPU 2 under load:

```bash
nvidia-smi -i 00000000:C1:00.0 --query-gpu=index,name,memory.used,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active --format=csv
```

Expect `~77,100 MiB` (75.3 GiB) on `Q8_0` `4 × 512K`, `36–37 °C`, `~220–255 W / 300.00 W`, and `0x0000000000000000` (no throttling).

## Pi `models.json`

Match `id` to `--alias` (`qwen4-35b-gpu2`) and match **`contextWindow`** to per-slot `n_ctx_slot` (**`524288`** for Primary `4 × 512K`; `262144` for `8 × 256K`; `1048576` for `2 × 1M` or `1 × 1M`; `786432` for `4 × 768K`). Never set `contextWindow` to the combined total `2097152`. Save to `~/.pi/agent/models.json` and restart Pi.

*(For GPU 3 mirror, change port `8088` -> `8089` and `id` -> `qwen4-35b-gpu3`.)*

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8088/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "qwen4-35b-gpu2",
          "name": "Qwen4-35B-A3B Uncensored v6 Q8_0 + Repair LoRA + MTP (4x512K q8/q8) - RTX PRO 6000",
          "contextWindow": 524288,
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
  "defaultModel": "qwen4-35b-gpu2",
  "subagents": {
    "defaultModel": "llama-cpp/qwen4-35b-gpu2",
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

- Collection and model repos: [AtomicChat/qwen4-35b-a3b-uncensored](https://huggingface.co/collections/AtomicChat/qwen4-35b-a3b-uncensored) · [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Sibling RTX PRO 6000 guides: [Dual-RTX6000-Muse-Glimmer-1.5.md](Dual-RTX6000-Muse-Glimmer-1.5.md) · [Dual-RTX6000-Inkling-2-Mini.md](Dual-RTX6000-Inkling-2-Mini.md) · [Dual-RTX6000-Qwen3.8.md](Dual-RTX6000-Qwen3.8.md)
- Pi harness rules and multi-agent workflows: [agentic-harnesses.md - Qwen4-35B-A3B](../agentic-harnesses.md#qwen4-35b-a3b--pi-coding-agent) · [pi-coding-agent-graphs.md](../_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)

**Last Updated:** 2026-12-19 (upstream `llama.cpp` `master` `055a5ff` post-`b13522` with `#33995`: tested all 7 collection GGUFs on GPU 2; Primary v6 `Q8_0` + Repair LoRA + built-in `draft-mtp n=1` + BF16 vision + `--lazy-mode off` @ `4 × 512K` [399–434 t/s agg], plus `8×256K` [579.5 t/s], `2×1M`, `1×1M` solo [247.6 t/s greedy], and `AD-Q6_K` / `AD-Q5_K_M` alts)

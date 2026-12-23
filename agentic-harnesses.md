# Agentic Harnesses

How to actually *use* the models in this repo for agentic work (coding agents, Godot development, multi-agent systems), running fully offline against your local `llama-server`.

An **agentic harness** is the software wrapper around an LLM that turns it from a chatbot into an autonomous worker. It runs the loop: the model calls tools (read/write files, run shell commands, search, browse), the harness executes them, feeds the results back, and iterates until the task is done, while managing context/memory, tool definitions, and permissions (and, in multi-agent systems, coordinating several specialized agents). The harness holds no intelligence of its own; it points at a model endpoint. That's why any of these can target a local `llama-server` exposing an OpenAI-compatible API (the complete `models.json` in each hardware guide) and run **fully offline**.

## Ranked by how well they work with local models only

1. **[Pi Coding Agent](https://pi.dev)** (Hugging Face): the most local-first of the three and the harness these guides' full `models.json` files target. Installed as an npm package, configured with a small JSON file pointing at your local server, with a llama.cpp extension for browsing/loading/switching served models. A Claude Code-style experience with no API costs and nothing leaving the machine. See also Hugging Face's [Local Agents with llama.cpp](https://huggingface.co/docs/hub/en/agents-local) guide.
2. **[OpenClaw](https://docs.openclaw.ai)**: a persistent local agent with first-class support for any OpenAI-compatible endpoint (llama.cpp, Ollama, LM Studio, vLLM) and abundant "run free with a local LLM" guides. More capable/heavyweight than Pi. ⚠️ Treat its exec permissions carefully: an agent with shell access is effectively running code on your machine; scope it to a project folder, never your home directory or sudo. ([local-models docs](https://docs.openclaw.ai/gateway/local-models))
3. **[Hermes](https://github.com/nousresearch/hermes-agent)** (Nous Research): a self-hosted, self-improving multi-agent system (Leader/Specialist orchestration over MCP/ACP, persistent memory, auto-generated skills). Model-agnostic and runnable fully local via Ollama or any OpenAI-compatible server, but oriented toward hybrid/cloud routing (Nous Portal, OpenRouter), so local-only is supported rather than the default. ([project site](https://hermes-agent.nousresearch.com/))

These are independent third-party projects; local-model support evolves, so check each project's current docs. All of them connect the same way: point them at the `baseUrl` of your running `llama-server`.

## Connecting to your server

Each hardware guide includes a **complete** Pi `models.json` — the full `providers` object with `baseUrl`, `api`, `apiKey`, and your model. Copy the entire JSON block into **`~/.pi/agent/models.json`** as-is (`mkdir -p ~/.pi/agent` first if needed). Do not assemble a wrapper by hand. One `llama-server` → one provider key (guides use `llama-cpp`). Two servers on two GPUs → **two** provider keys with different `baseUrl`s (one key per process): [Dual RTX Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) (one model per card).

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "your-model",
          "name": "Your Model Name",
          "contextWindow": 61440,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

(Shape only — use the numbers from your hardware guide.)

**Keep client and server aligned:**

- `contextWindow` = the server’s real `n_ctx_seq` (your pinned `--ctx-size` when using `--fit off`).
- `maxTokens` ≤ `--n-predict`.
- Restart **both** `llama-server` and Pi after changing either side. Pi’s status bar must match the pin (stale `models.json` is a common failure mode).

Hardware-specific numbers always come from **your** guide (pin table + `models.json`). Guide *shape* (download → cmake → PRIMARY → JSON): [Dual RTX Qwen3.8](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md). Tight Metal / `--fit` crush / turbo2 V: [M4 Air](M4-MacBook-Air-24GB/M4-MacBook-Air-Qwen3.6.md). Field-validated **Pi + dense Qwen 27B** lessons below cover **Qwen3.6-27B** and **Qwen3.8-27B** (Dual RTX 3.8 is field-tested). Dual RTX two cards (one model each; pick by the second stream): [Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md). **NemoChonk Nano 95B-A7B + Pi** (hybrid SSM + MQA, strict `low`/`high`/`max` `reasoning_effort`, `4×1M`): [NemoChonk Nano 95B-A7B + Pi](#nemochonk-nano-95b-a7b--pi-coding-agent). **Qwen4-35B-A3B + Pi** (hybrid DeltaNet + QSA + PLE, `reasoning_effort` toggle): [Qwen4-35B-A3B + Pi](#qwen4-35b-a3b--pi-coding-agent). **Qwen3-Coder-Next** (80B-A3B, one Dual RTX card, ⚠️ untested): [guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3-Coder-Next.md) — two-limit / no-DRY / `--fit off` still apply; use that page’s **temp 1.0 / top_k 40 / min_p 0.01** sampler, not the dense-27B Pi row. Muse Glimmer Pi pin: [Muse Glimmer 30B + Pi](#muse-glimmer-30b--pi-coding-agent). LFM2.5-2.6B Pi pin: [LFM2.5-2.6B + Pi](#lfm25-26b--pi-coding-agent). MiniCPM5-2B Pi pin: [MiniCPM5-2B + Pi](#minicpm5-2b--pi-coding-agent). Ternary Bonsai 2 is the same Qwen3.8 backbone on a **different binary** ([Dual RTX Bonsai 2](Dual-RTX6000-192GB/Dual-RTX6000-Bonsai-2-27B.md) · [DGX Spark](DGX-Spark-128GB/DGX-Spark-Bonsai-2-27B.md) · [M1 Ultra Studio](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Bonsai-2-27B.md) · [RTX 3090 WSL2](Win-RTX3090-24GB/Windows-RTX3090-Bonsai-2-27B.md) · [7900 XTX HIP](AMD-7900-XTX/7900-XTX-Bonsai-2-27B.md)) — Pi JSON shape matches, engine does not.

## NemoChonk Nano 95B-A7B + Pi Coding Agent

> ✅ **Field-tested on RTX PRO 6000 Max-Q** ([96 GB guide](Dual-RTX6000-192GB/Dual-RTX6000-NemoChonk-Nano.md), `MXFP4_MOE` + BF16 vision @ `4×1M` [394.7 t/s wall agg] and `8×512K` [561.7 t/s wall agg]) and **RTX PRO 5000** ([48 GB guide](RTX-PRO-5000-48GB/RTX-PRO-5000-NemoChonk-Nano.md), `MXFP4_MOE` + `--n-cpu-moe 12` + `--no-mmproj-offload` @ `2×256K` [146.7 t/s wall agg, `4×256K` @ 178.2 t/s, `1×1M` solo @ 89.4 t/s]) on 2026-12-19 to 2026-12-20, upstream `llama.cpp` `055a5ff` (`#35028`/`#35052`/`#35206`). ⚠️ **Untested ports:** [DGX Spark 128 GB](DGX-Spark-128GB/DGX-Spark-NemoChonk-Nano.md) (`MXFP4_MOE` @ `2×1M`), [M1 Ultra 64 GB Mac Studio](M1-Ultra-Studio-64GB/M1-Ultra-Studio-NemoChonk-Nano.md), and [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-NemoChonk-Nano.md) (`IQ2_M` @ `1×128K`). Live multi-step tool calls, `reasoning_effort` (`low`/`high`/`max`), Python codegen, and BF16 vision all passed. Two-limit / no-DRY / `--fit off` rules still apply.

NemoChonk Nano (Mistral 5 Nano Preview, arch `nemochonk`) pairs 95.2B total / 6.7B active native `MXFP4` MoE weights with hybrid Householder SSM + sparse indexed MQA (`n_head_kv = 1`) layers and 1M native context.

| Prefer for Pi + NemoChonk Nano 95B-A7B | Avoid |
| --- | --- |
| **`--jinja --chat-template-file .../models/templates/mistralai-NemoChonk.jinja`** (separates `reasoning_content` cleanly from `content` and parses `[TOOL_CALLS]`) | Omitting `--chat-template-file` (some clients merge reasoning and final text together) |
| **`--reasoning-effort high`** (or per-request `"reasoning_effort": "low" \| "high" \| "max"`) | Passing `medium`, `xhigh`, or `off` (the template throws `reasoning_effort must be low, high or max`) |
| **Official Mistral 5 Nano sampling:** `temp 1.0`, `top_p 1.0`, `min_p 0.005` | **DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| **Multi-stream (`--parallel N --no-kv-unified`):** match Pi `contextWindow` to per-slot `n_ctx_slot` (e.g. `4×1M` -> `--ctx-size 4194304`, Pi `1048576`) | Setting Pi `contextWindow` to the combined `--ctx-size` total |
| **`--n-predict 32768`** (thinking tokens count against the output cap) | Small 4k–8k output caps on `high`/`max` turns |

## Qwen4-35B-A3B + Pi Coding Agent

> ✅ **Field-tested on RTX PRO 6000 Max-Q** ([96 GB guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen4-35B-A3B.md), v6 `Q8_0` @ `4×512K`) and **RTX PRO 5000** ([48 GB guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen4-35B-A3B.md), v6 `AD-Q5_K_M` @ `4×192K`) on 2026-12-19, upstream `llama.cpp` `055a5ff` — Repair LoRA + built-in `draft-mtp` + BF16 vision + `--lazy-mode off`, live multi-step `ls` tool calls + `reasoning_effort` + BF16 vision verified. ⚠️ **Untested ports:** [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen4-35B-A3B.md), [M1 Ultra 64 GB](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Qwen4-35B-A3B.md), [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Qwen4-35B-A3B.md), [M5 48 GB](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen4-35B-A3B.md), [RTX 3090](Win-RTX3090-24GB/Windows-RTX3090-Qwen4-35B-A3B.md), [RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Qwen4-35B-A3B.md), [7900 XTX](AMD-7900-XTX/7900-XTX-Qwen4-35B-A3B.md), [RTX 5070 Ti](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Qwen4-35B-A3B.md). Two-limit / no-DRY / `--fit off` rules still apply.

Qwen4-35B-A3B is a hybrid MoE VLM (arch `qwen4exp`: 30 Gated DeltaNet + 10 QSA full-attention layers, 20B n-gram PLE table, built-in 1-layer MTP, native 1M context). Unlike Muse Glimmer 1.5, thinking **can** be switched off cleanly via `reasoning_effort`.

| Prefer for Pi + Qwen4-35B-A3B | Avoid |
| --- | --- |
| **`--jinja`** (embedded Qwen4 template; required for XML `<tool_call>` parsing and `reasoning_content` split) | Skipping `--jinja` |
| **`--reasoning-effort high`** (or per-request top-level `"reasoning_effort": "off" \| "low" \| "high" \| "xhigh"`) | Sending `chat_template_kwargs: {"enable_thinking": false}` while the server defaults to `--reasoning-effort high` (raises **HTTP 500** `Conflicting thinking settings`) |
| **`--lazy-mode off`** on machines with 24+ GiB free host RAM (keeps the 20.3 GiB PLE table in host RAM mmap; saves 20.3 GiB VRAM and beats GPU placement) | Forcing `per_layer_token_embd.weight=CUDA0` (burns 20.3 GiB VRAM with zero speed gain) |
| **Built-in `--spec-type draft-mtp`:** `n=1` for multi-stream (`4×512K`, `8×256K`, `2×1M`), `n=2` for solo `1×1M` | External base-trained `DFlash-2` on uncensored v6 weights (slower than built-in `Q8_0` MTP) |
| **Official thinking sampling:** `temp 1.0`, `top_p 0.95`, `top_k 20` (non-thinking: `temp 0.7`, `top_p 0.80`, `top_k 20`, keep `presence_penalty 0` for tool loops) | High `presence_penalty 1.5` during path-heavy tool loops, or **DRY** ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| **Multi-stream (`--parallel N --no-kv-unified`):** match Pi `contextWindow` to per-slot `n_ctx_slot` (e.g. `4×512K` -> `--ctx-size 2097152`, Pi `524288`) | Setting Pi `contextWindow` to the combined `--ctx-size` total |
| **`--n-predict 32768`** (thinking tokens count against the output cap) | Small 4k–8k output caps on `high`/`xhigh` turns |

## Qwen3.6-27B + Pi Coding Agent (cross-hardware)

> **Also applies to Qwen3.8-27B.** Same hybrid thinking, tool-loop risks, and two token limits. **✅ Field-tested on Dual RTX 6000** ([guide](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md), 2026-08-14). Other 3.8 ports still ⚠️ untested: [DGX Spark](DGX-Spark-128GB/DGX-Spark-Qwen3.8.md) · [RTX PRO 5000](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) · [M5 Pro](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md). Overview: [README — Qwen3.8](README.md#qwen38-2026-08-14). **Ternary Bonsai 2 27B** is that same backbone, ternary-packed — use the same Pi two-limit / no-DRY / `--reasoning off` lessons, but serve it from the PrismML fork ([guide](Dual-RTX6000-192GB/Dual-RTX6000-Bonsai-2-27B.md), ⚠️ untested).

These apply whenever Pi drives **dense Qwen 27B** (**Qwen3.6-27B** or **Qwen3.8-27B**) via this repo’s server. Exact `--ctx-size`, quant, and KV types stay in the **hardware guide**.

### Two different limits

| Knob | Server | Pi | Failure mode |
| --- | --- | --- | --- |
| **Input window** | `--ctx-size` | `contextWindow` | `request (N) exceeds the available context size` |
| **Output per turn** | `--n-predict` | `maxTokens` | `Model stopped because it reached the maximum output token limit` |

Raising one does not fix the other. Multi-agent workflows (Tavily, parallel specialists, long skills) often need **larger input** than a short chat (field overflows past **32k/64k**, single requests **~70k+** on heavy runs). Long market reports often need **larger output** than 4k–8k.

**On Qwen3.8, thinking tokens also count against `--n-predict` / `maxTokens`.** `--reasoning off` is not the same as a tiny output cap. If you turn thinking **on** with these Unsloth GGUFs: unset `reasoning_effort` typically renders as **XHIGH**; start at **`low`**; `medium` may have no dedicated template branch; leave `--reasoning-preserve` **off** for Pi. Details: [Dual RTX Qwen3.8 optionals](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md#qwen38-optionals).

### Server flags that matter for Pi tools

| Prefer for Pi + dense Qwen 27B (3.6 / 3.8) | Avoid for tool/agent sessions |
| --- | --- |
| **`--reasoning off`** (+ `--reasoning-budget 0`) so Pi gets `message.content` / tools | Relying only on deprecated `--chat-template-kwargs '{"enable_thinking":false}'` when the server warns to use `--reasoning`. Ignore verbosity-3 `consider … --reasoning-preserve` for Pi — that flag re-injects **server** think traces into history; Pi is the harness and thinking is already off |
| **`--fit off`** + pinned `--ctx-size` | Bare `--fit on` (can crush context) |
| **No DRY** (`--dry-multiplier`, …) | DRY — causes path/name corruption on Qwen3.x tool loops ([llama.cpp #20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |
| Tool-oriented sampling: e.g. **`temp 0.6`**, **`top_p 0.95`**, **`top_k 20`**, **`presence_penalty 0`**, **`repeat_penalty 1.0`** | High **presence** (e.g. 1.5 chat non-thinking / official Qwen3.8 instruct cards) during path-heavy tool use — can warp reused path tokens |
| Hybrid Qwen: omit checkpoint flags; consider **`--cache-ram 0`** if multi-turn state looks corrupt | Assuming checkpoints speed hybrid Gated-DeltaNet (often they do not — see [turboquant deep dive](llama-cpp-turboquant.md#prompt-cache--checkpointing)) |

### KV cache (K vs V) — stability vs context

Weights are fixed; **KV grows with context**. **K** (keys) routes attention and should stay precise (`q8_0` / f16). **V** (values) is more compressible (`q8_0` → `turbo4` → `turbo3` → `turbo2`). Policy:

1. Prefer **`q8_0` / `q8_0`** while it fits and tools stay coherent.  
2. Raise **`--ctx-size`** (and Pi `contextWindow`) when prompts overflow.  
3. Only then compress **V** with turbo* if VRAM/RAM is tight — smoke-test real `ls`/`read` paths on a **new** session first.  
4. Never crush **K** before **V**.

TurboQuant **fork** ≠ must use turbo **types**. Roomier machines keep high-precision KV — e.g. [M5 48 GB](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.6.md) (~196k q8/q8; [3.8 port](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Qwen3.8.md)), [RTX PRO 5000 48 GB](RTX-PRO-5000-48GB/RTX-PRO-5000-Qwen3.8.md) (dedicated VRAM, Q8 @ **262k q8/q8**, ⚠️ untested), and [Dual RTX 6000 192 GB](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8.md) (**full 262k q8/q8**, **field-tested with Pi on Qwen3.8** and [3.6](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.6.md)). Tighter boxes (Air, 24 GB CUDA under load) use turbo V to buy window. Field-validated 24 GB CUDA agent baseline: [Windows RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Qwen3.6.md) (**96k q8/q8**, large `maxTokens`).

### Operational habits

- **New Pi session** (`/new`) after path soup, phrase loops, or wrong-tool thrash — compaction does not un-poison history.  
- After changing server pins, **restart Pi** so the status bar matches.  
- Prefer agents **writing long reports to disk** (`reports/`) and summarizing in chat when output length is the bottleneck.  
- Multi-agent graphs, Tavily, and the example research skill: **[Pi Coding Agent graphs](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)**.

## Muse Glimmer 30B + Pi Coding Agent

> ✅ **Muse Glimmer 1.5 30B Uncensored tested on RTX PRO 6000 Max-Q** ([96 GB guide](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md), `Q8_0` + DFlash-2 `n=7` @ `4×1M`) and **RTX PRO 5000** ([48 GB guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer-1.5.md), `Q6_K` + DFlash-2 `n=7` @ `4×256K` / `4×512K` / `2×1M` / `1×1M`). ✅ **Muse Glimmer 1.0 Heretic tested on RTX PRO 6000 Max-Q** ([96 GB 1.0 guide](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md), `Q8_0` + Apache 2.0 `incoai` DFlash-2 @ `4×131K`) and **RTX PRO 5000** ([48 GB 1.0 guide](RTX-PRO-5000-48GB/RTX-PRO-5000-Muse-Glimmer.md), `Q8_0` + `incoai` DFlash-2 @ `4×131K` & `Q6_K` alts). ⚠️ **Untested 1.5 ports:** [DGX Spark](DGX-Spark-128GB/DGX-Spark-Muse-Glimmer-1.5.md), [M1 Ultra 64 GB](M1-Ultra-Studio-64GB/M1-Ultra-Studio-Muse-Glimmer-1.5.md), [M1 Max MBP 64 GB](M1-Max-MacBook-Pro-64GB/M1-Max-MacBook-Pro-Muse-Glimmer-1.5.md), [M5 48 GB](M5-MacBook-Pro-48GB/M5-MacBook-Pro-Muse-Glimmer-1.5.md), [M1 Pro 32 GB](M1-MacBook-Pro-32GB/M1-MacBook-Pro-Muse-Glimmer-1.5.md), [RTX 3090](Win-RTX3090-24GB/Windows-RTX3090-Muse-Glimmer-1.5.md), [RTX 4090](Win-RTX4090-24GB/Windows-RTX4090-Muse-Glimmer-1.5.md), [7900 XTX](AMD-7900-XTX/7900-XTX-Muse-Glimmer-1.5.md), [RTX 5070 Ti](Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Muse-Glimmer-1.5.md). Two-limit / no-DRY / `--fit off` rules still apply. **`--reasoning off` is a no-op** on both templates.

Muse Glimmer is Meta’s ~30B dense VLM (arch `muse-glimmer`; **1.5** adds 1M+ native context, video, and DFlash-2 on upstream llama.cpp **`master` `b13499+`**; 1.0 needs `b10353+`). It is trained as a reasoning + tool model. Official docs: [Meta 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Meta llama.cpp](https://dev.meta.ai/docs/muse-glimmer/llama-cpp/) · [Unsloth](https://unsloth.ai/docs/models/muse-glimmer).

| Prefer for Pi + Muse Glimmer | Avoid |
| --- | --- |
| **`--jinja`** (embedded Muse template; required for ATEM tools + reasoning split) | Skipping `--jinja`, or passing `--chat-template-file` |
| **1.5:** `--reasoning-effort high` (or `"reasoning_effort":"low"` / `medium` / `high` / `xhigh`; default `xhigh`). **1.0 only:** `--chat-template-kwargs '{"reasoning_strength":"high"}'` | **`--reasoning off`** — **no-op** on both templates. Using 1.0's `reasoning_strength` on 1.5 (ignored) |
| Default server split: thinking in `reasoning_content`, answer/tools in `content` | `--reasoning-format none` (dumps thinking into `content` and confuses Pi) |
| **`--n-predict` large enough** (RTX 6000 primary **32768**) — thinking counts against the output cap | 4k–8k `maxTokens` on `high`/`xhigh` (empty `content`, `finish_reason: length`) |
| Official sampling: **`temp 1.0`**, **`top_p 0.95`**, **`top_k 64`** | Blindly copying the Qwen Pi row (`temp 0.6` / `top_k 20`) or Qwen instruct **presence 1.5** |
| **Multi-stream (`--parallel N --no-kv-unified`):** scale `--ctx-size` to `N × slot` and set Pi `contextWindow` to the **per-slot** size (e.g. `4×1M` → `--ctx-size 4194304`, Pi `1048576`) | Raising `-np` without scaling `-c` (silent empty answers when a slot fills), or setting Pi `contextWindow` to the combined total |
| Leave the eom token out of custom stop lists (it is end-of-message, not end-of-turn) | Stopping on that token (collapses tool calling) |
| **No DRY** | DRY on path-heavy tool loops ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |

Speculative decoding: **1.5** uses **DFlash-2** (`--spec-type draft-dflash2` + `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `n=7` for multi-stream / `n=15` solo); **1.0** also runs **DFlash-2** via Apache 2.0 `incoai/Muse-Glimmer-30B-DFlash2-GGUF` (`--spec-type draft-dflash2`, `n=7` multi-stream / `n=15` solo, up to 5.7–6.0× solo speedup) or legacy `--spec-type draft-dflash`. Vision on **1.5** requires the 1.5 `mmproj` (**BF16** on CUDA) and PR `#35153` (`b13499+`).

## LFM2.5-2.6B + Pi Coding Agent

> ✅ **Field-tested on Jetson Orin Nano Super** ([guide](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md), 2026-09-08) — **64k q8/q8**, `--n-predict` / `maxTokens` **8192** (native stretch **128k** after 64k is clean). ⚠️ **Untested CUDA ports:** [Windows RTX 3090 WSL2](Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md) — **128k q8/q8 / FA on**, `--n-predict` / `maxTokens` **16384** (Ampere `86-real`, no `FA_ALL_QUANTS`); [Windows RTX 4090 WSL2](Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md) — **128k q8/q8 / FA on**, `--n-predict` / `maxTokens` **16384** (Ada `"89"` + `FA_ALL_QUANTS`, `--no-mmap`); [DGX Spark](DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md) — **128k q8/q8 / FA on**, `--n-predict` / `maxTokens` **16384** (GB10 `"121"`, not the Jetson or 3090 cmake). Two-limit / no-DRY / `--fit off` rules still apply. Omit server `--reasoning off` — the chat template always starts the assistant with `<think>`. For Pi **skills / tool calls**, use `reasoning` **false** and omit `thinkingLevelMap` (does not strip the template prefix).

Official card: [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B). The card **does not recommend** this model for agentic coding; on the Jetson it is a strong Pi daily driver anyway. Thinking-off siblings on that box: [Gemma 4 E2B](Jetson-Orin-Nano-Super/Jetson-Orin-Gemma4-E2B.md) @ 16k · [MiniCPM5-2B](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md) @ 32k (⚠️ untested).

| Prefer for Pi + LFM2.5-2.6B | Avoid |
| --- | --- |
| **`--jinja`** | Skipping `--jinja` |
| **Skills / tools:** Pi `reasoning` **false**, no `thinkingLevelMap` (field-tested; less over-think before the tool) | `reasoning` **true** while first wiring skills (thinks about the skill instead of calling it) |
| **Traces:** Pi `reasoning` **true**, `thinkingLevelMap.off` **null**; think in `reasoning_content` | Assuming Pi `reasoning: false` removes `<think>` from the GGUF (it does not) |
| **`--ctx-size` / `contextWindow` 65536** on 8 GB (stretch **131072**, FA **on**); **131072 / FA on** on 24 GB Ampere WSL; **131072 / FA on** on 24 GB Ada WSL (`--no-mmap`, this folder’s `"89"` cmake); **131072 / FA on** on DGX Spark GB10 | Gemma’s 16k window (Pi first-turn `length`; [guide](Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md#pi-truncation-on-the-first-turn)); copying the 4090 `FA_ALL_QUANTS` cmake onto the 3090; copying the 3090 `86-real` cmake onto Spark |
| **`--n-predict` / `maxTokens` 8192** on the Jetson (raise both to **16384** if still `length`); **16384** on the 3090, 4090, and Spark — think tokens still count against the cap | `maxTokens` 4096 |
| Official sampling: **`temp 0.1`**, **`top_k 50`**, **`top_p 1.0`**, **`repeat-penalty 1.1`**, **`presence 0`** | Gemma (`temp 0.75` / `top_p 0.92`) or Qwen Pi (`temp 0.6` / `top_k 20`) sampling |
| **Q8_0** while it loads; **Q6_K** if it does not | Starting at **Q4_K_M** |
| **`--parallel 1`** | Raising `-np` without scaling `-c` |
| **No DRY** | DRY on path-heavy tool loops ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |

## MiniCPM5-2B + Pi Coding Agent

> ⚠️ **Not field-tested in this repo yet.** Hardware pin: [Jetson Orin Nano Super MiniCPM5-2B](Jetson-Orin-Nano-Super/Jetson-Orin-MiniCPM5-2B.md). Two-limit / no-DRY / `--fit off` rules still apply. OpenBMB documents a Think/No-think **toggle** (unlike LFM/Muse); PRIMARY **forces off**. Confirm with the guide’s curl before trusting Pi.

Official GGUF: [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF). llama.cpp deploy: [OpenBMB llama_cpp.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/llama_cpp.md). Dense stock **LlamaForCausalLM**, native **131072**, **text-only** (no `mmproj`). OpenBMB’s published MiniCPM5-2B mode is Think (temp **1.0** / top_p **0.95**). On llama-server the switch is **`--reasoning on|off`**. MiniCPM5-**1B** No-think sampling (temp **0.7**) is a different row — do not copy it onto 2B.

| Prefer for Pi + MiniCPM5-2B | Avoid |
| --- | --- |
| **`--jinja`** | Skipping `--jinja` |
| **Skills / tools:** server `--reasoning off` + `--reasoning-budget 0`; Pi `reasoning` **false**, no `thinkingLevelMap` | `--chat-template-kwargs '{"enable_thinking":false}'` (deprecated; current llama-server wants `--reasoning off`) |
| **Traces:** `--reasoning on` (drop `--reasoning-budget 0`); Pi `reasoning` **true**, `thinkingLevelMap.off` **null** | `--reasoning-format none` (dumps `<think>` into `content`) |
| **`--ctx-size` / `contextWindow` 32768** (OpenBMB small-GPU step; stretch **65536** / native **131072**) | OpenBMB’s llama.cpp example **8192** as a Pi window (compaction `reserveTokens` 16384) |
| **`--n-predict` / `maxTokens` 8192** (raise both to **16384** if still `length` — think tokens count) | Gemma’s `maxTokens` 2048 with thinking on |
| Official sampling: **`temp 1.0`**, **`top_p 0.95`**, **`min_p 0.0`**, **`repeat-penalty 1.0`** (try **1.05** if it loops) | Gemma (`temp 0.75`) or LFM (`temp 0.1` / `top_k 50`) sampling |
| **Q8_0** while it loads; **Q4_K_M** if it does not (OpenBMB edge rec) | Starting at **F16** on 8 GB |
| Omit `--mmproj` | Passing a MiniCPM-V projector (different model; not tried) |
| **`--parallel 1`** | Raising `-np` without scaling `-c` |
| **No DRY** | DRY on path-heavy tool loops ([#20837](https://github.com/ggml-org/llama.cpp/issues/20837)) |

XML-style tool tags (`<tool_call>`) are part of the MiniCPM5 template ([vLLM recipe](https://recipes.vllm.ai/openbmb/MiniCPM5-2B)). Upstream llama.cpp MiniCPM5 parser: [#24889](https://github.com/ggml-org/llama.cpp/pull/24889) — **not verified** on the Jetson turboquant build. Smoke-test real Pi `ls` / `read` before trusting skills.

## Multi-agent workflows, Tavily & research graphs

Once Pi points at your local server, you can layer **dynamic workflows** (parallel specialists, synthesis) and optional **Tavily** web search. Dual RTX two-card packs and `small` / `medium` / `big` mapping: [Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md). The recommended research path is the generic skill [`search-topic-research`](_Pi-Coding-Agent-Graphs/example-skills/search-topic-research/) (host Tavily → pack → four-phase graph → dated report). Packages, launch (`TAVILY_API_KEY`), skill install, and workflow gotchas are in **[Pi Coding Agent graphs](_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md)**.

> Tavily is cloud search: the model stays local; search traffic does not. Skip it for pure offline use.

# Set Up Your Machine with an AI Assistant

**New here, or just setting up a new box? Don't read the whole repo — let an LLM read it for you.**

This repository is designed to be used _by an AI assistant on your behalf_. **Prefer Grok** — it is the assistant this project favors for local llama.cpp work (see [README](README.md)). Paste the prompt below, fill in your hardware at the bottom, and it will use this repository as its reference to hand you:

- the prerequisites + clone & build commands for your backend,
- the right model and quant for your memory (with the `hf download` command),
- a tuned `llama-server` command,
- and a complete [Pi Coding Agent](agentic-harnesses.md) `models.json` (full `providers` file) to drive it.

It works for experienced users (a fast, repo-consistent starting point) and first-timers alike (it explains the memory math and asks before guessing).

## How to use it

1. **Copy** everything inside the box below — the whole block.
2. **Paste** it into your AI assistant of choice.
3. **Fill in** the `MY HARDWARE` lines at the end — at minimum your chip, GPU, and memory. Leave anything you're unsure of blank; the assistant will ask. (Each line is explained just above it in the prompt.)
4. **Send**, answer any clarifying questions, and you'll get a copy-pasteable setup tailored to your machine.

**Which assistant should I use?** **Grok**, if you have it. OpenAI and Anthropic have said in public they are not in the business of local weights (Anthropic: no Claude GGUF, open weights of capable models are a risk they will not take; OpenAI: ChatGPT is the product). Local-inference people on X report the same when they ask ChatGPT/Claude for llama.cpp help. Details: [README](README.md). Grok is the chat this project is written to pair with.

A few tips:

- **Grok (or any assistant) inside a clone of this repo** → it reads the guides directly from disk; best results.
- **Grok / others on the web** → enable browsing/search so it can fetch the files _and_ verify model filenames on Hugging Face.
- Whatever you pick, if it claims it can't read the repo, believe it — ask it to say so rather than invent commands. The prompt still works in ChatGPT or Claude if that is all you have; do not expect those labs to care about your offline box the way this repo does.

## COPY THIS BLOCK AND FILL OUT THE `MY HARDWARE` SECTION

```text
You are helping me set up a fully-offline local LLM on my own hardware, using the
Autarkic-LLM repository as your authoritative reference. Read the repo before answering.

REPOSITORY:
https://github.com/auguststurm/Autarkic-LLM
- If you are running inside a local clone of this repo, read the files from disk.
- If you can browse the web, fetch them (raw files are at
  https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/<path>).
- If you can do neither, tell me plainly — do NOT invent commands.

Read at minimum:
- README.md .................. overview + the hardware table (note Tested vs Untested)
- local-setup.md ............. prerequisites, build, model download, models.json shape
- llama-cpp-turboquant.md .... flag-by-flag reference (what each flag does, and when NOT to use it)
- the hardware guide closest to my machine (folders like DGX-Spark-128GB/, M5-MacBook-Pro-48GB/)
- agentic-harnesses.md ....... how Pi Coding Agent connects
- _Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md .. Pi workflows/graphs + optional Tavily + search-topic-research skill (only if I ask about multi-agent research)
- glossary.md ................ plain-language terms, if I ask

YOUR GOAL — produce a complete, copy-pasteable setup for MY HARDWARE (below):
  1. Prerequisites to install for my OS.
  2. The clone + CMake build commands for the correct backend (CUDA / Metal / etc.).
  3. The exact model + quant to download, chosen to fit my memory, with the `hf download` command.
  4. A tuned `llama-server` command.
  5. A complete Pi Coding Agent `models.json` (full providers file) that matches that command.
Explain the memory math (weights + KV cache + OS overhead) so I understand why you chose that
model/quant. If something won't fit, say so and pick the next size down.

HOW TO APPROACH IT — the repo guides hold the specifics (engine + branch, build flags, quant
strategy, KV-cache tuning, per-backend patterns, sampling, model caveats). Read them instead of
working from memory. Hardware guides are recipes: pin table, hf download, cmake, PRIMARY
llama-server, confirm, Pi models.json. Match that shape in your reply. Dual RTX Qwen3.8 is the
Qwen3.8 optional appendix (MTP, thinking, vision) and the current recipe template.
Do not paste GGUF naming essays — link local-setup.md. M4 MacBook Air is the tight-Metal
example (turbo2 V, fit-off, 61k), not the layout template. Windows is WSL2 (~/AIML, ~/GitHub).
AMD RDNA3 Qwen is Vulkan (AMD-7900-XTX/). Read the guide for the machine named in the request. Do not copy another machine's Inkling pin.
The rest is judgment:
- Optimize for the largest, highest-quality model that fits my memory with headroom to spare, tuned
  for fully-offline agentic use — and match the flags to MY hardware, not to whichever guide you read.
- Stay current: if a newer or better-suited model or quant exists than the repo lists — a fresh
  release, a stronger quant, something that fits my use better — prefer it. Just confirm it's real,
  say why it beats the repo's pick, and flag that it isn't covered here yet.
- (always) Confirm any model/quant filename actually exists on its Hugging Face repo before giving me
  a download command — never guess a filename (the #1 failure mode).
- (always) Default the server to loopback (`--host 127.0.0.1`); expose it to my network only if I ask,
  and warn me that's unauthenticated.
- (always) Pin `--ctx-size`. On turboquant and PrismML guides, also set `--fit off`. Do not rely on bare `--fit on` — it can
  crush context and break Pi. The Inkling guides use current llama.cpp master and do not pass `--fit off`. Prefer lowering quant/context over silent fit.
- (always for Qwen3.6 / Qwen3.8 agents) `--reasoning off` and `--reasoning-budget 0` so Pi gets
  message.content (prefer this over deprecated enable_thinking chat-template-kwargs alone on
  current llama-server).
- (Muse Glimmer 1.5 30B & 1.0) Do **not** pass `--reasoning off` — it does nothing. Official
  sampling is temp 1.0 / top_p 0.95 / top_k 64.
  Muse Glimmer 1.5 (✅ RTX PRO 6000 tested: Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md):
  needs upstream llama.cpp master b13499+ (#35153 vision/video + --spec-type draft-dflash2) at
  ~/Documents/GitHub/llama.cpp-muse, reads `--reasoning-effort high` (low/medium/high/xhigh,
  default xhigh — NOT 1.0's reasoning_strength), native 1M+ ctx, BF16 mmproj on CUDA, GPU 2 port
  8086, Primary AtomicChat Uncensored Q8_0 + DFlash-2 Q8_0 n=7 @ 4x1M (--ctx-size 4194304
  --parallel 4 --no-kv-unified, Pi contextWindow 1048576).
  Muse Glimmer 1.0 (⚠️ untested: Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md): b10353+,
  reasoning_strength, --spec-type draft-dflash.
- (LFM2.5-2.6B only) Do **not** pass `--reasoning off` — the chat template always opens
  `<think>`. Official sampling is temp 0.1 / top_k 50 / top_p 1.0 / repeat-penalty 1.1. Pi
  skills/tools: reasoning false, no thinkingLevelMap. Keep q8/q8. Jetson Orin: 64k / 8192
  (✅ tested).
  RTX 3090 WSL2: 128k / 16384 / FA on (⚠️ untested; ~/AIML, ~/GitHub,
  cmake 86-real + GGML_CUDA_FA=ON + GGML_CUDA_F16=ON, no FA_ALL_QUANTS —
  do not copy the 4090 FA_ALL_QUANTS cmake).
  RTX 4090 WSL2: 128k / 16384 / FA on (⚠️ untested; ~/AIML, ~/GitHub,
  this folder’s Ada `"89"` cmake with FA_ALL_QUANTS, `--no-mmap` — do not pass
  `--load-mode none` on the same command).
  DGX Spark: 128k / 16384 / FA on (⚠️ untested; this folder’s GB10 `"121"` cmake —
  do not copy Jetson FA_ALL_QUANTS or the 3090 86-real cmake).
  Guides: Jetson-Orin-Nano-Super/Jetson-Orin-LFM2.5-2.6B.md ·
  Win-RTX3090-24GB/Windows-RTX3090-LFM2.5-2.6B.md ·
  Win-RTX4090-24GB/Windows-RTX4090-LFM2.5-2.6B.md ·
  DGX-Spark-128GB/DGX-Spark-LFM2.5-2.6B.md.
- (always for hybrid Qwen 3.5/3.6/3.8) omit context-checkpoint flags unless I ask; they often don't
  help on hybrid attention (see llama-cpp-turboquant.md). For Pi + dense Qwen 27B tool stability
  (no DRY, sampling, contextWindow vs maxTokens, K/V), follow agentic-harnesses.md and the hardware
  guide.
- (Qwen3.8, released 2026-08-14) Prefer a Qwen3.8 hardware guide when one exists for my class of
  machine (Dual RTX 6000, DGX Spark, RTX PRO 5000, M5 Pro — see README "Qwen3.8"). Dual RTX 6000 Qwen3.8 is
  field-tested; DGX Spark and M5 Pro ports reuse tested 3.6 knobs but are still untested — flag
  that. RTX PRO 5000 Blackwell is Forge GPU index 1 (48935 MiB, sm_120). Its guide is the RVN Q8
  already on disk, same binary as the 6000s, and is still untested. Use a fresh turboquant build (arch qwen35). Confirm exact UD- quant filenames on
  unsloth/Qwen3.8-27B-GGUF. The same guide caps that blower card at 270 W (`nvidia-smi -i` on bus 00000000:21:00.0 only; this host’s VBIOS accepts 250–300 W).
- (Inkling 2 Mini, released 2026-11-20) One model, a separate pin per machine. Do not reuse a context, quant, backend, or path from another guide.
  Workstation only, one sm_120 tree at ~/Documents/GitHub/llama.cpp-inkling (CMAKE_CUDA_ARCHITECTURES=120, build 12625). turboquant cannot load inkling2_loop.
  RTX PRO 5000: RTX-PRO-5000-48GB/RTX-PRO-5000-Inkling-2-Mini.md, CUDA_VISIBLE_DEVICES=1, port 8083, UD-Q8_K_XL, ctx 262144, --parallel 1, --ubatch-size 256, contextWindow 262144. ✅ Tested 2026-11-22.
  One RTX PRO 6000: Dual-RTX6000-192GB/Dual-RTX6000-Inkling-2-Mini.md, CUDA_VISIBLE_DEVICES=2, port 8084
  (the other 6000 is mask 3, port 8085). Same Q8 file. --ctx-size 2097152 --parallel 4 --no-kv-unified, so each slot is 524288. Pi contextWindow on that 6000 server is 524288, not 2097152 and not the 5000's 262144.
  On this workstation index 0 is the desktop 2000 and index 1 is the 5000. Do not copy an older Dual RTX command that assumes the 6000s are index 0 and 1.
  Sampler on these Q8 files is temp 1.0 / top_p 1.0 / top_k 0 / min_p 0.0. `--n-gpu-layers all`. Flash attention stays auto. Batch stays 2048 on these two servers. Leave the Hub name `Inkling-2-Mini-UD-Q8_K_XL.gguf_file`. Do not pass --cpu-moe. Do not pkill.
  Windows RTX 3090 is Win-RTX3090-24GB/Windows-RTX3090-Inkling-2-Mini.md. Do not copy the 5000 or 6000 command onto it. That card is 24576 MiB, sm_86, WSL2 paths ~/AIML and ~/GitHub. The pin is Mainline_Support UD-Q4_K_XL, ctx 65536, --parallel 1, port 8080. The Q8 file is 21.30 GiB and is not that pin.
  DGX Spark is DGX-Spark-128GB/DGX-Spark-Inkling-2-Mini.md. Do not copy another machine's command onto it. GB10, sm_121, aarch64, 128 GB unified memory, paths ~/Documents/AIML and ~/Documents/GitHub. The pin is UD-Q8_K_XL, --ctx-size 2097152 --parallel 4 --no-kv-unified, each slot 524288, port 8080, CMAKE_CUDA_ARCHITECTURES=121. One stream at ctx 1048576 is the alternative. Build on the Spark.
  Windows RTX 4090 is Win-RTX4090-24GB/Windows-RTX4090-Inkling-2-Mini.md. Do not copy the 3090 command onto it. Ada sm_89, 24576 MiB, WSL2 paths ~/AIML and ~/GitHub. The pin is UD-Q4_K_XL, ctx 98304, --parallel 1, --load-mode none, batch 256, port 8080. Do not pass GGML_CUDA_FA_ALL_QUANTS. The Q8 file is not that pin.
  AMD 7900 XTX is AMD-7900-XTX/7900-XTX-Inkling-2-Mini.md. Vulkan only. Do not pass GGML_CUDA or GGML_HIP. The pin is UD-Q4_K_XL, ctx 128000, --parallel 1, port 8080, paths ~/Documents/AIML and ~/Documents/GitHub. The Q8 file is not that pin. HIP stays the Bonsai guide.
  M1 Ultra is M1-Ultra-Studio-64GB/M1-Ultra-Studio-Inkling-2-Mini.md. Metal only, arm64, 64 GB unified. The pin is UD-Q8_K_XL, ctx 1048576, --parallel 1, --n-gpu-layers all, port 8080. Do not pass --load-mode none. Do not copy a CUDA or Vulkan command onto it.
  M5 MacBook Pro is M5-MacBook-Pro-48GB/M5-MacBook-Pro-Inkling-2-Mini.md. Metal only, 48 GB unified. Do not copy the M1 Ultra 1048576 pin. The pin is UD-Q8_K_XL, ctx 524288, --parallel 1, batch 512, n-predict 8192, port 8080. Native 1M is about 39 GiB and is the stretch, not the pin.
  M1 Pro MacBook Pro 32 GB is M1-MacBook-Pro-32GB/M1-MacBook-Pro-Inkling-2-Mini.md. Metal, arm64, UD-Q4_K_XL, ctx 131072, --parallel 1, n-predict 16384, port 8080.
  M1 Max Mac Studio 64 GB is M1-Max-Studio-64GB/M1-Max-Studio-Inkling-2-Mini.md. Metal, arm64, 2022 Mac Studio, 10-core CPU, 24-core or 32-core GPU, 400 GB/s. UD-Q8_K_XL, ctx 1048576, --parallel 1, n-predict 16384, port 8080.
  M2 Max Mac Studio 64 GB is M2-Max-Studio-64GB/M2-Max-Studio-Inkling-2-Mini.md. Metal, arm64, UD-Q8_K_XL, ctx 1048576, --parallel 1, n-predict 16384, port 8080. 30-core or 38-core GPU, 400 GB/s. Not the M1 Ultra guide.
  ASUS GeForce RTX 5070 Ti 16 GB is Win-RTX5070Ti-16GB/Windows-RTX5070Ti-Inkling-2-Mini.md. WSL2, sm_120, UD-Q3_K_XL, ctx 32768, --parallel 1, batch 256, port 8080.
- (Dual RTX 6000, both cards) Dual-RTX6000-Qwen3.8-localmaxing.md — one isolated llama-server
  per GPU, one Pi provider key per baseUrl. The Q8 primary is one card. Packs: two 27B, or
  27B + Coder-30B (code small), or 27B + 35B-A3B (general small). Do not invent a four-model
  zoo or put a second process on the 27B host GPU.
- (Qwen3-Coder-Next, Dual RTX) Dual-RTX6000-Qwen3-Coder-Next.md — 80B-A3B coding MoE
  on **one** 96 GB card. Download **only** UD-Q6_K_XL (~73 GB, sharded; pass
  00001-of-00003) @ 262k q8/q8 (⚠️ untested). Do not fetch Q8/Q5 unless swapping later.
  Arch qwen3next (fresh turboquant). Official sampling temp 1.0 / top_p 0.95 / top_k 40 /
  min_p 0.01. Non-thinking. Do not copy the dense-27B Pi sampler row. The other card can
  still run Dual-RTX6000-Qwen3.8.md.

PI CODING AGENT — the only harness we are configuring:
Once the server runs, give me a complete Pi `models.json` I can save as-is to
`~/.pi/agent/models.json` — the full object with `providers.llama-cpp`
(`baseUrl` http://127.0.0.1:8080/v1, `api` openai-completions, `apiKey` 1337)
and my single model entry. Do NOT give a bare model object that needs a wrapper.
Tell me to write it to `~/.pi/agent/models.json` (`mkdir -p ~/.pi/agent` if needed).
`contextWindow` must match my pinned `--ctx-size`; `maxTokens` must not exceed my
`--n-predict`. Do not cover anything else about Pi.

PROCESS:
- If any hardware detail below is missing or "unknown", ASK me before guessing — or infer and
  clearly flag the assumption. Never fabricate specs, filenames, or flags.
- If my hardware closely matches a guide in the repo, start from that guide and adapt it.
- If it matches no guide, reason from the closest one plus the flag reference, tell me the config is
  untested, and suggest I report results back to the repo via an issue or PR.

I'll give you my hardware in the "MY HARDWARE" block below. If a line there is blank, ASK me for it
before proceeding rather than guessing what I want to run — at minimum you need my chip, GPU, and
memory, since those decide the backend, the model, and the quant. What each line means:
- Machine / chip — the computer and its main processor, e.g. MacBook Pro M4 Max, a PC with a Ryzen 9,
  a Jetson Orin Nano Super.
- GPU / accelerator — e.g. NVIDIA RTX 4080 with 16 GB VRAM, Apple Silicon (integrated), none / CPU-only.
- Memory — Apple Silicon: unified RAM (e.g. 36 GB). PC: system RAM (e.g. 64 GB); on a discrete GPU the
  VRAM above is usually what limits model size.
- OS + version — e.g. macOS 15, Ubuntu 24.04, Windows 11 + WSL2, JetPack 6.
- Main use — e.g. coding agent, chat, long-context work (affects context size and whether to reason).
- Extras (optional) — models I already have, free disk space, a context length I need.

MY HARDWARE:
- Machine / chip:
- GPU / accelerator:
- Memory:
- OS + version:
- Main use:
- Extras (optional):
```

---

## After it runs

- Start the server with the command it gave you, then watch the startup log — confirm **`n_ctx` / `n_ctx_seq`** match what you pinned (and that **decode** works, not only load). Keep Pi’s `contextWindow` in sync.
- Write the `models.json` it produced to **`~/.pi/agent/models.json`**, start Pi, and you're running fully offline against `http://127.0.0.1:8080/v1`.
- **Ran this on hardware that isn't in the [table](README.md#hardware-configurations-included) yet?** Please open an issue or PR with what worked — that's how the untested configs become tested ones.
- **Trying Qwen3.8?** Prefer the matching `*Qwen3.8.md` guide when one exists ([overview](README.md#qwen38-2026-08-14)). Dual RTX 6000 is already ✅ Tested; for other ports, smoke-test load → first decode → Pi tools, then report results. Both Dual RTX cards: [Localmaxing](Dual-RTX6000-192GB/Dual-RTX6000-Qwen3.8-localmaxing.md) (one model per GPU).
- **Trying Muse Glimmer?** Prefer **1.5** ([Dual-RTX6000-Muse-Glimmer-1.5.md](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer-1.5.md), ✅ tested on RTX PRO 6000, uses `reasoning_effort` + DFlash-2 on upstream `llama.cpp` `b13499+`). Sibling 1.0 guide: [Dual-RTX6000-Muse-Glimmer.md](Dual-RTX6000-192GB/Dual-RTX6000-Muse-Glimmer.md) (uses `reasoning_strength`). Thinking cannot be switched off on either.

# Repository Layout and Index Map

On-demand map of `Autarkic-LLM` directories, per-OS path conventions, backend boundaries, and
cross-file index touchpoints.

## Shared Reference Docs

Single home for repository-wide knowledge. Hardware guides link here instead of restating.

- `README.md`: project overview, current focus, per-model highlight tables, master Hardware
  Configurations table, directory tree, Last Updated line.
- `local-setup.md`: OS prerequisites, generic clone/build instructions, Model catalog table,
  per-model guide notes, GGUF quant naming guide, Common Best Practices, Pi JSON shape.
- `llama-cpp-turboquant.md`: TurboQuant fork internals, KV tier math, full `llama-server` flag
  reference.
- `agentic-harnesses.md`: Pi Coding Agent, OpenClaw, and Hermes rules, plus per-model Pi
  gotcha tables (Qwen 27B, Muse Glimmer, LFM2.5, MiniCPM5).
- `_Pi-Coding-Agent-Graphs/pi-coding-agent-graphs.md`: multi-agent Pi workflows, `pi-subagents`,
  and Tavily research skills.
- `glossary.md`: plain-language inference terms and reading links.
- `ai-assisted-setup.md`: lightweight entrypoint pointing coding agents and web chats to
  `.aug/AGENTS.md`.

## Hardware Directories and Path Conventions

| Directory | OS / Backend | Weights Path | Engine Path | Backend / Safety Notes |
| --- | --- | --- | --- | --- |
| `Dual-RTX6000-192GB/` | Ubuntu / CUDA `sm_120` | `/data/AIML/models` | `/data/AIML/` (legacy in `~/Documents/GitHub/`) | Multi-GPU Blackwell 96 GB; check `local-machine.local.md` if present |
| `RTX-PRO-5000-48GB/` | Ubuntu / CUDA `sm_120` | `/data/AIML/models` | `/data/AIML/` (legacy in `~/Documents/GitHub/`) | Multi-GPU Blackwell 48 GB; check `local-machine.local.md` if present |
| `Forge-Trinity/` | Ubuntu / CUDA `sm_120` | `/data/AIML/models` | `/data/AIML/` (legacy in `~/Documents/GitHub/`) | Multi-server layout; check `local-machine.local.md` if present |
| `DGX-Spark-128GB/` | ARM64 Linux / CUDA `sm_121` | `~/Documents/AIML/models` | `~/Documents/GitHub/` | GB10 unified 128 GB; build on Spark with arch `121` |
| `Jetson-Orin-Nano-Super/` | JetPack Linux / CUDA `sm_87` | `~/Documents/AIML/models` | `~/Documents/GitHub/` | 8 GB unified; keep default `mmap` |
| `Win-RTX3090-24GB/` | Windows WSL2 / CUDA `sm_86` | `~/AIML/models` | `~/GitHub/` | Ampere `86-real`; omit `GGML_CUDA_FA_ALL_QUANTS` |
| `Win-RTX4090-24GB/` | Windows WSL2 / CUDA `sm_89` | `~/AIML/models` | `~/GitHub/` | Ada `89`; keep `--no-mmap` on existing tested pins |
| `Win-RTX5070Ti-16GB/` | WSL2 or Ubuntu / CUDA `sm_120` | `~/AIML/models` or `~/Documents/AIML/models` | `~/GitHub/` or `~/Documents/GitHub/` | 16 GB VRAM; single-GPU desktop needs ~2.4 GiB free |
| `AMD-7900-XTX/` | Linux / Vulkan (or HIP for Bonsai) | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Vulkan for standard models; HIP only for PrismML Bonsai |
| `M5-MacBook-Pro-48GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | M5 Neural Accelerators; ~36 GiB default wired cap |
| `M1-Ultra-Studio-64GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Keep default `mmap`; never CUDA flags |
| `M1-Max-Studio-64GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Keep default `mmap`; never CUDA flags |
| `M1-Max-MacBook-Pro-64GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | 64 GB laptop (400 GB/s, ~48 GiB wired cap); AC power recommended; keep default `mmap` |
| `M2-Max-Studio-64GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Keep default `mmap`; never CUDA flags |
| `M1-MacBook-Pro-32GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Keep default `mmap`; leave generous OS headroom |
| `M4-MacBook-Air-24GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Tight unified memory; watch display/wired headroom carefully |
| `M4-Mac-Mini-16GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Tight 16 GB unified; conservative quants and contexts only |
| `M2-Mac-Mini-16GB/` | macOS / Metal | `~/Documents/AIML/models` | `~/Documents/GitHub/` | Tight 16 GB unified; conservative quants and contexts only |

## Index Sync Touchpoints

When adding or materially updating a hardware guide, check each touchpoint in order:

1. `README.md`:
   - Model highlight section (if new model release or major Tested upgrade).
   - `## Hardware Configurations Included` table (exact Tested/Untested status, weights link,
     key flags, guide link).
   - Directory tree comment line near the bottom.
   - `**Last Updated:**` footer line.
2. `local-setup.md`:
   - `### Model catalog (Hugging Face)` table.
   - Per-model guide summary paragraph below the table.
   - `## 5. Common Best Practices` bullet (when model reasoning, template, or engine rules change).
3. `agentic-harnesses.md`:
   - Model-specific `+ Pi Coding Agent` section (when template params, tool calling, or context
     slot behavior changes).
4. Local and repository maps:
   - Update `.aug/architectures/repo-map.md` if a new hardware directory is added.
   - Update `.aug/architectures/local-machine.local.md` (private, untracked) if a local engine
     tree or port changed on the operator's machine.

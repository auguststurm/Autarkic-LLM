# Conventions

The engineering, benchmarking, and documentation standards for this repository. Every rule is a
requirement. C1 applies to any project. The project block (C2 to C8) is `Autarkic-LLM`. Jump
to a section with `grep -n "^## C<n>" .aug/CONVENTIONS.md`.

| ID  | Section                         | Covers                                                           |
| --- | ------------------------------- | ---------------------------------------------------------------- |
| C1  | Engineering principles          | Verify first, smallest change, Strangler Fig, prevent drift      |
| C2  | Guide anatomy and single home   | Per-machine setup vs lean model guide, canonical section order   |
| C3  | Truthfulness (Tested/Untested)  | Strict boundary between measured hardware runs and estimates     |
| C4  | Hardware, paths, and GPU safety | Loopback default, OS paths, Forge GPUs, ports, backend isolation |
| C5  | Engine and template integrity   | Engine discovery, forks/runtimes, rebuild rules, templates       |
| C6  | Pi Coding Agent alignment       | Full `models.json`, per-slot `contextWindow`, `maxTokens`, no DRY|
| C7  | File naming and index sync      | Sibling model guides, mandatory cross-file updates               |
| C8  | Hygiene                         | Idle GPUs, clean temp logs, valid links, clean dates             |

## C1. Engineering principles

- Verify every claim against real sources before writing. Check Hugging Face filenames with
  `hf`, inspect model `chat_template` and `context_length` metadata, check upstream runtime PRs
  or `--help` flags, and measure on physical hardware when testing. Never guess a filename,
  flag, or build number.
- Respect existing repository conventions. Match local patterns first; note intentional upgrades
  in the plan or handoff.
- Smallest change that solves the task. Keep scope tight.
- Prevent recurring mistakes: document gotchas right where a reader or agent would hit them.
- Strangler Fig for repository-wide refactors (such as splitting duplicated build blocks into
  per-hardware setup guides): adopt the clean layout in touched directories and planned passes
  while keeping untouched guides working.
- Targeted modernization (no runaway updates): when a user targets an older guide, check its
  engine, flags, template kwargs, and artifacts against current upstream truth. Modernize that
  guide and its index rows to current best practices, and leave unrelated guides and other
  hardware directories untouched so community members can update their own hardware safely.

<!-- project -->

## C2. Guide anatomy and single home

- Mandatory layout per hardware directory: one pinned `_<Hardware>.setup.md` file at the top
  (created from `.aug/templates/hardware-setup.template.md`: specs, OS/backend guardrails,
  power/thermal limits, storage paths, and CMake build commands per engine) plus lean per-model
  guides (created from `.aug/templates/model-guide.template.md`) focused on getting, running,
  and tuning one model.
- When adding a brand-new hardware directory, create `_<Hardware>.setup.md` from
  `.aug/templates/hardware-setup.template.md` FIRST, then create the lean model guide linking
  to `_<Hardware>.setup.md#<anchor>` (never repeat OS setup or CMake build blocks inside
  model guides).
- Canonical section order for a hardware model guide:
  1. Title (`# <Hardware> (<Memory>) - <Model>`) and Status callout (`✅ Tested` or `⚠️ Untested`)
  2. Hardware, GPU index, bus, power limit, port, alias, and idle check (for multi-GPU hosts)
  3. Pin table (Weights, Drafter, Projector, Streams/Context, Batch/Fit, KV, Output, Sampling,
     Thinking, Binary)
  4. What Changes / Delta (vs prior model generation or sibling card, when relevant)
  5. Measured on This Card (`✅ Tested` guides only: `llama-bench`, live single-stream, live
     concurrent streams, functional verification summary) or Memory Budget Math (`⚠️ Untested`)
  6. Weights (exact `hf download` commands, zero-account `curl -L -C -` fallback for ungated
     public repos, optional free HF account note if rate-limited, and primary vs. alt rationale)
  7. Build (minimum required engine, branch, commit/build tag, and a concise link to
     `_<Hardware>.setup.md#<anchor>` rather than repeating CMake commands)
  8. Server (Primary copy-paste command, Parallel Stream Presets table, Alternative Weights,
     Flag Reference table)
  9. Confirm (expected startup lines, `nvidia-smi` / monitor check, `curl` smoke test)
  10. Pi `models.json` (complete file + optional `PI_CODING_AGENT_DIR` / `pi-subagents` snippet)
  11. See Also (linking `_<Hardware>.setup.md`) and `**Last Updated:** YYYY-MM-DD (...)`
- Prose style: follow `protocols/writing.md` (ASD-STE100 Simplified Technical English) across
  all hardware guides and shared docs.
- For every `⚠️ Untested` guide, place a copy-paste **"Tune This Guide with Grok or Gemini"**
  starter box right after the Status callout containing all three raw GitHub URLs
  (`.aug/AGENTS.md`, `_<Hardware>.setup.md`, and the guide itself) so readers on remote
  workstations can paste the guide into Grok, Gemini, or a local `.aug/AGENTS.md` session and
  tune it safely to their exact VRAM, host RAM, OS, and drive.
- Shared essays live in one home only (`local-setup.md` for prerequisites, GGUF naming, and
  catalog; `llama-cpp-turboquant.md` for fork internals and flag encyclopedia;
  `agentic-harnesses.md` for Pi/OpenClaw/Hermes rules; `glossary.md` for terms). Link them
  from hardware guides instead of restating them.

## C3. Truthfulness (Tested vs Untested)

- Mark a guide `✅ Tested` only after running on the actual physical target hardware and
  recording real load, decode, memory, thermal, and functional checks.
- Mark all researched or ported guides `⚠️ Untested`, state the research date and basis, and
  include a clear smoke-test sequence (load -> decode -> tool calls).
- Keep measured numbers and theoretical estimates strictly separate. Always report exact commit
  or build tag, driver/CUDA/Metal version, quant filename, and units (decimal GB vs binary GiB
  and MiB).

## C4. Hardware, paths, and GPU safety

- Default every server to loopback (`--host 127.0.0.1`). Expose `0.0.0.0` only when explicitly
  requested for a trusted LAN, with a warning that the endpoint is unauthenticated.
- Storage and existing-checkout respect (mandatory before any download or build):
  - Never assume models or engine checkouts belong on the OS/system drive. Users often keep a
    dedicated fast NVMe or secondary drive.
  - Before downloading weights or cloning an engine, check `.aug/architectures/local-machine.local.md`
    (if present) and existing local checkouts. Ask the user where models and engine repositories
    belong when not already settled.
  - Always pass `--local-dir <user-models-dir>` to `hf download` so weights land directly in
    the chosen models directory rather than piling up inside `~/.cache/huggingface` on the
    system drive.
  - Reuse an existing local checkout/binary whenever it satisfies the required engine family
    and minimum commit. Build and test directly in the user's real chosen directory so they
    never have to rebuild a second time.
  - Keep private hardware inventories, PCI bus IDs, and personal drive maps out of committed
    files (store them in gitignored `.aug/architectures/local-machine.local.md`).
- Default path conventions for published guides (see `architectures/repo-map.md`):
  - Multi-GPU Blackwell workstation guides (`Dual-RTX6000-192GB/`, `RTX-PRO-5000-48GB/`,
    `Forge-Trinity/`): weights in `/data/AIML/models` and new engine builds in `/data/AIML/`
    (legacy checkouts in `~/Documents/GitHub/`).
  - Standard Linux, macOS, and Jetson: `~/Documents/AIML/models` and `~/Documents/GitHub/`.
  - Windows WSL2: `~/AIML/models` and `~/GitHub/`.
- Single-GPU desktop default (critical for community and `⚠️ Untested` guides):
  - Assume the user's GPU also drives their OS desktop, displays, browser, and IDE unless they
    explicitly confirm a dedicated headless compute GPU. Never extrapolate dedicated-GPU
    headroom onto a single-GPU PC or Mac.
  - Enforce the per-platform VRAM, unified-memory, and host-RAM headroom floors defined in
    `architectures/platform-safety.md` (`Single-GPU Desktop Default`).
  - Never ship a fragile or degraded `⚠️ Untested` guide: if a model cannot fit with safe
    desktop headroom and coherent quality, say so plainly and recommend a better-fitting model.
- Backend isolation (load the matching section of `architectures/platform-safety.md`):
  - Never copy build flags, quantization flags, or memory flags across GPU architectures or
    backends (`sm_86`, `sm_87`, `sm_89`, `sm_120`, `sm_121`, Apple Metal, AMD Vulkan, AMD HIP).
  - Never copy `GGML_CUDA_FA_ALL_QUANTS`, `--load-mode none`, or CUDA flags onto Apple Metal,
    AMD Vulkan, or AMD HIP guides.
- Multi-GPU host safety:
  - Always pin `CUDA_VISIBLE_DEVICES=<index>` and `--split-mode none` for single-card servers.
  - Never run blanket `pkill` against inference servers (for example `pkill llama-server`) in
    multi-GPU workstation guides or live sessions.
  - Check `nvidia-smi` before touching any GPU. If a GPU is occupied, stop and ask the approver.
  - Check `ss -ltn` and `.aug/architectures/local-machine.local.md` (if present) before
    assigning a new port.

## C5. Engine, rebuild, and template integrity

- Engine discovery first: inspect the input URL (Hugging Face model card, external recipe such
  as `mia-ai.net`, GitHub repo, or paper) to identify the exact required runtime, fork, and
  weight format (GGUF, NVFP4, safetensors, EXL3, TensorFold, ExecuTorch, or MLX) before
  assuming stock `llama.cpp`.
- Treat external recipes (for example `mia-ai.net`, Unsloth docs, or community gists) as
  starting hypotheses: verify every filename, flag, and claim against upstream source and live
  hardware (`SOUL.md` First principles).
- Common `llama.cpp` engine families in this repository:
  1. Upstream `ggml-org/llama.cpp` (`master`, primary default): standard modern GGUFs, native
     `q8_0` / `q8_0` KV with Flash Attention, DSpark, DFlash-2, latest vision and video
     projectors. Do not drop KV below `q8_0` / `q8_0` on new guides.
  2. `PrismML-Eng/llama.cpp` (`prism` branch): required exclusively for Ternary Bonsai 2
     (`PTQ1_0` / `PQ2_0`).
  3. `TheTom/llama-cpp-turboquant` (`feature/turboquant-kv-cache`, legacy optional): only
     required for existing legacy guides that still pass `--cache-type-v turbo2`, `turbo3`, or
     `turbo4`. Do not default new guides to this fork.
- Alternate runtimes (`TensorFold`, `vLLM`, `SGLang`, `muse-inference`, `ExLlamaV3`, `MLX`,
  `ik_llama.cpp`, or custom forks): record exact repo URL, version or commit, install or build
  steps, and serve an OpenAI-compatible endpoint so the same benchmark and Pi quality gates
  apply cleanly.
- Rebuild rule: one compiled binary per engine family on a machine runs every model that
  engine supports. Rebuild only when switching engine family, changing backend compile flags,
  or when a new model needs a newer commit for an architecture tag, projector, drafter, or
  kernel fix.
- Always inspect the actual model metadata and `chat_template` before writing server flags:
  - Confirm exact reasoning parameter names (for example, Muse Glimmer 1.5 uses
    `reasoning_effort`; Muse Glimmer 1.0 used `reasoning_strength`; Qwen 3.6/3.8 use
    `--reasoning off`).
  - Confirm whether thinking can be disabled or stays always on.
  - Confirm exact speculative drafter type (`draft-mtp`, `draft-dspark`, `draft-dflash`,
    `draft-dflash2`, or runtime-native equivalent) and optimal draft length for single vs.
    multi-stream concurrency.
  - Confirm exact vision/video projector (`mmproj` or runtime encoder) compatibility on CUDA,
    Metal, Vulkan, and CPU.

## C6. Pi Coding Agent alignment

- Always provide a complete `models.json` containing the full `providers` object, ready to save
  to `~/.pi/agent/models.json`.
- Enforce strict alignment between server flags and Pi config:
  - `id` equals `--alias`.
  - `baseUrl` port equals `--port`.
  - `contextWindow` equals per-slot `n_ctx_slot` (`--ctx-size / --parallel`), never the
    combined multi-slot total.
  - `maxTokens` is less than or equal to `--n-predict`.
- Never recommend DRY sampling (`--dry-multiplier`) for agent/tool loops (corrupts paths and
  identifiers, upstream `#20837`).
- When a guide supports multi-agent squads (`--parallel >= 2 --no-kv-unified`), include the
  `PI_CODING_AGENT_DIR` directory-instance snippet for `pi-subagents`.

## C7. File naming and index sync

- Place hardware guides inside their matching machine directory (`<Machine-Dir>/<Machine>-<Model>.md`)
  alongside one pinned setup file (`<Machine-Dir>/_<Machine>.setup.md`).
- When creating a new hardware directory, create `_<Machine>.setup.md` from
  `.aug/templates/hardware-setup.template.md` first, then create `<Machine>-<Model>.md` from
  `.aug/templates/model-guide.template.md`.
- Create sibling files for new model versions (for example `Dual-RTX6000-Muse-Glimmer-1.5.md`
  alongside `Dual-RTX6000-Muse-Glimmer.md`) rather than overwriting a working prior-generation
  guide.
- Every new or materially updated guide requires syncing all relevant index files (see
  `architectures/repo-map.md`):
  - `README.md` (model highlight section if new model, Hardware Configurations table, directory
    tree comment, Last Updated line).
  - `local-setup.md` (Model catalog table, per-model guide summary, Common Best Practices if
    model rules changed).
  - `agentic-harnesses.md` (when Pi/harness behavior or model template rules changed).
  - `.aug/architectures/repo-map.md` (if a new hardware directory was added).
  - `.aug/architectures/local-machine.local.md` (private, untracked; update if a local build
    tree or port changed on the operator's machine).

## C8. Hygiene

- After live benchmarking, stop all temporary test server processes, confirm target hardware
  returns to idle (`nvidia-smi` on CUDA, `rocm-smi` on ROCm, Activity Monitor or `vm_stat` on
  macOS), and delete temporary logs in `/tmp`.
- Post-benchmark sibling check and weight cleanup: before suggesting weight deletion, check
  `local-machine.local.md` and live hardware for other local GPUs that can run the downloaded
  quants, and ask whether the approver wants to test another local card or author companion
  `⚠️ Untested` guides from the measured results first. Then present a Keep vs. Delete table
  with exact sizes and reasons. Never delete model weights without explicit confirmation.
- Verify every relative Markdown link in new or edited files resolves on disk.
- Update `**Last Updated:** YYYY-MM-DD` on every edited guide with a concise parenthetical note.
- Check `git status --short` and `git diff --stat` before handoff. Leave commits and pushes to
  the approver.

<!-- /project -->

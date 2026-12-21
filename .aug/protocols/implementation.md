# Implementation Protocol

How we execute an approved plan one gated phase at a time, or run a single-guide direct change
(new hardware guide, guide update, or live re-benchmark). Authority and ownership live in
`AGENTS.md`.

## Preconditions

- Planned work: Plan Status is `APPROVED` or `IN PROGRESS`. If `DRAFT` or `PAUSED`, switch to
  planning.
- Live hardware work: confirm target hardware is idle (`nvidia-smi` on CUDA, `rocm-smi` on
  ROCm, Activity Monitor or `vm_stat` on macOS). If a target GPU is occupied, stop and ask the
  approver before you run a benchmark or server.

## Execution loop

1. Announce the phase and what it touches. Set Tracker state to `In progress`.
2. Execute only the downloads, builds, benchmarks, and file edits named in the phase Steps and
   Scope Map.
3. Run the required Verification gates (Hardware Gate for Tested phases; Docs Gate always).
   Fix anything they catch before handoff.
4. Hand off: measured highlights, files changed, any manual check for the approver, any
   small or medium `.aug/` optimizations applied (`file | change | why`), and any major
   `.aug/` proposals awaiting approval. Set Tracker state to `Verified`.
5. Wait for the approver's confirmation before advancing to the next phase or marking the plan
   `COMPLETE`. Never commit or push unless explicitly instructed.

## Obstacles and drift

Plans are roughly 80 percent; real hardware and fresh model releases bring surprises. Classify
each surprise before acting.

- Plan slip (minor path, filename, or port detail differs, intent unchanged): fix the plan, log
  it, mention at handoff.
- Tweak (small adjustment inside the phase's intent and files): on approver request or approval,
  add as a step and continue.
- Deviation (OOM at planned context, broken drafter or `mmproj`, upstream PR not yet merged,
  different quant winner, or new files required): stop. Report the measured finding, options,
  and recommendation. Wait for approval, then update the plan before editing guides.
- Repeated failure (an approach or build fails twice): stop patching. Diagnose root cause and
  treat the new direction as a deviation.
- Blocker (occupied GPU, missing upstream support, gated or missing HF artifact): stop and
  report cleanly.
- Unsure of the class: treat as a deviation.

## Direct changes

Primary daily loop for adding a single hardware guide (Tested or Untested), updating or
re-benchmarking one existing guide, or making targeted documentation fixes.

- Confirm target hardware, Tested vs Untested scope, storage paths (models and engine checkout
  location), and GPU availability before running any download, build, or server.
- Inspect the input source (Hugging Face repo, recipe such as `mia-ai.net`, or runtime repo)
  to confirm required engine/fork, exact artifact filenames, model metadata, and template
  requirements (`CONVENTIONS.md` C1, C5). Treat external recipes as hypotheses to verify.
- If working on an older guide, check its engine, flags, and template kwargs for deprecated
  patterns and modernize only that guide and its index rows (`CONVENTIONS.md` C1). Never
  cascade edits into unrelated guides or other hardware directories.
- For `✅ Tested` local guides: run the Hardware Verification Gate.
- For `⚠️ Untested` community guides: run the Remote-Hardware Safety Gate.
- Verify the target hardware directory has its `_<Hardware>.setup.md` file (for brand-new
  hardware, create `_<Hardware>.setup.md` from `.aug/templates/hardware-setup.template.md`
  first). Author the lean model guide from `.aug/templates/model-guide.template.md`, linking
  `## Build` to `_<Hardware>.setup.md#<anchor>`, and sync affected index files
  (`CONVENTIONS.md` C2, C7).
- Run the Docs and Cross-Ref Gate, apply any small or medium `.aug/` optimizations and list
  any major `.aug/` proposals (`AGENTS.md` Harness evolution), then hand off cleanly.
- If work expands past one guide into a multi-directory rollout, structural refactor, or a new
  technical track, pause and propose a plan (`AGENTS.md` Direct vs Plan).

## Graduating an Untested guide

Triggered when a user points a session at `.aug/AGENTS.md` and asks to run, test, or verify an
existing `⚠️ Untested` guide on their own physical hardware.

1. Read the target guide and inspect live hardware (GPU/chip, VRAM or unified RAM, driver or
   OS version, free disk space, occupied GPUs and ports). Check the guide for deprecated flags,
   outdated engine pins, or newer artifacts and modernize only this guide (`CONVENTIONS.md` C1).
2. Ask the user where to store models and engine checkouts. Respect secondary drives and
   existing local binaries before you pull or build.
3. Check whether an existing local engine binary meets the minimum commit and engine family.
   If a build is required, build in the user's chosen directory and report the exact binary path
   and version.
4. Download the primary weights (and optional drafter or `mmproj`) with `--local-dir` pointing
   to the user's model directory.
5. Run the Hardware Verification Gate below. Start at the safest baseline context, then step up
   to stretch presets while watching memory, thermals, and display stability.
6. Update the guide in place: promote `⚠️ Untested` to `✅ Tested`, record measured benchmark
   and live server numbers, and paste verbatim startup confirm lines.
7. Sync affected index files (`README.md`, `local-setup.md`, `agentic-harnesses.md` as needed).
8. Run the Docs and Cross-Ref Gate and hand off a PR-ready diff summary. Never commit or push
   without explicit approval.

## Hardware Verification Gate

Required for every `✅ Tested` guide, live re-benchmark, or Untested guide graduation.

1. Preflight: verify target hardware is idle (`nvidia-smi`, `rocm-smi`, or macOS monitor),
   target port is free (`ss -ltn` or `lsof`), and storage paths match the user's chosen
   directories (`CONVENTIONS.md` C4).
2. Engine check: confirm the exact runtime (stock `llama.cpp`, fork, `TensorFold`, `vLLM`,
   `SGLang`, or other engine) and version/commit support the target format, projector, and
   drafter before rebuilding (`CONVENTIONS.md` C5). Report the exact binary or environment path.
3. Raw speed: run the engine's native micro-benchmark when available (for `llama.cpp` engines:
   `llama-bench -p 512 -n 128 -ngl 99 -r 3`, plus `-fa 1` when supported on that backend)
   across candidate quants. If an alternate runtime has no standalone bench binary, measure
   clean single-stream prefill and decode via its HTTP endpoint and note the method.
4. Live server sweep: test the OpenAI-compatible HTTP server across single-stream (with and
   without drafter, greedy `temp=0.0` and official sampling) and target concurrent presets.
   Log exact memory used (VRAM or unified RAM in `MiB` and `GiB`), tokens/s, draft acceptance
   %, peak power (`W`), peak temperature (`C`), and clock throttle reasons when available.
   Report progress at each major milestone.
5. Quality and coherence verification:
   - Output validity: inspect generated code or text from the benchmark run for valid syntax,
     accurate answers, zero repetition loops, and zero mid-thought truncation.
   - Reasoning and effort control: verify `reasoning_content` separates cleanly from `content`
     and effort or toggle controls scale as documented.
   - Multi-step tool and path integrity: run a live OpenAI tool call (`ls` or file-path schema)
     and confirm exact uncorrupted paths, valid `tool_calls` JSON, and clean `finish_reason`.
   - Vision check (for VLMs with `mmproj`): run a synthetic image test verifying accurate
     recognition without repeated tokens.
   - Quant and KV fidelity: cite upstream KL divergence or Top-1 metrics when available, or run
     `llama-perplexity` when evaluating custom quants or low-bit KV caches (`turbo2`, `q4_0`).
6. Capture exact startup log lines (`n_slots`, `n_ctx_slot`, speculative config, listening
   line) for the guide's `## Confirm` section.
7. Teardown, sibling hardware check, and weight cleanup: stop all temporary test server
   processes, delete temporary `/tmp` logs, and confirm target hardware returns to idle.
   Before proposing weight deletion, check `local-machine.local.md` and live hardware for
   other local GPUs that can run the downloaded quants, and ask if the approver wants to test
   another local card or draft companion `⚠️ Untested` guides from these findings first. Then
   present a Keep vs. Delete table with exact disk sizes and wait for explicit approval before
   deleting any weights.

## Remote-Hardware Safety Gate

Required for every `⚠️ Untested` guide written for hardware not physically in hand.

1. Single-GPU desktop memory budget: assume the target GPU also drives the user's desktop,
   browser, and IDE unless headless. Compute and state explicit weights + KV cache + compute
   buffer + OS/display headroom against physical VRAM or unified-memory limits (`CONVENTIONS.md`
   C4, `architectures/platform-safety.md`). If the model cannot fit with both safe headroom
   and solid quality, do not ship a fragile guide; recommend a better-fitting model instead.
2. Artifact and source proof: confirm every HF filename (`hf models list`), model
   `context_length` and `chat_template` kwargs, and required upstream runtime build or PR.
3. Backend safety: verify against the matching section of `architectures/platform-safety.md`
   so every flag belongs to that exact backend and GPU generation (`CONVENTIONS.md` C4).
4. Safe smoke-test ladder: structure the guide's Confirm section to verify load -> first decode
   -> tool call at the safe baseline before trying stretch context or optional drafters.
5. Untested priming and no-account downloads: include a copy-paste **"Tune This Guide with
   Grok or Gemini"** box with exact raw GitHub URLs for `.aug/AGENTS.md`,
   `_<Hardware>.setup.md`, and the guide (so Grok/Gemini web chats fetch all three files
   directly and guide the user with short read-only check commands like `nvidia-smi` and
   `free -h`), frame the goal around real offline human work, and provide anonymous
   `hf download` and `curl -L -C -` download commands for public ungated repos (plus a 1-line
   note on creating a free optional HF account if rate-limited).
6. Feedback hook: include a short checklist of what a tester should report back (hardware
   revision, benchmark speed, memory used, tool-call pass) or note that they can run
   `.aug/AGENTS.md` to verify and graduate the guide directly.

## Docs and Cross-Ref Gate

Required before every handoff (Tested and Untested alike).

1. Filenames, setup links, and cross-references: every HF file, local path, relative Markdown
   link, and `#anchor` resolves; model guides link `## Build` to `_<Hardware>.setup.md#<anchor>`
   instead of duplicating CMake blocks.
2. Pi alignment: `models.json` contains full `providers` object, `id` matches `--alias`, port
   matches `--port`, `contextWindow` matches per-slot `n_ctx_slot`, `maxTokens <= --n-predict`.
3. Backend safety: zero leaked flags from another GPU architecture; loopback `--host 127.0.0.1`
   default; multi-GPU guides pin `CUDA_VISIBLE_DEVICES`, `--split-mode none`, and omit `pkill`.
4. Index sync: `README.md`, `local-setup.md`, and `agentic-harnesses.md` (plus
   `.aug/architectures/repo-map.md` for new hardware directories, and private
   `.aug/architectures/local-machine.local.md` if local ports or trees changed) reflect the
   change accurately.
5. Writing clarity: verify prose follows `protocols/writing.md` (ASD-STE100: short active
   sentences, one action per step, safety condition before action, consistent terms).
6. Status hygiene: `**Last Updated:**` updated; run `git status --short` and `git diff --stat`
   to confirm only intended files changed.

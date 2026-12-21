# Design Protocol

How clarity, safety, and structure are applied to every hardware guide, setup document, and
agentic workflow so a reader gets a working offline system in the fewest steps. `SOUL.md` is
the why. Loaded with planning, implementation, and direct changes in proportion to how reader
facing the work is.

## Sources

Precedence, highest first. Verify from the source when a decision needs it. Copy only exact
verified values into guides.

1. Physical hardware measurements and upstream runtime truth: live hardware telemetry, server
   and benchmark logs, model metadata and `chat_template`, upstream runtime source and PRs,
   and official model cards.
2. Repository conventions (`CONVENTIONS.md` C1 to C8): guide anatomy, truthfulness badges,
   hardware and backend isolation, Pi alignment, index sync.
3. `SOUL.md` Tenets and Canon: decide layout, hierarchy, and simplification where 1 and 2 leave
   room.

- Conflict between levels: stop and resolve from live truth or lift into an Open Decision.
- Registered truth sources (name | link | scope):

<!-- project -->

- Upstream llama.cpp | https://github.com/ggml-org/llama.cpp | master build tags, flags, PRs.
- TurboQuant fork | https://github.com/TheTom/llama-cpp-turboquant | `turbo*` KV cache types.
- PrismML fork | https://github.com/PrismML-Eng/llama.cpp | Ternary Bonsai 2 (`prism` branch).
- Alternate runtimes and forks | upstream repo (TensorFold, vLLM, SGLang, muse-inference,
  ExLlamaV3, MLX, ik_llama.cpp) | verified commit, flags, OpenAI API parity.
- Community recipes (such as `https://mia-ai.net/` or Unsloth docs) | starting hypothesis to
  verify against upstream code and live hardware.
- Hugging Face Hub (`hf` CLI) | https://huggingface.co | exact model filenames, sizes, cards.
- Pi Coding Agent | https://pi.dev | `models.json`, `PI_CODING_AGENT_DIR`, `pi-subagents`.

<!-- /project -->

## Design check

One line each, or `n/a`. Stop at the first answer that settles a question.

- Job: the target machine, target model, and primary workflow (solo interactive, multi-agent
  squad, vision, edge).
- Glance: Status (`✅ Tested` vs `⚠️ Untested`), primary weights, context per slot, VRAM, and
  headline speed visible in the opening callout and pin table.
- States: idle hardware precondition, expected startup confirm lines, failure/OOM/fallback
  guidance, and thermal or memory limits.
- Steps: fewest copy-paste steps from zero to running server and connected Pi session.
- Format: per-machine setup vs lean per-model recipe vs shared essay (`CONVENTIONS.md` C2),
  avoiding duplicated build or flag explanations.
- Composition: table vs code block vs short note hierarchy (`SOUL.md` Tenets).
- Corner: the likely next change this stays open to (new quant, second GPU mirror, companion
  machine port, engine upgrade, or per-hardware setup extraction).

## Applying it

- Planning: answers go in the plan's Design section. Tension becomes a phase Note. A real fork
  becomes an Open Decision.
- Implementation: a live hardware measurement or upstream behavior that disproves an assumption
  is a deviation (`protocols/implementation.md` Obstacles and drift).
- Every hardware directory opens with `_<Hardware>.setup.md` (created from
  `templates/hardware-setup.template.md` for new hardware), and every model guide stays lean
  (created from `templates/model-guide.template.md`) linking `## Build` to the setup file
  (`CONVENTIONS.md` C2).

## Verify

- Reader facing checks confirm:
  - Copy-paste commands contain zero placeholder typos and match the target OS path convention.
  - Every flag in the Primary command is supported by the stated engine build.
  - Status badge (`✅ Tested` vs `⚠️ Untested`) matches actual evidence in the guide.

<!-- project -->

- Also confirm for `Autarkic-LLM`:
  - Pi `models.json` has exact `id`, `baseUrl` port, per-slot `contextWindow`, and `maxTokens`.
  - No backend flags leaked from another GPU architecture (CUDA vs Metal vs Vulkan vs HIP).
  - Multi-GPU guides pin `CUDA_VISIBLE_DEVICES`, `--split-mode none`, and omit `pkill`.

<!-- /project -->

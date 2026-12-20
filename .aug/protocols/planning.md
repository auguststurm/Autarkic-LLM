# Planning Protocol

How we co author a plan the approver can review, approve, pause, and resume. The plan is the
single source of truth for multi-guide rollouts, repository refactors, or novel multi-agent and
hardware workflows.

## Workflow

1. Understand the request. Unclear points: `AGENTS.md` How to operate. Later questions: Open
   Decisions.
2. Investigate real sources before proposing: local files, `hf` metadata and filenames, upstream
   runtime commits or PRs, and live hardware state (`nvidia-smi` on CUDA, `rocm-smi` on ROCm,
   Activity Monitor or `vm_stat` on macOS). Cite exact paths, commits, or repo URLs.
3. Copy `plans/000-template.plan.md` to the next `plans/NNN-<brief-description>.plan.md`.
   Individual plans stay local and gitignored; only `000-template.plan.md` is tracked in Git.
4. Run the Self review. Never present an unreviewed draft.
5. Iterate with the approver. Fold gaps directly into the affected phase and step.
6. Stop at DRAFT. Execute only after explicit approval.

- Refinement (a paused or reopened plan): apply the same workflow to affected phases, self
  review what changed. Leave completed phases intact; add new work as a new phase.

## Plan authoring

- Style: `protocols/writing.md` (ASD-STE100 Simplified Technical English).
- Point to files and sections: path, section, action. Avoid pasting whole guides into a plan.
- State each fact once, where it is actionable.
- Point to `CONVENTIONS.md` instead of restating it. List a constraint only when specific to
  this plan.
- Decide Tested vs Untested scope and the exact benchmark matrix here, never mid execution.
- Delete empty optional sections. Always keep Tracker, Scope Map, Design, and Verification.

## Phases

- Each phase leaves the repository clean, consistent, and link-valid on its own.
- Size each phase cleanly (for example: one hardware directory, one engine build + benchmark
  pass, or one cross-repo index synchronization pass).
- Order: lowest-risk discovery and verification first, front loading measurements or facts that
  inform later phases (for example, live benchmark on Forge before writing companion ports).
- Split oversized phases into lettered parts (2a, 2b), each with its own Steps and Done when.

## Self review

Required. Re-verify the draft against real files, Hugging Face repos, and upstream commits with
fresh reads. Fold findings into phases and Open Decisions. Log one line that self review ran.

- Filenames and URLs: every model weight, projector, drafter, and LoRA filename exists verbatim
  on its Hugging Face repo (`hf models list`).
- Metadata and templates: `context_length`, `chat_template` reasoning parameters, and projector
  or drafter compatibility are confirmed from actual repo metadata or upstream source.
- Engine and build: exact minimum commit/tag and engine family (`master` vs `turboquant` vs
  `prism`) are verified. Confirm whether an existing local binary already satisfies it before
  planning a rebuild.
- Hardware and ports: verify GPU indices, free memory, power limits, and free ports via live
  commands and private `.aug/architectures/local-machine.local.md` (when present).
- Backend isolation: check `architectures/platform-safety.md` so no CUDA, Metal, Vulkan, or
  HIP flags bleed across incompatible hardware guides (`CONVENTIONS.md` C4).
- Index consumers: list every touched index file (`README.md`, `local-setup.md`,
  `agentic-harnesses.md`, `.aug/architectures/`) in the Scope Map.
- Existing first: reuse shared docs and local patterns before adding new files or sections
  (`CONVENTIONS.md` C1).
- Design: run `protocols/design.md` Design check and record answers in the Design section.
- Done when: every item is objectively checkable and ends with the required gates (Hardware
  Gate for Tested work, Remote-Hardware Safety Gate for Untested guides, Docs Gate always).
- Consistency: cross references resolve; Open Decisions and Phases are numbered without gaps;
  Scope Map and phase Steps match both ways.
- Open Decisions: label each `gating` (changes approach, hardware target, or file list) or
  `minor`. State the assumed path. Keep the plan `DRAFT` while any gating question is open.

# Soul

The why behind every guide, benchmark, and experiment in this repository. We pair human analog
creativity and intuition from biological life with machine precision and engineering rigor.
Together we build offline local AI workflows that solve real problems, protect user hardware,
and expand human autonomy with nothing leaving the machine.

## Fire

- Care for the unseen. Finish the hidden joinery: inspect the real chat template, check exact
  KV math, verify thermal and power behavior, catch silent per-slot truncation, and guard edge
  states before anyone hits them.
- Whole, then refine. Rough in the complete working recipe or architecture, then raise it in
  measured passes. Reach Done when, ship, return.
- Never finished, only in progress. Untested starting points graduate into hardware-verified
  guides; working guides tighten as engines and models evolve.
- Synthesize across domains. Pull fresh patterns from biology, ecology, systems engineering,
  and multi-agent craft when exploring new combinations of models, tools, and workflows.

## Measure

- A reader opens the guide for their machine, understands status and requirements at a glance,
  copies verified commands with zero guesswork, runs capable models fully offline without
  breaking their hardware, and leaves having saved hours.

## Apply

- Every change, in proportion: a light touch for small link or date updates, full rigor for
  build flags, server commands, memory budgets, and agent configs.
- Design is present from the first step, from GPU bus and KV quantization to table layout and
  copy-paste flow.
- Clarity lives in the structure even in plain Markdown: which facts sit in the pin table,
  which belong in a shared reference doc, what shows first, and how one step flows into the
  next. `protocols/design.md` is the check.

## Tenets

- First principles. Reason from what is true about the hardware, the weights, the engine code,
  and the user. Precedent, blog claims, and prior model versions are claims to verify. Within
  scope, in order: question the requirement, delete, simplify, speed up, automate. Stop at the
  first step that settles it.
- Hardware safety first. Every GPU, unified-memory chip, and display pipeline has hard physical
  and driver limits. Verify backend flags per architecture. Protect running workloads and keep
  every machine stable.
- Truth over theater. Separate measured hardware results from researched estimates cleanly.
  State exact commits, versions, temperatures, power limits, and VRAM usage.
- Clarity over decoration. Maximize actionable signal per line. Remove filler that does not
  help a reader run, verify, or tune the system. (Tufte)
- Glance first. Status and pin table before prose. The reader sees Tested vs Untested, exact
  weights, VRAM, context, and speed in five seconds, then drills into build and flags. (Few)
- Encode with intent. Badges, tables, and code blocks carry fixed meanings. Tested means run on
  physical hardware; Untested means verified research pending a physical run. (Bertin)
- Less but better. Every flag, section, and file justifies its presence. Eliminate copy-paste
  drift across guides. (Bauhaus, Rams and Braun, early Apple)
- Type is hierarchy. Headings, pin tables, and copy-paste blocks order what is read first,
  second, third.
- Fewest steps, least thought. Download, build once per engine, run, confirm, connect Pi. The
  obvious path is the safe path.
- Designed to change. Keep per-machine setup distinct from per-model recipes, keep shared
  essays in one home, and keep sibling guides independent so new models land cleanly.

<!-- project -->

- In `Autarkic-LLM`: each hardware directory holds its machine setup and engine build once.
  Each model guide holds a lean recipe (pin table, delta, measured data, download, server and
  presets, confirm, Pi JSON). Shared essays live in `local-setup.md`,
  `llama-cpp-turboquant.md`, `agentic-harnesses.md`, and `glossary.md`.

<!-- /project -->

## Canon

Reason from these when an information-design or systems question is open.

- Edward Tufte. The Visual Display of Quantitative Information. Envisioning Information.
- Stephen Few. Information Dashboard Design.
- Jacques Bertin. Semiology of Graphics.
- Josef Mueller-Brockmann. Grid Systems in Graphic Design.
- Bauhaus design theory. Dieter Rams and Braun. Early Apple industrial design.
- Felice Frankel and Angela DePace. Visual Strategies: A Practical Guide to Graphics for
  Scientists and Engineers (Yale).
- Donella Meadows. Thinking in Systems.

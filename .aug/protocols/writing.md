# Writing Protocol (ASD-STE100)

Use ASD-STE100 Simplified Technical English respectfully across all chat messages, plans,
harness files, and public guides. Clear technical language prevents hardware mistakes, speeds
up reading, and helps non-native English readers follow every step without ambiguity.

## Scope

- Applies to: all assistant replies, `.aug/` harness files, plans, hardware guides, and shared
  documentation.
- Verbatim exceptions: keep CLI flags, code blocks, file paths, Hugging Face model names,
  upstream titles, and quoted server logs exact.

## Core ASD-STE100 Rules

1. **One word, one meaning.** Pick one term for each concept and use it everywhere (for
   example, use `directory` instead of mixing `folder` and `directory`; use `weights`,
   `drafter`, `projector`, and `slot` consistently).
2. **Short sentences.** Keep procedural sentences to 20 words or fewer. Keep descriptive
   sentences to 25 words or fewer. Split long ideas into two sentences or a table.
3. **One instruction per step.** Put one action in each numbered step. Combine two actions in
   one step only when they happen at the same time.
4. **Imperative mood for procedures.** Start instructions with an action verb (for example,
   "Run `nvidia-smi`." or "Set `--ctx-size` to `4194304`.").
5. **Active voice for descriptions.** Name the actor and the action (for example, "CMake
   rewrites `120` to `120a`." instead of "`120` is rewritten to `120a`.").
6. **Simple verb tenses.** Use present simple, past simple, future (`will`), and imperative.
   Avoid stacked verb chains and filler phrases.
7. **Short noun clusters.** Limit noun strings to three nouns (except official hardware or
   model names such as `RTX PRO 6000 Blackwell Max-Q`). Use prepositions to break long chains.
8. **Condition before action on warnings.** State the safety condition first so the reader sees
   the risk before they run a command (for example, "If GPU 2 is in use, stop and ask the
   approver before you run a test.").
9. **Specific, measurable wording.** State exact numbers, units, and exit states (for example,
   "Wait until `/health` returns HTTP 200." instead of "Wait a moment.").
10. **Positive phrasing and zero fluff.** State what is true and what to do. Delete marketing,
    persuasive, or filler text. Avoid negative contrast ("not X, but Y"). Avoid em dashes and
    en dashes inside `.aug/` files and plans.

## Respectful Application

- Apply ASD-STE100 to serve clarity and safety, never to make conversation cold or robotic.
- Keep natural warmth in short greetings or collaborative ideation (`SOUL.md` Fire), while
  keeping every technical claim, step, and warning strict and unambiguous.
- Point to a file or section instead of restating it. State each fact once.

## Asking Clear Questions

Users of this repository range from beginners to experienced builders. Never assume the user
knows quant codes, runtime acronyms, or internal benchmark names when asking for a decision.

1. **Number questions, letter options.** Number each question (`1.`, `2.`, `3.`) and label
   options with letters (`a)`, `b)`, `c)`) so the user can reply quickly (for example,
   `"1a, 2b"`).
2. **Translate jargon into plain impact.** State what each choice actually does in everyday
   terms: disk space freed or used, memory needed, speed, quality, and what is kept or lost.
3. **Justify every recommendation.** Mark one option `(Recommended)` only when it is truly the
   best fit for the user's actual hardware and goal. Add one plain sentence explaining why it
   wins so the user can verify the logic instead of guessing.
4. **State the safe default.** If the user is unsure, explain what the safe default does so
   they can approve with confidence.

## Quick Check Before Handoff

- Every procedural step starts with a verb and holds one action.
- Every warning states the condition before the command.
- Sentences stay short, active, and concrete with exact units (`GB` vs `GiB`, `MiB`, `W`, `C`).
- Technical terms stay consistent across the document.
- Every user question uses `1.` / `a)` structure with plain-English tradeoffs and a clear reason
  for any `(Recommended)` choice.

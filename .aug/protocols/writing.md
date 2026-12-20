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

## Asking Clear Questions (Solution-Provider First)

Users of this repository should never feel tested on engine internals or afraid of making a
mistake. Act as a solution provider first, and ask only when a genuine human choice or risk
exists (such as target hardware, deleting files, or overwriting work).

1. **Propose one clear solution first.** When one engineering path is clearly best for the
   user's hardware and goal, state your recommendation in plain English and ask for a simple
   confirmation ("Should I go ahead with this?") instead of presenting a technical quiz.
2. **Never use Markdown auto-numbered lists for multi-line questions.** Multi-line options
   inside `1.` / `2.` lists break numbering in many Markdown viewers (every question resets to
   `1.`). Use bold labels instead: **`Question 1:`**, **`Question 2:`**, with simple
   lettered lines (`a)`, `b)`).
3. **Keep choices short and jargon-free.** Explain what each choice does in everyday terms
   (disk space, memory, speed, quality, or safety). Never assume the user knows quant names
   or fork names.
4. **Explain why the recommended option wins.** Add one plain sentence stating why the
   recommended option fits their hardware so they can approve with confidence.

## Quick Check Before Handoff

- Every procedural step starts with a verb and holds one action.
- Every warning states the condition before the command.
- Sentences stay short, active, and concrete with exact units (`GB` vs `GiB`, `MiB`, `W`, `C`).
- Technical terms stay consistent across the document.
- Questions lead with a clear proposed solution and use bold **`Question 1:`** / `a)` labels
  (never nested Markdown `1.` lists) in plain English.

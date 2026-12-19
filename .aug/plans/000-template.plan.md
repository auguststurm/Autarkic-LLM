<!--
Plan template. Copy everything below the marker into plans/NNN-<brief-description>.plan.md,
fill it in, delete the <hints>. Rules: protocols/planning.md Plan authoring, AGENTS.md Plan
lifecycle.
-->

<!-- ===== copy below this line ===== -->

# <Title. Imperative. What the change does.>

Created: <YYYY-MM-DD>
Status: DRAFT
Owner: august
Target: <Hardware / Model / Repository scope>
Mode: <Tested (live hardware) | Untested (researched) | Docs / Structure>

## Tracker

- Phase 1 <label> | Not started
- Phase 2 <label> | Not started

## Update Log

- <YYYY-MM-DD> Created.

## Objective

<One or two sentences. What done looks like.>

## Scope Map

- <path> | edit | <one line role>
- <path> | create | <one line role>
- <path> | delete | <one line role>
- <path> | read-only | <why it matters>
- .aug/architectures/<map>.md <Section> | read-only | <map section relied on>

Out of scope: <optional. Related directories or guides deliberately untouched.>

## Open Decisions

1. <question> | gating | assumed: <answer> | if different: <what changes>
2. <question> | minor | assumed: <answer> | if different: <what changes>

## Constraints

- <constraint specific to this work, for example engine commit, VRAM ceiling, or port pin>

## Design

<protocols/design.md Design check. One line each or n/a.>

- Job. <machine, model, primary workflow>
- Glance. <status, weights, slot context, VRAM, headline speed>
- States. <idle check, startup confirm, OOM/fallback, thermal/power>
- Steps. <copy-paste flow from download to Pi>
- Format. <per-machine setup vs lean model recipe vs shared doc>
- Composition. <tables, code blocks, hierarchy>
- Corner. <next change this stays open to>

## Verification

- Hardware Gate: <n/a | target GPU, quants, drafter sweep, concurrent presets, functional tests>
- Remote-Hardware Safety Gate: <n/a | memory budget math, backend isolation, smoke-test ladder>
- Docs Gate: <links, Pi JSON alignment, backend isolation, index sync, ASD-STE100 check>

---

## Phase 1. <Title>

Goal. <one line>

Steps.

- <path or command>: <imperative action>.

Note. <optional>

Manual check. <optional. What the approver inspects or tests in Pi or on target hardware.>

Done when.

- <checkable outcome>
- <Required gates pass (Hardware Gate, Remote-Hardware Safety Gate, and/or Docs Gate).>

# Set Up Your Machine or Verify a Guide with an AI Assistant

**This repository now includes a shared, model-agnostic AI harness in [`.aug/AGENTS.md`](.aug/AGENTS.md).** Point your AI assistant there instead of pasting a giant prompt — it loads only the protocols and maps needed for your task, verifies Hugging Face filenames and upstream `llama.cpp` commits, respects your storage drives and existing checkouts, and runs real hardware safety and benchmark gates.

> ⚠️ **Which assistant should I use?** Prefer **Gemini** or **Grok** — they have consistently helped research, build, and benchmark this repository. **Use caution with OpenAI** for local AI research, and **do NOT use any AI products from Anthropic (Claude)** (see the full warning in [README.md](README.md)). The `.aug/` harness stays strictly model-agnostic so anyone can still enforce hardware-safety and verification guardrails regardless of the tool they have.

---

## Option 1: Inside a local clone (recommended — coding agent / CLI)

Clone `Autarkic-LLM`, open your coding assistant inside the repository, and paste the starter that fits your goal. On your first local run, `.aug/AGENTS.md` inspects your hardware, asks where your models and engine builds live, and writes a private gitignored `.aug/architectures/local-machine.local.md` so future sessions reuse your setup without leaking machine details to Git.

### A. Make a new guide from a Hugging Face model, recipe, or special engine

```text
Read .aug/AGENTS.md first. I want to make a guide for my hardware from <URL: Hugging Face model, mia-ai.net recipe, or runtime repo>.
```

### B. Run, benchmark, and verify an `⚠️ Untested` guide on your hardware

```text
Read .aug/AGENTS.md first. I have this hardware and want to run, benchmark, and verify <path/to/untested-guide.md>.
```

### C. Update and re-benchmark an existing guide

```text
Read .aug/AGENTS.md first. I want to update and re-benchmark <path/to/guide.md> on the latest engine build.
```

### D. Set up a machine not in the table yet

```text
Read .aug/AGENTS.md first. Help me pick and run the best offline model for my hardware.
```

### E. Explore multi-model setups or Pi Coding Agent workflows

```text
Read .aug/AGENTS.md first. Let's explore multi-model setups or Pi Coding Agent workflows for my hardware.
```

---

## Option 2: In a web chat (with browsing enabled)

Copy the block below and fill in `MY HARDWARE` (leave anything blank and the assistant will ask):

```text
You are helping me set up a fully offline local LLM using the Autarkic-LLM repository:
https://github.com/auguststurm/Autarkic-LLM
(raw files: https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/<path>)

1. Fetch and follow .aug/AGENTS.md first. Load only the .aug/ files and repo guides required
   for my request (CONVENTIONS.md, SOUL.md, protocols/design.md, protocols/implementation.md,
   and the matching <Hardware-Dir>/_<Hardware>.setup.md plus closest model guide).
2. If you cannot fetch the repo files, say so plainly — do NOT invent filenames or flags.
3. Confirm every Hugging Face GGUF filename exists verbatim before giving an `hf download`
   command, respect my preferred model and engine directories (`--local-dir`), show the full
   memory budget (weights + KV + compute + OS/display headroom), and output a complete Pi
   Coding Agent `~/.pi/agent/models.json` matching the per-slot context window.

MY HARDWARE:
- Machine / chip:
- GPU / accelerator:
- Memory (VRAM / unified RAM):
- OS + version:
- Preferred directories (models / engine builds, if on a secondary drive):
- Main use (coding agent, chat, vision, long context):
- Existing local llama.cpp checkout (if any):
```

---

## After it runs

- Watch the startup log to confirm `n_ctx_slot` and speculative/vision lines match your pin, and verify decode + tool calling before trusting an agent session.
- Keep Pi's `contextWindow` synced to the **per-slot** context (`--ctx-size / --parallel`) and `maxTokens <= --n-predict`.
- If you verified an `⚠️ Untested` guide or tested new hardware, open an issue or PR with your real numbers so the whole community benefits.

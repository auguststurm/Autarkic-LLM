# <Hardware Name> (<Memory>) - <Model Name>

<!-- Choose ONE status callout and delete the other -->
> ✅ **Tested** on this hardware (**YYYY-MM-DD**) with `llama.cpp` `master` **`<commit/build>`** and **Pi Coding Agent**. Measured numbers below.

> ⚠️ **Not yet tested** on this hardware (researched **YYYY-MM-DD** from upstream `<engine>` `<commit>` and verified Hugging Face metadata). Run the safe smoke-test ladder below before relying on it for agentic work.

<!-- For ⚠️ Untested guides ONLY: keep this 3-URL tuning box (delete for ✅ Tested guides) -->
> ### Tune This Guide with Grok or Gemini (or Local `.aug/AGENTS.md`)
>
> Paste this prompt into **Grok** or **Gemini** (web chat with browsing) or into a local coding agent inside your clone so it tunes this guide safely to your exact VRAM, RAM, OS, and drive for real offline work:
>
> ```text
> Fetch and follow these three files from Autarkic-LLM before answering:
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/.aug/AGENTS.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/<Hardware-Dir>/_<Hardware>.setup.md
> - https://raw.githubusercontent.com/auguststurm/Autarkic-LLM/main/<Hardware-Dir>/<Hardware>-<Model>.md
>
> Help me set up and tune this model on my hardware for real offline work. Ask me to run short
> read-only checks (like nvidia-smi, free -h, or Activity Monitor) first so we size context and
> offload safely for my exact system.
> ```

<One short paragraph: hardware, OS/backend, port, alias, idle check, and link to [_<Hardware>.setup.md](_<Hardware>.setup.md).>

| Pin | Value |
| --- | --- |
| **Status** | `✅ Tested YYYY-MM-DD` or `⚠️ Untested (researched YYYY-MM-DD)` |
| **Weights** | `<exact verified GGUF filename>` (`<size GiB>`) |
| **Drafter / Projector** | `<verified drafter or mmproj filename, or None>` |
| **Context and Slots** | `--ctx-size <total>`, `--parallel <N>` (`<N> x <per-slot>`) |
| **KV Cache** | `q8_0` / `q8_0` |
| **Output** | `--n-predict <tokens>` |
| **Sampling** | `temp <val>` · `top_p <val>` · `top_k <val>` · `min_p <val>` |
| **Thinking** | `<exact chat_template parameter or --reasoning flag>` |
| **Binary** | `ggml-org/llama.cpp` `master` (`<min commit/build>+`), see [_<Hardware>.setup.md](_<Hardware>.setup.md#upstream-master) |

<!-- Include for ✅ Tested guides (measured numbers) OR ⚠️ Untested guides (explicit Memory Budget Math) -->
## Measured on This Card / Memory Budget Math

- State exact weights + KV cache + compute buffer + OS/display headroom against physical VRAM or unified memory.
- For `✅ Tested` guides, record `llama-bench` (`pp512`, `tg128`), live single-stream and concurrent `t/s`, VRAM (`MiB` / `GiB`), peak power (`W`), peak temperature (`C`), and functional verification summary.

## Weights (No Hugging Face Account Needed)

Verified public Hugging Face repository: [<org/repo>](https://huggingface.co/<org/repo>). No account is required for public ungated repos (create a free optional HF token only if you hit anonymous rate limits).

### Method A - `hf download` (recommended)

```bash
mkdir -p <weights-dir>/<Model-Subdir>
hf download <org/repo> \
  <exact-filename.gguf> \
  --local-dir <weights-dir>/<Model-Subdir>
```

### Method B - Zero-install `curl` fallback (auto-resumes)

```bash
mkdir -p <weights-dir>/<Model-Subdir>
cd <weights-dir>/<Model-Subdir>
curl -L -C - -o <exact-filename.gguf> \
  "https://huggingface.co/<org/repo>/resolve/main/<exact-filename.gguf>"
```

## Build

Follow [_<Hardware>.setup.md#upstream-master](_<Hardware>.setup.md#upstream-master). Requires upstream `ggml-org/llama.cpp` `master` **`<min-commit-or-build>` or newer** (`<key PRs or arch tag>`).

## Server

### Primary

```bash
cd <engine-dir>/build/bin

./llama-server \
  --model <weights-dir>/<Model-Subdir>/<exact-filename.gguf> \
  --alias <model-alias> \
  --host 127.0.0.1 --port 8080 \
  --ctx-size <total-ctx> \
  --parallel <N> \
  --n-gpu-layers all \
  --split-mode none \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --jinja \
  --temp <val> --top-p <val> --top-k <val> --min-p <val> \
  --n-predict <tokens>
```

### Presets and Flag Notes

| Preset | Quant | Slots x Context | Est. / Measured Memory | Notes |
| --- | --- | --- | --- | --- |
| **Primary** | `<quant>` | `<N> x <slot>` | `<GiB>` | Default safe config |

## Confirm

1. Confirm load log prints `n_slots = <N>` and `n_ctx_slot = <per-slot>`.
2. Confirm idle/loaded memory (`nvidia-smi`, `rocm-smi`, `free -h`, or Activity Monitor) leaves safe OS headroom.
3. Run one short decode and one tool-calling smoke test before starting a long agent session:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"<model-alias>","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}'
```

## Pi `models.json`

Save this complete file to `~/.pi/agent/models.json` (`mkdir -p ~/.pi/agent`) and restart Pi.
Keep `contextWindow` equal to per-slot `n_ctx_slot` and `maxTokens <= --n-predict`.

```json
{
  "providers": {
    "llama-cpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "1337",
      "models": [
        {
          "id": "<model-alias>",
          "name": "<Human Name> (<Hardware>)",
          "contextWindow": 131072,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

## See Also

- Machine setup and engine build: [_<Hardware>.setup.md](_<Hardware>.setup.md)
- Pi Coding Agent rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** YYYY-MM-DD (lean model guide template)

# Local Machine Map (Template)

Copy this file to `.aug/architectures/local-machine.local.md` and fill in your machine.
Keep `*.local.md` ignored in `.gitignore` so private hardware details never enter Git or leak
onto another user's system. Live system commands always outrank this map.

## Compute Hardware

- OS and kernel: <Ubuntu 24.04 / macOS 15 / Windows 11 + WSL2>
- Toolchain and driver: <CUDA / ROCm / Vulkan / Xcode Metal version>
- Architecture pin: <sm_120 / sm_89 / gfx1100 / Apple M4>

| Index | Device | Bus / ID | Memory | Power / Thermal Cap | Role / Notes |
| --- | --- | --- | ---: | --- | --- |
| 0 | <GPU or SoC> | <bus or n/a> | <VRAM or unified RAM> | <default or cap> | <desktop / primary LLM> |

## Storage

- Preferred drive for models: <path, for example /data/AIML/models or ~/Documents/AIML/models>
- Preferred drive for engine checkouts: <path, for example /data/AIML or ~/Documents/GitHub>
- Always pass `--local-dir <models-path>/<model-dir>` to `hf download`.

## Engine Build Trees

| Path | Engine / Branch | Verified Build | Serves |
| --- | --- | --- | --- |
| <path> | <llama.cpp master / turboquant / prism / TensorFold / vLLM / SGLang> | <build / commit> | <models> |

## Port Registry

| Port | Device Index | Model / Guide | Alias |
| --- | ---: | --- | --- |
| 8080 | 0 | <model> | <alias> |

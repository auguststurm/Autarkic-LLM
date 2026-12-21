# Forge Trinity (3-GPU Workstation) - Machine Setup and Host Prep

Shared host setup for running three simultaneous `llama-server` processes across one RTX PRO
2000 (16 GB) and two RTX PRO 6000 Blackwell Max-Q (96 GB each) cards in `Forge-Trinity/`.

| Spec | Value |
| --- | --- |
| **Hardware** | 1x RTX PRO 2000 Blackwell (16 GB, display) + 2x RTX PRO 6000 Blackwell Max-Q (96 GB each) |
| **Memory** | 16 GB + 96 GB + 96 GB GDDR7 (208 GB total VRAM) |
| **OS and Backend** | Ubuntu Linux / CUDA `sm_120` (`120a`) |
| **Default Weights Directory** | `/data/AIML/models` |
| **Shared Binary** | Reuse the Blackwell `sm_120` build from [../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#upstream-master) |
| **Safety Rule** | Pin every GPU by immutable `GPU-<uuid>` before unplugging monitors; lock `--host 0.0.0.0` ports with `ufw` |

Shared OS prerequisites and Hugging Face CLI setup: [local-setup.md](../local-setup.md#1-prerequisites).

## Upstream Master

All three cards are Blackwell (`sm_120`) and share one compiled `llama-server` binary. Do not
build a separate copy here; follow
[../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#upstream-master](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md#upstream-master)
(or `#legacy-turboquant-fork` if reusing an existing `llama-cpp-turboquant` checkout).

Confirm all three CUDA devices appear before assigning UUIDs:

```bash
./llama-server --version
./llama-server --list-devices
```

## GPU UUID Pinning

Unplugging monitors or rebooting can shift numeric CUDA indices (`0`, `1`, `2`), and identical
RTX PRO 6000 cards share one product name. Query each card's immutable `GPU-<uuid>` and PCI bus
ID once:

```bash
nvidia-smi --query-gpu=index,pci.bus_id,name,uuid,memory.total,memory.used --format=csv
```

Export named UUID variables in `~/.profile` (`GPU_LFM`, `GPU_QWEN38`, `GPU_CODER`, or your own
card roles) and verify that each `CUDA_VISIBLE_DEVICES="$GPU_..." llama-server --list-devices`
returns exactly one GPU before starting servers.

## Network and Firewall

`llama-server` ignores Pi's `apiKey`. Whenever you bind `--host 0.0.0.0` for LAN access, allow
only specific client IP addresses through `ufw` after verifying SSH stays active:

```bash
sudo apt install -y openssh-server tmux
sudo systemctl enable --now ssh
sudo ufw allow OpenSSH
sudo ufw default deny incoming
sudo ufw default allow outgoing
```

Add one `sudo ufw allow from <client-ip> to any port <port> proto tcp` rule per exposed server
port, then run `sudo ufw enable && sudo ufw status verbose`.

## Headless Mode

Keep the boot default at `graphical.target` (`systemctl get-default`). To reclaim display VRAM
on the RTX PRO 2000 for headless serving:

1. Open an SSH session from another computer while the desktop is up.
2. Run `sudo systemctl isolate multi-user.target` to stop GDM without dropping SSH.
3. Unplug monitors and verify `nvidia-smi` shows all three GPUs (run `sudo nvidia-smi -pm 1` if
   a card sleeps).
4. Start each `llama-server` inside its own `tmux` session so closing SSH never terminates a
   running server.
5. To return to the desktop, stop the display-card server, reconnect monitors, and run
   `sudo systemctl isolate graphical.target`.

## See Also

- Blackwell `sm_120` build commands: [../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md](../Dual-RTX6000-192GB/_Dual-RTX6000.setup.md)
- Shared prerequisites and GGUF catalog: [local-setup.md](../local-setup.md)
- Pi Coding Agent and harness rules: [agentic-harnesses.md](../agentic-harnesses.md)
- Repository index: [README.md](../README.md)

**Last Updated:** 2026-12-20 (extracted shared Forge Trinity multi-GPU host setup guide)

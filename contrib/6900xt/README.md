# RX 6900 XT launcher setup

These are copies of the files that run Citron on the 6900 XT. Run `./install.sh` to put them back in place.

| File | Installed to | Purpose |
|---|---|---|
| `citron.fish` | `~/.config/fish/functions/` | `citron start [stock\|alt] \| stop \| status \| log` |
| `citron.service` | `~/.config/systemd/user/` | Systemd user unit (not enabled at boot) |
| `gpu.sh` | `../tools/` | Holds the GPU lock while a job runs, so only one model instance uses the 16 GiB card |
| `bench.sh` | `../tools/` | Benchmark that prints one summary line, e.g. `bench.sh LABEL PROMPT CONTEXT BATCH LIMIT` |
| `opencode.json` | merge into `~/.config/opencode/opencode.json` | OpenCode provider `citron`, with reasoning levels off/low/high/xhigh |

## Machine-specific values
- **Model paths:** under `/mnt/samsung970/models/`. They are set in `citron.fish` and `citron.service`.
- **GPU PCI address:** `0000:03:00.0`. VRAM is read from `/sys/bus/pci/devices/…/mem_info_vram_used`.
- **Server address:** `127.0.0.1:8080`.
- **OpenCode model key:** must match the GGUF `general.name` (`Qwen4 35B A3B GSQ-RCO`), because the server rejects any other model name.

# RX 6900 XT launcher setup

These are copies of the files that run Citron on the 6900 XT. Run `./install.sh` to put them back in place.

| File | Installed to | Purpose |
|---|---|---|
| `citron.fish` | `~/.config/fish/functions/` | `citron start [stock\|alt] \| stop \| status \| log \| pause \| resume` |
| `citron.service` | `~/.config/systemd/user/` | Systemd user unit (not enabled at boot) |
| `gpu.sh` | `../tools/` | Holds the GPU lock while a job runs, so only one model instance uses the 16 GiB card. Jobs wait while `citron pause` is on or a Steam game runs; the server (`CITRON_GPU_PRIORITY=1`) ignores the pause |
| `bench.sh` | `../tools/` | Benchmark that prints one summary line, e.g. `bench.sh LABEL PROMPT CONTEXT BATCH LIMIT` |
| `citron-firewall.nft`, `citron-firewall.service` | `/etc/nftables.d/`, `/etc/systemd/system/` | Restrict port 9931 to this PC and the Unraid server. Install with `install-firewall.sh` |
| `opencode.json` | merge into `~/.config/opencode/opencode.json` | OpenCode provider `citron`, with reasoning levels off/low/high/xhigh and image input |

## Machine-specific values
- **Model paths:** under `/mnt/samsung970/models/`. They are set in `citron.fish` and `citron.service`. `citron.service` also loads the vision projector (`MMPROJ`, `qwen4-vision/Qwen4-35B-A3B-mmproj-BF16.gguf`) for image input.
- **GPU PCI address:** `0000:03:00.0`. VRAM is read from `/sys/bus/pci/devices/…/mem_info_vram_used`.
- **Server address:** `0.0.0.0:9931`, so the Unraid server can reach it. Set `LISTEN=127.0.0.1:9931` in `~/.config/citron/citron.env` to keep it on this PC only.
- **Firewall:** Citron has no authentication. `citron-firewall.nft` lets only this PC and the Unraid server's MAC address (`aa:bb:cc:dd:ee:ff`) reach port 9931, and drops everything else. Install it once with `./install-firewall.sh` (needs sudo). `citron.service` refuses to listen beyond loopback while `citron-firewall.service` is inactive.
- **OpenCode model key:** must match the GGUF `general.name` (`Qwen4 35B A3B GSQ-RCO`), because the server rejects any other model name.

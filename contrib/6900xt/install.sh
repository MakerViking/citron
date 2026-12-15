#!/bin/bash
# Restore the RX 6900 XT launcher setup from this directory.
# Layout assumed: this repo is checked out at ~/Koding/projects/citron/src.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)   # ~/Koding/projects/citron

install -Dm755 "$here/gpu.sh"   "$root/tools/gpu.sh"
install -Dm755 "$here/bench.sh" "$root/tools/bench.sh"
install -Dm644 "$here/citron.service" ~/.config/systemd/user/citron.service
install -Dm644 "$here/citron.fish"    ~/.config/fish/functions/citron.fish
systemctl --user daemon-reload

echo "Installed. Start with: citron start   (open a new fish shell first)"
echo "OpenCode: merge the \"citron\" provider from $here/opencode.json into ~/.config/opencode/opencode.json"

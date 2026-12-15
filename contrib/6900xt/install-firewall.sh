#!/bin/bash
# Install the Citron port-9931 firewall rule (needs sudo). Run once.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
sudo install -Dm644 "$here/citron-firewall.nft" /etc/nftables.d/citron.nft
sudo install -Dm644 "$here/citron-firewall.service" /etc/systemd/system/citron-firewall.service
sudo systemctl daemon-reload
sudo systemctl enable --now citron-firewall.service
sudo nft list table inet citron

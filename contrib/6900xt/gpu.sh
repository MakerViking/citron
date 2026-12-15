#!/bin/bash
# Serialize all GPU work: only one 14 GiB model instance fits on the 16 GiB card.
exec flock /tmp/citron-gpu.lock "$@"

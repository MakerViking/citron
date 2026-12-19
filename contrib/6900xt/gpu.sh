#!/bin/bash
# Serialize all GPU work: only one 14 GiB model instance fits on the 16 GiB card.
#
# Jobs also wait, before taking the lock, while the card is reserved for the
# user: `citron pause` (until `citron resume`) or while a Steam game runs.
# A job that already holds the lock finishes first. The server sets
# CITRON_GPU_PRIORITY=1 and ignores the pause; while it runs it holds the lock,
# so other jobs wait for `citron stop`.
lock=/tmp/citron-gpu.lock
flag=/run/user/$(id -u)/citron-gpu-paused

reserved() {
    [ -n "$CITRON_GPU_PRIORITY" ] && return 1
    [ -e "$flag" ] || pgrep -f '^[^ ]*/reaper SteamLaunch' >/dev/null
}

exec 9>>"$lock"
announced=
while :; do
    while reserved; do
        [ -n "$announced" ] || { echo "gpu.sh: GPU reserved for the user (citron pause or a game); waiting" >&2; announced=1; }
        sleep 15
    done
    flock 9
    reserved || break
    flock -u 9
done
exec "$@"

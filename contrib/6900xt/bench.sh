#!/bin/bash
# usage: bench.sh LABEL PROMPT_FILE CONTEXT BATCH LIMIT [extra citron args...]
# Prints one summary line; full logs in $HOME/Koding/projects/citron/runs/LABEL.{out,err,vram}
set -u
root=${CITRON_ROOT:-$HOME/Koding/projects/citron}
model=${MODEL:-/mnt/samsung970/models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
label=$1 prompt=$(realpath $2) ctx=$3 batch=$4 limit=$5; shift 5
repo=${REPO:-$root/src}
mkdir -p $root/runs; cd $repo
exec 9>/tmp/citron-gpu.lock; flock 9
# The driver frees the previous process's VRAM asynchronously; wait (up to 30 s) for it to settle.
for i in $(seq 60); do [ $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) -lt $((4*1024*1024*1024)) ] && break; sleep 0.5; done
batcharg=(); [ "$batch" != auto ] && batcharg=(--prefill-batch $batch)
( while true; do cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used; sleep 0.05; done ) > $root/runs/$label.vram & mon=$!
base=$(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used)
timeout 1800 bin/citron --model $model --context-size $ctx "${batcharg[@]}" --temperature 0 --max-output-tokens $limit "$@" < $prompt > $root/runs/$label.out 2> $root/runs/$label.err
rc=$?
kill $mon 2>/dev/null; wait $mon 2>/dev/null
peak=$(sort -n $root/runs/$label.vram | tail -1)
e=$root/runs/$label.err
pf=$(grep -oP 'prompt eval \d+ tokens in [\d.]+ s \(\K[\d.]+' $e)
pt=$(grep -oP 'prompt eval \K\d+' $e)
dc=$(grep -oP 'decode \K[\d.]+(?= emitted)' $e)
[ -z "$dc" ] && dc=$(grep -oP 'emitted, \K[\d.]+(?= emitted tokens/s)' $e)
ar=$(grep -oP 'target device arenas \K[\d.]+' $e)
rd=$(grep -oP 'ready after \K[\d.]+' $e)
printf "%-28s rc=%s tokens=%s batch=%s ctx=%s prefill=%s tok/s decode=%s tok/s arenas=%s GiB peakboard=%.2f GiB base=%.2f ready=%ss\n" \
  "$label" "$rc" "$pt" "$batch" "$ctx" "$pf" "$dc" "$ar" "$(echo "$peak/1073741824" | bc -l)" "$(echo "$base/1073741824" | bc -l)" "$rd"

function citron --description 'Start/stop the local Citron model server: citron start [stock|alt] | stop | status | log | pause | resume'
    set -l models /mnt/samsung970/models
    switch "$argv[1]"
        case start restart
            set -l model $models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
            if test "$argv[2]" = alt
                set model $models/qwen4-alt/Qwen4-35B-A3B-alt-00001-of-00002.gguf
            else if test -n "$argv[2]" -a "$argv[2]" != stock
                echo "unknown model '$argv[2]' (use stock or alt)"; return 1
            end
            mkdir -p ~/.config/citron
            string match -v -r "^MODEL=" < ~/.config/citron/citron.env 2>/dev/null > ~/.config/citron/citron.env.new; echo "MODEL=$model" >> ~/.config/citron/citron.env.new; mv ~/.config/citron/citron.env.new ~/.config/citron/citron.env
            set -l wait 180
            if not systemctl --user -q is-active citron.service; and not flock -n /tmp/citron-gpu.lock true
                echo "a benchmark or optimization job holds the GPU; the server starts when it finishes (up to ~10 min)"
                set wait 900
            end
            systemctl --user restart citron.service; or return 1
            echo -n "loading $(basename (dirname $model))"
            for i in (seq $wait)
                if curl -s -m 1 http://127.0.0.1:9931/v1/models >/dev/null 2>&1
                    # The weights load onto the GPU with the first request (~8 s); do it now.
                    curl -s -m 300 http://127.0.0.1:9931/v1/chat/completions -H 'Content-Type: application/json' \
                        -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"reasoning_effort":"off"}' >/dev/null
                    echo
                    echo "ready: http://127.0.0.1:9931/ (chat UI) and http://127.0.0.1:9931/v1 (OpenAI API)"
                    journalctl --user -u citron -b --no-pager -o cat | string match -r '^context .*' | tail -1
                    return 0
                end
                if not systemctl --user -q is-active citron.service
                    echo
                    echo "citron failed to start. Last log lines:"
                    journalctl --user -u citron -n 15 --no-pager -o cat
                    return 1
                end
                echo -n .
                sleep 1
            end
            echo
            echo "still loading after "(math $wait / 60)" minutes; check: citron log"
        case stop
            systemctl --user stop citron.service
            # The driver frees VRAM a moment after the process exits.
            for i in (seq 30)
                test (cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) -lt 1073741824; and break
                sleep 0.5
            end
            echo "stopped; 6900 XT VRAM in use: "(math -s0 (cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) / 1048576)" MiB"
        case status
            if systemctl --user -q is-active citron.service
                set -l model (string replace -r '^MODEL=' '' < ~/.config/citron/citron.env 2>/dev/null)
                echo "running: "(basename (dirname "$model"))" on http://127.0.0.1:9931"
            else
                echo "not running"
            end
            echo "6900 XT VRAM in use: "(math -s0 (cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) / 1048576)" MiB"
            test -e /run/user/(id -u)/citron-gpu-paused; and echo "GPU paused for background jobs (citron resume)"
            pgrep -f '^[^ ]*/reaper SteamLaunch' >/dev/null; and echo "a Steam game is running: background GPU jobs wait"
            if not systemctl --user -q is-active citron.service; and not flock -n /tmp/citron-gpu.lock true
                echo "GPU busy with a benchmark or optimization job"
            end
        case pause
            # Background GPU jobs (tools/gpu.sh) wait while this file exists; the server ignores it.
            touch /run/user/(id -u)/citron-gpu-paused
            if systemctl --user -q is-active citron.service
                echo "GPU paused for background jobs; the Citron server still runs (citron stop frees the card)"
            else if flock -n /tmp/citron-gpu.lock true
                echo "GPU paused: background jobs wait until 'citron resume'"
            else
                echo -n "GPU paused; waiting for the job already on the GPU to finish (up to ~10 min)"
                flock /tmp/citron-gpu.lock true
                echo " - the card is free"
            end
        case resume
            rm -f /run/user/(id -u)/citron-gpu-paused
            echo "GPU resumed: background jobs continue within 15 s"
        case log logs
            journalctl --user -u citron -f -o cat
        case '*'
            echo "usage: citron start [stock|alt] | stop | status | log | pause | resume"
            return 1
    end
end

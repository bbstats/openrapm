#!/usr/bin/env bash
# Exit, with one line saying why, when the two-season pull is done, has failed, has gone quiet for 15 minutes, or,
# with a file named as the first argument, when that file exists (the first answer of the pull's next part).
#
#   bash scratch/2026-11-25_closest_defender/season_pull/watch.sh [A:/code/spmm/data/tracking/.../some_answer.json]
cd "A:/code/spmm/scratch/2026-11-25_closest_defender/season_pull" || exit 1
marker="$1"
while true; do
    if [ -n "$marker" ] && [ -f "$marker" ]; then
        echo "REACHED: $marker exists; $(($(wc -l < requests.csv) - 1)) requests logged"
        exit 0
    fi
    if [ -f DONE ]; then
        echo "DONE: $(cat DONE); $(($(wc -l < requests.csv) - 1)) requests logged"
        exit 0
    fi
    if [ -f FAILED ]; then
        echo "FAILED: $(cat FAILED)"
        tail -5 pull.log
        exit 0
    fi
    if [ -f heartbeat.txt ]; then
        age=$(($(date +%s) - $(stat -c %Y heartbeat.txt)))
        if [ "$age" -gt 900 ]; then
            echo "STALLED: no request for $age seconds"
            tail -5 pull.log
            exit 0
        fi
    fi
    sleep 30
done

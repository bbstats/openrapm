#!/usr/bin/env bash
# Exit, with one line saying why, when the two-season pull is done, has failed, or has gone quiet for 15 minutes.
#
#   bash scratch/2026-11-25_closest_defender/season_pull/watch.sh
cd "A:/code/spmm/scratch/2026-11-25_closest_defender/season_pull" || exit 1
while true; do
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
    sleep 60
done

#!/usr/bin/env bash
# Run the two-season pull to its end, one fresh python process after another.
#
#   nohup bash scratch/2026-11-25_closest_defender/season_pull/run_pull.sh > /dev/null 2>&1 &
#
# pull_seasons.py exits 0 when every answer is on disk, 2 after its share of requests, 3 after a request that did not
# answer, 4 after five refusals in a row, 5 on the STOP file.  This loop starts the next process, waits ten minutes
# after refusals, and gives up after six passes in a row that saved nothing.  It writes DONE, or FAILED with the
# reason, in this folder; its log is pull.log.  To stop it: create the file STOP in this folder.
cd "A:/code/spmm" || exit 1
here="scratch/2026-11-25_closest_defender/season_pull"
log="$here/pull.log"
rm -f "$here/DONE" "$here/FAILED"
empty_passes=0
while true; do
    if [ -f "$here/STOP" ]; then
        echo "$(date '+%Y-%m-%d %I:%M %p') STOP file found, ending" >> "$log"
        echo "stopped by the STOP file" > "$here/FAILED"
        exit 0
    fi
    before=$(wc -l < "$here/requests.csv" 2>/dev/null || echo 0)
    .venv/Scripts/python "$here/pull_seasons.py" >> "$log" 2>&1
    code=$?
    after=$(wc -l < "$here/requests.csv" 2>/dev/null || echo 0)
    echo "$(date '+%Y-%m-%d %I:%M %p') process ended with code $code, request log at $after lines" >> "$log"
    if [ "$code" -eq 0 ]; then
        echo "done $(date '+%Y-%m-%d %I:%M %p')" > "$here/DONE"
        exit 0
    fi
    if [ "$code" -eq 5 ]; then
        echo "stopped by the STOP file" > "$here/FAILED"
        exit 0
    fi
    if [ "$after" -le "$before" ]; then
        empty_passes=$((empty_passes + 1))
    else
        empty_passes=0
    fi
    if [ "$empty_passes" -ge 6 ]; then
        echo "six passes in a row asked nothing, last code $code" > "$here/FAILED"
        exit 1
    fi
    if [ "$code" -eq 4 ]; then
        sleep 600
    elif [ "$code" -eq 2 ] || [ "$code" -eq 3 ]; then
        sleep 15
    else
        sleep 120
    fi
done

#!/usr/bin/env bash
# The morning job, publishing, after experiment 151's switch and its dry run (the owner, 2026-12-11: "Adopt and
# publish both (Recommended)"), one process below normal priority by day: it rebuilds the panel under
# panel_body_estimate, builds 2026-27, writes the site's files into the site checkout and pushes them to main.
# outputs/daily/last.txt says how it ended; outputs/product151/publish151.out holds this wrapper's lines.
#     nohup bash scratch/2026-12-10_body_estimate/publish151.sh > /dev/null 2>&1 &
cd /a/code/spmm || exit 1
OUT=outputs/product151/publish151.out
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$OUT" 2>&1 \
    || echo "priority: could not be lowered" >> "$OUT"
fi
echo "=== $(date '+%F %I:%M:%S %p') start, $(git rev-parse --short HEAD)" >> "$OUT"
PUBLISH=1 bash scripts/daily_update.sh >> "$OUT" 2>&1
echo "=== $(date '+%F %I:%M:%S %p') ended, status $?" >> "$OUT"

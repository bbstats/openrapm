#!/usr/bin/env bash
# After the switch of experiment 151 (the owner, 2026-12-11: "Adopt and publish both (Recommended)"): the season in
# progress and one finished season each built alone on the shipped settings, no flag, config.yaml as it stands, under
# side names, and compared with the full build's rows (check151_defaults.py).  One process below normal priority;
# nothing published is written.  Log: outputs/product151/check151_defaults.log.
#     nohup bash scratch/2026-12-10_body_estimate/check151_defaults.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_body_estimate
LOG=outputs/product151/check151_defaults.log
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "start, $(git rev-parse --short HEAD)"
FAILED=0
for SEASON in 2027 2024; do
  NAME=check151_$SEASON
  say "openrapm build --seasons $SEASON --name $NAME"
  $PY -u -m openrapm build --seasons $SEASON --name $NAME > outputs/product151/build_$NAME.log 2>&1 \
    || { say "FAILED the build of $SEASON"; FAILED=1; continue; }
  $PY -u $HERE/check151_defaults.py $NAME $SEASON >> "$LOG" 2>&1 || { say "DIFFERENT $SEASON"; FAILED=1; }
done
[ "$FAILED" = 0 ] && say "finished: both seasons are the full build's" || say "finished: NOT the full build's"
exit $FAILED

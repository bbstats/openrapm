#!/usr/bin/env bash
# The three readings experiment_chain.sh skipped for one finished chain (151, 63, 66 against wing149 and
# noise_wing149), appended to its log as the chain's own `reading` would have.  The chain lost its `reading` function
# to an unquoted apostrophe on line 46 since 2026-12-09 7:05 PM (49f3065): no space before a "#".
#     bash scratch/2026-12-10_body_estimate/chainreads151.sh NAME
set -uo pipefail
cd /a/code/spmm || exit 1
NAME=$1
PY=.venv/Scripts/python
LOG=outputs/${NAME}_chain.log
INC=outputs/season_ratings_wing149.parquet
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
export OPENRAPM_CONFIG=A:/code/spmm/scratch/2026-12-10_body_estimate/config_est151.yaml
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" > /dev/null 2>&1
fi
status=0
run() { local label=$1; shift; $PY -u "$@" >> $LOG 2>&1 || { echo "=== $(date) $label FAILED" >> $LOG; status=1; }; }
echo "=== $(date) the chain's three readings, run again by chainreads151.sh: the chain skipped them (line 46)" >> $LOG
echo "=== $(date) the decider: with or without you, stint by stint, on the held-back games (151)" >> $LOG
run "with or without you" scripts/checks/151_wowy.py --systems=wing149,noise_wing149,$NAME --ref=wing149 --tag=$NAME
echo "=== $(date) the guard: year-over-year" >> $LOG
run "year-over-year" scripts/checks/63_yoy.py --rankings=$NAME=outputs/season_ratings_$NAME.parquet,incumbent=$INC \
    --ref=incumbent --tag=$NAME --splits=
echo "=== $(date) top 20" >> $LOG
run "top 20" scripts/checks/66_compare.py incumbent=$INC $NAME=outputs/season_ratings_$NAME.parquet --season=2026 \
    --top=20 --yoy=outputs/yoy_$NAME.parquet --ref=incumbent --open=0
echo "=== $(date) readings done" >> $LOG
exit $status

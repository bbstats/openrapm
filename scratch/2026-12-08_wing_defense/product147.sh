#!/usr/bin/env bash
# Experiment 147's product build (the owner, 2026-12-08, through the question tool: "Test both inputs (Recommended)",
# the option that read "If it wins, the full build follows tonight, about 4 hours"; notes/DECISIONS.md, "Experiment
# 147", says what a win is).  Run only once the test build wing147 has met that rule.  The published tables' build
# under a side name, product147, to compare every season's top-rated player and WOSA leader before any verdict.
# Nothing here touches the published tables or the settings the morning job runs on: the line, the list of inputs, the
# folds and the early-column sums are all named by flag.  After scratch/2026-11-19_box_adj_reads/product143.sh, with
# the early-column sums of experiment 146 written again for the new list (a season in progress reads them).
# Below normal priority, four processes; a finished stage is skipped on a rerun.  Refuses to start between 5:30 and
# 7:30 AM, the morning job's hours.
#     nohup bash scratch/2026-12-08_wing_defense/product147.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-4}
NAME=wing147
OUT=product147
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
DIR=outputs/wing147
LOG=$DIR/product147.log
stage() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }

[ -f "$DIR/done/wing147" ] || { echo "the test build wing147 has not finished"; exit 1; }
now=$((10#$(date +%H) * 60 + 10#$(date +%M)))
if [ $now -ge 330 ] && [ $now -lt 450 ]; then stage "not started: the morning job's hours"; exit 1; fi
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || stage "priority: could not be lowered"
fi

stage "product build start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"
if [ ! -f "$DIR/done/so_far" ]; then
  stage "the early-column sums ${NAME}_so_far on the new list, beside the line ${NAME}_line"
  $PY -u -m openrapm early-columns --folds looks_cut10_held,looks_cut25_held,looks_cut50_held --tag ${NAME}_so_far \
      --line ${NAME}_line --inputs $LIST > outputs/${NAME}_so_far.log 2>&1 || { stage "the early-column sums FAILED"; exit 1; }
  touch "$DIR/done/so_far"; stage "the early-column sums done"
fi
if [ ! -f "$DIR/done/k10" ]; then
  stage "the tenth folds ${NAME}_k10, which read step 4's multipliers to a full season"
  $PY -u -m openrapm folds --models $NAME --base season_ratings_${NAME}_step3 --seasons 1997-2026 --tag ${NAME}_k10 \
      --folds-per-repeat 10 --jobs $OPENRAPM_JOBS > outputs/${NAME}_k10.log 2>&1 || { stage "the tenth folds FAILED"; exit 1; }
  touch "$DIR/done/k10"; stage "the tenth folds done"
fi
if [ ! -f "$DIR/done/product147" ]; then
  stage "the full build of 1997-2027 at the product setting, under the name $OUT"
  $PY -u -m openrapm build --name $OUT --second-prior ${NAME}_line --second-prior-inputs $LIST \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds ${NAME}_k10 --early-columns ${NAME}_so_far \
      > outputs/build_${OUT}.log 2>&1 || { stage "the full build FAILED"; exit 1; }
  touch "$DIR/done/product147"; stage "the full build done"
fi
stage "product build finished"

#!/usr/bin/env bash
# Experiment 147's rebuild (the owner, 2026-12-08, through the question tool: "Both inputs, pre-2018 untouched
# (Recommended)"; notes/DECISIONS.md, "Experiment 147, the rebuild"): the same line wing147_line on the same list, with
# a rated season that does not have the two matchup inputs solved without them (second_prior.missing_columns).  After
# build147.sh and product147.sh:
#   1. the repair on the stored sums: a season before 2018 gets today's line, a season from 2018 on the first build's
#   2. the chain against rd143 under a new name, wing147b, the early columns off as in the first build
#   3. the box-score prior of every fold against the incumbent's build, and the year-over-year test at matched width
#   4. step 4 again on the incumbent's folds (wing147b_incmult): with them, a season before 2018 must be today's rating
#   5. the reading and the gate (gate147b.py): the registered rule, 2018-2026 beside the first build, and the seasons
#      before 2018 against today's ratings
#   6. only if the gate passes: the tenth folds and the full build at the product setting, product147b, with the
#      early-column sums of the first product build (they hold no weights, so the repair does not change them)
# Below normal priority, four processes.  A step whose marker is in outputs/wing147/done/ is skipped on a rerun; a
# chain stopped half way goes on with REUSE=1.  The product build is not started after 1:15 AM: it takes about four
# hours and the morning job has the machine from 5:50 AM.
# Log: outputs/wing147/driver_b.log; the chain writes outputs/wing147b_chain.log.
#     nohup bash scratch/2026-12-08_wing_defense/build147b.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-4}
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/wing147
mkdir -p "$DIR/done"
LOG=$DIR/driver_b.log
NAME=wing147b
OUT=product147b
TARGET=points_with_expected_opponent_threes_late_as_scored
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
INC_FOLDS=rd143_early,rd143_within
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi

say "driver start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"
if [ ! -f "$DIR/done/b_sums" ]; then
  $PY -u $HERE/repair147_check.py >> "$LOG" 2>&1 || { say "FAILED the repair on the stored sums"; exit 1; }
  touch "$DIR/done/b_sums"; say "done the repair on the stored sums"
fi
if [ ! -f "$DIR/done/b_chain" ]; then
  reuse=0; [ -e outputs/${NAME}_chain.log ] && reuse=1
  say "start chain REUSE=$reuse"
  REUSE=$reuse bash scripts/experiment_chain.sh $NAME $TARGET \
      "--second-prior wing147_line --second-prior-inputs $LIST --early-columns="
  status=$?
  if ! tail -n 1 outputs/${NAME}_chain.log | grep -q "chain done"; then say "FAILED $NAME: the build stopped"; exit 1; fi
  [ $status -eq 0 ] || say "$NAME: a reading failed, see the last line of outputs/${NAME}_chain.log"
  touch "$DIR/done/b_chain"; say "done chain"
fi
if [ ! -f "$DIR/done/b_drift" ]; then
  say "start drift"
  $PY -u $HERE/drift147.py --candidate $NAME >> "$LOG" 2>&1 \
    || say "drift: the box-score prior differs from the incumbent's build, see above"
  touch "$DIR/done/b_drift"; say "done drift"
fi
if [ ! -f "$DIR/done/b_matched" ]; then
  say "start matched"
  $PY -u $HERE/matched147.py $NAME matched147b >> "$LOG" 2>&1 || { say "FAILED matched"; exit 1; }
  $PY -u scripts/checks/63_yoy.py --rankings=matched147b=outputs/season_ratings_matched147b.parquet,incumbent=outputs/season_ratings_rd143.parquet \
      --ref=incumbent --tag=matched147b --splits= >> "$LOG" 2>&1 || { say "FAILED matched year over year"; exit 1; }
  touch "$DIR/done/b_matched"; say "done matched"
fi
if [ ! -f "$DIR/done/b_incmult" ]; then
  say "start step 4 on the incumbent's folds, ${NAME}_incmult"
  $PY -u -m openrapm shrink --base season_ratings_${NAME}_step3 --setting test --folds $INC_FOLDS --extrapolate-folds= \
      --name ${NAME}_incmult >> "$LOG" 2>&1 || { say "FAILED step 4 on the incumbent's folds"; exit 1; }
  $PY -u -m openrapm swap --base season_ratings_${NAME}_incmult_step4 --setting test --folds $INC_FOLDS \
      --extrapolate-folds= --name ${NAME}_incmult --types >> "$LOG" 2>&1 || { say "FAILED the swap step on the incumbent's folds"; exit 1; }
  touch "$DIR/done/b_incmult"; say "done step 4 on the incumbent's folds"
fi
say "the reading"
$PY -u $HERE/read147.py --name $NAME >> "$LOG" 2>&1 || say "the reading failed, see above"
$PY -u $HERE/leaders147.py --new $NAME --out 147b >> "$LOG" 2>&1 || say "the leaders' comparison failed, see above"
say "the gate"
if ! $PY -u $HERE/gate147b.py --name $NAME >> "$LOG" 2>&1; then
  say "THE GATE FAILED: no product build.  driver finished"
  exit 1
fi
touch "$DIR/done/b_gate"; say "the gate passed"

now=$(minutes)
if [ $now -ge 75 ] && [ $now -lt 450 ]; then
  say "the product build is not started: it is past 1:15 AM and the morning job has the machine from 5:50.  driver finished"
  exit 1
fi
if [ ! -f "$DIR/done/so_far" ]; then say "FAILED: the early-column sums wing147_so_far are not on disk"; exit 1; fi
if [ ! -f "$DIR/done/b_k10" ]; then
  say "the tenth folds ${NAME}_k10, which read step 4's multipliers to a full season"
  $PY -u -m openrapm folds --models $NAME --base season_ratings_${NAME}_step3 --seasons 1997-2026 --tag ${NAME}_k10 \
      --folds-per-repeat 10 --jobs $OPENRAPM_JOBS > outputs/${NAME}_k10.log 2>&1 || { say "the tenth folds FAILED"; exit 1; }
  touch "$DIR/done/b_k10"; say "the tenth folds done"
fi
now=$(minutes)
if [ $now -ge 150 ] && [ $now -lt 450 ]; then
  say "the full build is not started: it is past 2:30 AM and the morning job has the machine from 5:50.  driver finished"
  exit 1
fi
if [ ! -f "$DIR/done/b_product" ]; then
  say "the full build of 1997-2027 at the product setting, under the name $OUT"
  $PY -u -m openrapm build --name $OUT --second-prior wing147_line --second-prior-inputs $LIST \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds ${NAME}_k10 --early-columns wing147_so_far \
      > outputs/build_${OUT}.log 2>&1 || { say "the full build FAILED"; exit 1; }
  touch "$DIR/done/b_product"; say "the full build done"
fi
say "driver finished"

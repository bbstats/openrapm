#!/usr/bin/env bash
# Experiment 150 (the owner, 2026-12-10: "we need to remove height and weight please. only 'stuff on the court' as
# inputs"; notes/DECISIONS.md, "Experiment 150"): height and weight out of the box-score prior and Box Adj, by
# README.md's passes, after scratch/2026-11-20_offense_threes/build144.sh:
#   0. the preflight: 2019 rated alone at the shipped lists without Box Adj must be rebuilt_base's rows, so the
#      box-score prior's share of the cost compares like with like
#   1. ratings without Box Adj on the lists without height and weight, saved models oncourt150_base, and its
#      held-back games for 1997-2016 and 2017-2026
#   2. Box Adj's line on the list without them, oncourt150_line, and on the shipped list, oncourt150_line_body, both
#      fitted on those held-back games
#   3. the full build oncourt150 against wing149, noise_wing149 beside it (the chain's defaults)
#   4. the box-score prior's share: check 151, oncourt150_base against rebuilt_base, both without Box Adj
#   5. the year-over-year test at matched width and by direction; the row in experiments/runs.csv
#   6. the season so far, 2018-2026 from the first 10%, 25% and 50%, against wing149's
#   7. 2026-27 so far at today's lists and without the two columns
# One process below normal priority.  No step starts between 4:30 and 7:30 AM.  A step whose marker is in
# outputs/oncourt150/done/ is skipped on a rerun; a chain stopped half way goes on with REUSE=1.
# Log: outputs/oncourt150/driver.log; the chain writes outputs/oncourt150_chain.log.
#     nohup bash scratch/2026-12-10_no_body/build150.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-1}
HERE=scratch/2026-12-10_no_body
DIR=outputs/oncourt150
mkdir -p "$DIR/done"
LOG=$DIR/driver.log
TARGET=points_with_expected_opponent_threes_late_as_scored
SET=hustle_no_three_pct_self_creation_no_body
LIST=context_types_no_age_no_body_team_zones_defence_only_matchups_centred
SHIPPED_LIST=context_types_no_age_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
late() {                                          # no step is started between 4:30 and 7:30 AM
  local now; now=$(minutes)
  [ "$now" -ge 270 ] && [ "$now" -lt 450 ]
}
step() {                                          # step MARKER openrapm-arguments...
  local name=$1; shift
  [ -f "$DIR/done/$name" ] && { say "skip $name"; return 0; }
  late && { say "$name not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "start $name: $*"
  $PY -u -m openrapm "$@" >> "$LOG" 2>&1 || { say "FAILED $name"; exit 1; }
  touch "$DIR/done/$name"; say "done $name"
}
reading() {                                       # reading MARKER python-arguments...: a failure is noted, not fatal
  local name=$1; shift
  [ -f "$DIR/done/$name" ] && { say "skip $name"; return 0; }
  say "start $name"
  if $PY -u "$@" >> "$DIR/readings.log" 2>&1; then touch "$DIR/done/$name"; say "done $name"
  else say "FAILED $name, see $DIR/readings.log"; fi
}

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "driver start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"

if [ ! -f "$DIR/done/preflight" ]; then
  [ -f "$DIR/done/preflight_rate" ] || rm -f outputs/season_ratings_pre150_step3.parquet
  step preflight_rate rate --setting test --seasons 2019 --second-prior "" --early-columns= --name pre150
  $PY -u $HERE/same150.py pre150 rebuilt_base 2019 >> "$LOG" 2>&1 \
    || { say "FAILED the preflight: 2019 at the shipped lists is not rebuilt_base's; stop and ask the owner"; exit 1; }
  touch "$DIR/done/preflight"; say "done preflight"
fi

step base_rate   rate --setting test --seasons 1997-2026 --second-prior "" --features $SET --early-columns= \
                 --name oncourt150_base --save-models oncourt150_base
step base_early  folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 --seasons 1997-2016 \
                 --tag oncourt150_base_early
step base_within folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 --seasons 2017-2026 \
                 --tag oncourt150_base_within
step line        second-prior --models oncourt150_base --folds oncourt150_base_early,oncourt150_base_within \
                 --tag oncourt150_line --target rating --inputs $LIST
step line_body   second-prior --models oncourt150_base --folds oncourt150_base_early,oncourt150_base_within \
                 --tag oncourt150_line_body --target rating --inputs $SHIPPED_LIST

if [ ! -f "$DIR/done/chain" ]; then
  late && { say "chain not started: the morning job has the machine from 5:50 AM"; exit 1; }
  reuse=0; [ -e outputs/oncourt150_chain.log ] && reuse=1
  say "start chain REUSE=$reuse"
  REUSE=$reuse bash scripts/experiment_chain.sh oncourt150 $TARGET \
      "--features $SET --early-columns= --second-prior oncourt150_line --second-prior-inputs $LIST"
  status=$?
  if ! tail -n 1 outputs/oncourt150_chain.log | grep -q "chain done"; then say "FAILED chain: the build stopped"; exit 1; fi
  [ $status -eq 0 ] || say "chain: a reading failed, see the last line of outputs/oncourt150_chain.log"
  touch "$DIR/done/chain"; say "done chain"
fi

# the box-score prior alone: both without Box Adj, scored on the within-season test, each its own folds
reading prior_share scripts/checks/151_wowy.py --systems=rebuilt_base,oncourt150_base --ref=rebuilt_base \
    --tag=oncourt150_prior_share
if [ ! -f "$DIR/done/matched" ]; then
  say "start matched"
  $PY -u $HERE/matched150.py oncourt150 matched150 >> "$DIR/readings.log" 2>&1 \
    && $PY -u scripts/checks/63_yoy.py --rankings=matched150=outputs/season_ratings_matched150.parquet,incumbent=outputs/season_ratings_wing149.parquet \
         --ref=incumbent --tag=matched150 --splits= >> "$DIR/readings.log" 2>&1 \
    && touch "$DIR/done/matched" && say "done matched" || say "FAILED matched, see $DIR/readings.log"
fi
reading directions $HERE/yoy150.py oncourt150 matched150
reading log_run scripts/checks/101_log_run.py --name=oncourt150 --exp=150 --idea=owner --verdict=pending \
    "--changed=height and weight out of the box-score prior and Box Adj, the owner's ruling of 2026-12-10"

# 6. the season so far: the three season-so-far fold sets of every season on the box-score prior without the two
#    columns, as scratch/2026-11-25_closest_defender/screen/date_folds_held.sh made looks_cut*_held on rebuilt_base;
#    Box Adj's early columns oncourt150_so_far fitted on them beside oncourt150_line, as product149.sh made
#    wing149_so_far; then each season of 2018-2026 from its first 10%, 25% and 50%, scored on the rest against
#    wing149_cut10, 25 and 50, as scratch/2026-12-08_wing_defense/early149.sh made and scored them
for cut in 25 10 50; do
  step held_cut$cut folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 --seasons 1997-2026 \
       --tag oncourt150_cut${cut}_held --cut 0.$cut --hold-prior-scale season_ratings_oncourt150_base_step3 \
       --blend-through 0.75 --blend-from 0.25 --jobs 1
done
step so_far early-columns --folds oncourt150_cut10_held,oncourt150_cut25_held,oncourt150_cut50_held \
     --tag oncourt150_so_far --line oncourt150_line --inputs $LIST
for cut in 25 10 50; do
  step cut$cut folds --models oncourt150 --base season_ratings_oncourt150_step3 --seasons 2018-2026 \
       --tag oncourt150_cut$cut --cut 0.$cut --hold-prior-scale season_ratings_oncourt150_step3 --blend-through 0.75 \
       --blend-from 0.25 --early-columns oncourt150_so_far --early-columns-set missed_games --jobs 1
  reading cut${cut}_score scripts/checks/151_wowy.py --systems=today=wing149_cut$cut,new=oncourt150_cut$cut \
       --ref=today --step4-from=today:wing149,new:oncourt150 --first=2018 --last=2026 --tag=oncourt150_cut$cut
done

# 7. 2026-27 so far, by the morning job's command under other names: at today's lists, which must give the published
#    rows, and at the lists without the two columns.  Both read the shipped build's shrink multipliers and the
#    published table's held prior scales; a full build would fit the shrink again on its own folds
step today_2027 build --seasons 2027 --name today150_2027
step new_2027 build --seasons 2027 --name oncourt150_2027 --features $SET --second-prior oncourt150_line \
     --second-prior-inputs $LIST --early-columns oncourt150_so_far
say "driver finished"

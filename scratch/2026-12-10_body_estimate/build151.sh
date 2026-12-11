#!/usr/bin/env bash
# Experiment 151 (the owner, 2026-12-10, through the question tool: "Hold for the estimate (Recommended)";
# notes/DECISIONS.md, "Experiment 151"): height and weight estimated from the play-by-play counts, tested in the
# box-score prior and in Box Adj, each beside a copy shuffled among the season's players, on experiment 150's lists.
#   0. the side panels' check (panelcheck151.py) and two preflights: 2019 rated alone under the side config on
#      experiment 150's lists is oncourt150_base's, and under config.yaml at the shipped lists is rebuilt_base's
#   1. four lanes side by side, one process each:
#      est151p   the box-score prior reads the estimate: its own base, folds, Box Adj's line refitted, the chain
#      est151s   the same with the shuffled copies
#      est151a   oncourt150_base's folds rebuilt from the side panels (two processes), then Box Adj reading the
#      est151as  estimate, or its copies, each with its line and chain (two processes)
#   2. the readings, once every lane is done (read151.sh)
# Below normal priority, four processes.  No step starts between 4:30 and 7:30 AM; a lane stopped there goes on when
# the driver is started again.  A step whose marker is in outputs/est151/done/ is skipped on a rerun; a chain stopped
# half way goes on with REUSE=1.
# Log: outputs/est151/driver.log; each lane writes outputs/est151/<name>_build.log, each chain outputs/<name>_chain.log.
#     nohup bash scratch/2026-12-10_body_estimate/build151.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_body_estimate
DIR=outputs/est151
mkdir -p "$DIR/done"
LOG=$DIR/driver.log
SIDE=A:/code/spmm/$HERE/config_est151.yaml
TARGET=points_with_expected_opponent_threes_late_as_scored
NOBODY_SET=hustle_no_three_pct_self_creation_no_body
NOBODY_LIST=context_types_no_age_no_body_team_zones_defence_only_matchups_centred
EST_LIST=context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred
PLACEBO_LIST=context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
late() {                                          # no step is started between 4:30 and 7:30 AM
  local now; now=$(minutes)
  [ "$now" -ge 270 ] && [ "$now" -lt 450 ]
}
step() {                                          # step LOG MARKER openrapm-arguments..., under the side config
  local log=$1 name=$2; shift 2
  [ -f "$DIR/done/$name" ] && { say "skip $name"; return 0; }
  late && { say "$name not started: the morning job has the machine from 5:50 AM"; return 1; }
  say "start $name: $*"
  OPENRAPM_CONFIG=$SIDE $PY -u -m openrapm "$@" >> "$log" 2>&1 || { say "FAILED $name"; return 1; }
  touch "$DIR/done/$name"; say "done $name"
}
chain() {                                         # chain NAME "EXTRA RATE FLAGS", under the side config
  local name=$1 extra=$2
  [ -f "$DIR/done/chain_$name" ] && { say "skip chain $name"; return 0; }
  late && { say "chain $name not started: the morning job has the machine from 5:50 AM"; return 1; }
  local reuse=0; [ -e outputs/${name}_chain.log ] && reuse=1
  say "start chain $name REUSE=$reuse"
  OPENRAPM_CONFIG=$SIDE REUSE=$reuse bash scripts/experiment_chain.sh $name $TARGET "$extra"
  local status=$?
  if ! tail -n 1 outputs/${name}_chain.log | grep -q "chain done"; then say "FAILED chain $name: the build stopped"; return 1; fi
  [ $status -eq 0 ] || say "chain $name: a reading failed, see the last line of outputs/${name}_chain.log"
  touch "$DIR/done/chain_$name"; say "done chain $name"
}

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "driver start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS per lane"

if [ ! -f "$DIR/done/panels" ]; then
  $PY -u $HERE/panelcheck151.py >> "$LOG" 2>&1 || { say "FAILED the side panels' check"; exit 1; }
  touch "$DIR/done/panels"; say "done the side panels' check"
fi
if [ ! -f "$DIR/done/preflight" ]; then
  late && { say "preflight not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "preflights: 2019 alone under the side config on experiment 150's lists, and under config.yaml as shipped"
  rm -f outputs/season_ratings_pre151_step3.parquet outputs/season_ratings_pre151d_step3.parquet
  OPENRAPM_CONFIG=$SIDE $PY -u -m openrapm rate --setting test --seasons 2019 --second-prior "" --features $NOBODY_SET \
      --early-columns= --name pre151 >> "$DIR/preflight.log" 2>&1 &
  side_rate=$!
  $PY -u -m openrapm rate --setting test --seasons 2019 --second-prior "" --early-columns= --name pre151d \
      >> "$DIR/preflight_shipped.log" 2>&1
  shipped_status=$?
  wait $side_rate; side_status=$?
  [ $side_status -eq 0 ] && [ $shipped_status -eq 0 ] || { say "FAILED a preflight's rate"; exit 1; }
  $PY -u scratch/2026-12-10_no_body/same150.py pre151 oncourt150_base 2019 >> "$LOG" 2>&1 \
    || { say "FAILED the preflight: 2019 under the side config is not oncourt150_base's; stop and look"; exit 1; }
  $PY -u scratch/2026-12-10_no_body/same150.py pre151d rebuilt_base 2019 >> "$LOG" 2>&1 \
    || { say "FAILED the preflight: 2019 as shipped is not rebuilt_base's, the new code moved the shipped path"; exit 1; }
  touch "$DIR/done/preflight"; say "done preflights"
fi

lane_prior() {                                    # lane_prior NAME FEATURE_SET: the box-score prior reads it
  local name=$1 set=$2 log=$DIR/${1}_build.log
  step $log ${name}_base_rate rate --setting test --seasons 1997-2026 --second-prior "" --features $set \
       --early-columns= --name ${name}_base --save-models ${name}_base || return 1
  step $log ${name}_base_early folds --models ${name}_base --base season_ratings_${name}_base_step3 \
       --seasons 1997-2016 --tag ${name}_base_early || return 1
  step $log ${name}_base_within folds --models ${name}_base --base season_ratings_${name}_base_step3 \
       --seasons 2017-2026 --tag ${name}_base_within || return 1
  step $log ${name}_line second-prior --models ${name}_base --folds ${name}_base_early,${name}_base_within \
       --tag ${name}_line --target rating --inputs $NOBODY_LIST || return 1
  chain $name "--features $set --early-columns= --second-prior ${name}_line --second-prior-inputs $NOBODY_LIST"
}
lane_box_adj() {                                  # Box Adj reads the estimate, or its copies
  local log=$DIR/est151a_build.log
  step $log est151a_base_early folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 \
       --seasons 1997-2016 --tag est151a_base_early &
  local early=$!
  step $log est151a_base_within folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 \
       --seasons 2017-2026 --tag est151a_base_within
  local within=$?
  wait $early || return 1
  [ $within -eq 0 ] || return 1
  step $log est151a_line second-prior --models oncourt150_base --folds est151a_base_early,est151a_base_within \
       --tag est151a_line --target rating --inputs $EST_LIST &
  local line=$!
  step $DIR/est151as_build.log est151as_line second-prior --models oncourt150_base \
       --folds est151a_base_early,est151a_base_within --tag est151as_line --target rating --inputs $PLACEBO_LIST
  local placebo=$?
  wait $line || return 1
  [ $placebo -eq 0 ] || return 1
  chain est151a "--features $NOBODY_SET --early-columns= --second-prior est151a_line --second-prior-inputs $EST_LIST" &
  local real=$!
  chain est151as "--features $NOBODY_SET --early-columns= --second-prior est151as_line --second-prior-inputs $PLACEBO_LIST"
  local copy=$?
  wait $real || return 1
  return $copy
}

lane_prior est151p ${NOBODY_SET}_estimate &
p=$!
lane_prior est151s ${NOBODY_SET}_estimate_placebo &
s=$!
lane_box_adj &
a=$!
failed=""
wait $p || failed="$failed est151p"
wait $s || failed="$failed est151s"
wait $a || failed="$failed est151a/est151as"
[ -z "$failed" ] || { say "lanes not finished:$failed; start the driver again to go on"; exit 1; }
say "every lane done"
bash $HERE/read151.sh
say "driver done"

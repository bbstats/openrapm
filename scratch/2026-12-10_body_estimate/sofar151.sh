#!/usr/bin/env bash
# Experiment 151, the season so far (the owner, 2026-12-11, about 9:02 AM, through the question tool:
# "Season-so-far check (Recommended)"; notes/DECISIONS.md, "Experiment 151: the season so far"): experiment 150's
# reading 6 for est151a, under the side config, after scratch/2026-12-10_no_body/build150.sh:
#   1. the three season-so-far fold sets of 1997-2026 on oncourt150_base, est151a_cut{25,10,50}_held, each checked
#      against experiment 150's oncourt150_cut*_held by cutcheck151.py before anything is built on it
#   2. Box Adj's early columns est151a_so_far, fitted on them beside est151a_line
#   3. each season of 2018-2026 from its first 10%, 25% and 50%, est151a_cut*, scored on the rest against
#      oncourt150_cut* and wing149_cut*
# One process below normal priority.  No step starts between 4:30 and 7:30 AM.  A step whose marker is in
# outputs/est151/done/ is skipped on a rerun.  Log: outputs/est151/sofar.log; readings outputs/est151/sofar_readings.log.
#     nohup bash scratch/2026-12-10_body_estimate/sofar151.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_body_estimate
SIDE=A:/code/spmm/$HERE/config_est151.yaml
DIR=outputs/est151
mkdir -p "$DIR/done"
LOG=$DIR/sofar.log
EST_LIST=context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
late() {                                          # no step is started between 4:30 and 7:30 AM
  local now; now=$(minutes)
  [ "$now" -ge 270 ] && [ "$now" -lt 450 ]
}
step() {                                          # step MARKER openrapm-arguments..., under the side config
  local name=$1; shift
  [ -f "$DIR/done/$name" ] && { say "skip $name"; return 0; }
  late && { say "$name not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "start $name: $*"
  OPENRAPM_CONFIG=$SIDE $PY -u -m openrapm "$@" >> "$LOG" 2>&1 || { say "FAILED $name"; exit 1; }
  touch "$DIR/done/$name"; say "done $name"
}
reading() {                                       # reading MARKER python-arguments...: a failure is noted, not fatal
  local name=$1; shift
  [ -f "$DIR/done/$name" ] && { say "skip $name"; return 0; }
  say "start $name"
  if OPENRAPM_CONFIG=$SIDE $PY -u "$@" >> "$DIR/sofar_readings.log" 2>&1; then touch "$DIR/done/$name"; say "done $name"
  else say "FAILED $name, see $DIR/sofar_readings.log"; fi
}

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "season so far start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"

for cut in 25 10 50; do
  step held_cut$cut folds --models oncourt150_base --base season_ratings_oncourt150_base_step3 --seasons 1997-2026 \
       --tag est151a_cut${cut}_held --cut 0.$cut --hold-prior-scale season_ratings_oncourt150_base_step3 \
       --blend-through 0.75 --blend-from 0.25 --jobs 1
  if [ ! -f "$DIR/done/cutcheck$cut" ]; then
    $PY -u $HERE/cutcheck151.py est151a_cut${cut}_held oncourt150_cut${cut}_held >> "$LOG" 2>&1 \
      || { say "FAILED cutcheck$cut: not experiment 150's fold set plus the four columns; stop and look"; exit 1; }
    touch "$DIR/done/cutcheck$cut"; say "done cutcheck$cut"
  fi
done
step so_far early-columns --folds est151a_cut10_held,est151a_cut25_held,est151a_cut50_held \
     --tag est151a_so_far --line est151a_line --inputs $EST_LIST
for cut in 25 10 50; do
  step cut$cut folds --models est151a --base season_ratings_est151a_step3 --seasons 2018-2026 \
       --tag est151a_cut$cut --cut 0.$cut --hold-prior-scale season_ratings_est151a_step3 --blend-through 0.75 \
       --blend-from 0.25 --early-columns est151a_so_far --early-columns-set missed_games --jobs 1
  reading cut${cut}_score scripts/checks/151_wowy.py \
       --systems=today=wing149_cut$cut,removal=oncourt150_cut$cut,estimate=est151a_cut$cut --ref=removal \
       --step4-from=today:wing149,removal:oncourt150,estimate:est151a --first=2018 --last=2026 \
       --tag=est151a_cut$cut
done
say "season so far done"

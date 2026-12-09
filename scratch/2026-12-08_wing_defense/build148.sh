#!/usr/bin/env bash
# Experiment 148 (the owner, 2026-12-08: "we should have tested this in the prior first ... we need to test vs doin in
# prior vs box adj"; notes/DECISIONS.md, "Experiment 148"): experiment 147's two matchup inputs offered to the
# box-score prior's defensive booster, Box Adj left as it is today, against the Box Adj arm wing147b.
#   1. the side panels' check (panelcheck148.py) and a preflight: 2019 rated alone under the side config on the
#      shipped lists must be the incumbent's step-3 rows
#   2. the prior arm prior148 and its control prior148p (the two inputs shuffled among each season's players): rated
#      2018-2026 with the arm's own boosters, the seasons before 2018 today's rows and fold files (stitch148.py), the
#      arm's own folds of 2018-2026, step 4 and the swap step, then checks 151, 63 and 66 against rd143
#   3. the comparisons: the arm against its control and against the Box Adj arm (check 151 with each as reference),
#      the year-over-year test at matched width, the leaders, and the registered readings in one place (read148.py)
# Below normal priority, four processes.  A step whose marker is in outputs/prior148/done/ is skipped on a rerun.
# Log: outputs/prior148/driver.log; each arm's build writes outputs/prior148/<arm>_build.log.
#     nohup bash scratch/2026-12-08_wing_defense/build148.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-4}
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/prior148
mkdir -p "$DIR/done"
LOG=$DIR/driver.log
SIDE=A:/code/spmm/$HERE/config_prior148.yaml
TARGET=points_with_expected_opponent_threes_late_as_scored
SHIPPED=hustle_no_three_pct_self_creation
INC=outputs/season_ratings_rd143.parquet
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
side() { OPENRAPM_CONFIG=$SIDE "$@"; }           # a command that reads the side panels
late() {                                          # no build step is started between 4:30 and 7:30 AM
  local now; now=$(minutes)
  [ "$now" -ge 270 ] && [ "$now" -lt 450 ]
}

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi

say "driver start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"
if [ ! -f "$DIR/done/panels" ]; then
  $PY -u $HERE/panelcheck148.py >> "$LOG" 2>&1 || { say "FAILED the side panels' check"; exit 1; }
  touch "$DIR/done/panels"; say "done the side panels' check"
fi
if [ ! -f "$DIR/done/preflight" ]; then
  say "preflight: 2019 rated alone under the side config on the shipped lists"
  rm -f outputs/season_ratings_pre148_step3.parquet
  side $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
      --features $SHIPPED --early-columns= --seasons 2019 --name pre148 >> "$DIR/preflight.log" 2>&1 \
      || { say "FAILED the preflight's rate"; exit 1; }
  $PY -u $HERE/stitch148.py same pre148 2019 >> "$LOG" 2>&1 || { say "FAILED the preflight: 2019 is not the incumbent's"; exit 1; }
  touch "$DIR/done/preflight"; say "done preflight"
fi

arm() {            # arm NAME FEATURE_SET: one arm's build and its three readings against rd143
  local name=$1 set=$2
  local build=$DIR/${name}_build.log readings=$DIR/${name}_readings.log
  if [ ! -f "$DIR/done/${name}_rate" ]; then
    late && { say "$name: not started, the morning job has the machine from 5:50 AM"; return 1; }
    say "$name: rate 2018-2026 on $set"
    side $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
        --features $set --early-columns= --seasons 2018-2026 --name ${name}_own --save-models $name \
        >> "$build" 2>&1 || { say "FAILED $name: rate"; return 1; }
    touch "$DIR/done/${name}_rate"; say "$name: rated"
  fi
  if [ ! -f "$DIR/done/${name}_stitch" ]; then
    $PY -u $HERE/stitch148.py table $name >> "$LOG" 2>&1 || { say "FAILED $name: the step-3 table"; return 1; }
    $PY -u $HERE/stitch148.py folds $name >> "$LOG" 2>&1 || { say "FAILED $name: today's fold files"; return 1; }
    touch "$DIR/done/${name}_stitch"; say "$name: the seasons before 2018 are today's rows and fold files"
  fi
  if [ ! -f "$DIR/done/${name}_folds" ]; then
    late && { say "$name: folds not started, the morning job has the machine from 5:50 AM"; return 1; }
    say "$name: its own folds, 2018-2026"
    side $PY -u -m openrapm folds --models $name --base season_ratings_${name}_step3 --seasons 2018-2026 \
        --tag ${name}_within >> "$build" 2>&1 || { say "FAILED $name: folds"; return 1; }
    touch "$DIR/done/${name}_folds"; say "$name: folds done"
  fi
  if [ ! -f "$DIR/done/${name}_steps" ]; then
    $PY -u -m openrapm shrink --base season_ratings_${name}_step3 --setting test --folds ${name}_early,${name}_within \
        --extrapolate-folds= --name $name >> "$build" 2>&1 || { say "FAILED $name: step 4"; return 1; }
    $PY -u -m openrapm swap --base season_ratings_${name}_step4 --setting test --folds ${name}_early,${name}_within \
        --extrapolate-folds= --name $name --types >> "$build" 2>&1 || { say "FAILED $name: the swap step"; return 1; }
    touch "$DIR/done/${name}_steps"; say "$name: step 4 and the swap step done"
  fi
  if [ ! -f "$DIR/done/${name}_readings" ]; then
    say "$name: the readings against rd143"
    $PY -u scripts/checks/151_wowy.py --systems=rd143,noise_rd143,wing147b,$name --ref=rd143 --tag=$name \
        >> "$readings" 2>&1 || say "$name: check 151 FAILED"
    $PY -u scripts/checks/63_yoy.py --rankings=$name=outputs/season_ratings_$name.parquet,incumbent=$INC \
        --ref=incumbent --tag=$name --splits= >> "$readings" 2>&1 || say "$name: check 63 FAILED"
    $PY -u scripts/checks/66_compare.py incumbent=$INC $name=outputs/season_ratings_$name.parquet --season=2026 \
        --top=20 --yoy=outputs/yoy_$name.parquet --ref=incumbent --open=0 >> "$readings" 2>&1 || say "$name: check 66 FAILED"
    touch "$DIR/done/${name}_readings"; say "$name: readings done"
  fi
}

arm prior148 ${SHIPPED}_matchup_defence || { say "driver stopped in the prior arm"; exit 1; }
arm prior148p ${SHIPPED}_matchup_defence_placebo || { say "driver stopped in the control"; exit 1; }

if [ ! -f "$DIR/done/compare" ]; then
  say "the comparisons"
  $PY -u scripts/checks/151_wowy.py --systems=prior148p,prior148 --ref=prior148p --tag=prior148_vs_control \
      >> "$DIR/compare.log" 2>&1 || say "check 151 against the control FAILED"
  $PY -u scripts/checks/151_wowy.py --systems=wing147b,prior148,prior148p --ref=wing147b --tag=prior148_vs_wing147b \
      >> "$DIR/compare.log" 2>&1 || say "check 151 against the Box Adj arm FAILED"
  for name in prior148 prior148p; do
    $PY -u $HERE/matched147.py $name matched_$name >> "$DIR/compare.log" 2>&1 || say "matched width FAILED for $name"
    $PY -u scripts/checks/63_yoy.py --rankings=matched_$name=outputs/season_ratings_matched_$name.parquet,incumbent=$INC \
        --ref=incumbent --tag=matched_$name --splits= >> "$DIR/compare.log" 2>&1 || say "check 63 at matched width FAILED for $name"
    $PY -u $HERE/yoy147.py $name matched_$name >> "$DIR/compare.log" 2>&1 || say "the 16 readings FAILED for $name"
  done
  $PY -u $HERE/leaders147.py --new prior148 --out 148 >> "$DIR/compare.log" 2>&1 || say "the leaders' comparison FAILED"
  touch "$DIR/done/compare"; say "the comparisons done"
fi
if [ ! -f "$DIR/done/lean" ]; then
  say "the study's held-back leans, the prior arm and its control beside today's and the Box Adj arm"
  for name in prior148 prior148p; do
    $PY -u $HERE/05_extract.py --folds $name --out outputs/wing_defense/stints_$name --first=2018 --last=2026 \
        >> "$DIR/lean.log" 2>&1 || say "the held-back stints of $name FAILED"
  done
  $PY -u $HERE/lean147.py --arms today,new,prior,control --add-arm prior=stints_prior148:prior148 \
      --add-arm control=stints_prior148p:prior148p --out lean148_seasons.csv >> "$DIR/lean.log" 2>&1 \
      && touch "$DIR/done/lean" || say "the leans FAILED"
fi
$PY -u $HERE/read148.py >> "$LOG" 2>&1 || say "the reading failed, see above"
say "driver finished"

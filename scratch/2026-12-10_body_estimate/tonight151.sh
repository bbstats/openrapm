#!/usr/bin/env bash
# After experiment 151's publish (the owner, 2026-12-11, about 4:15 PM, through the question tool: "Refresh tonight"
# for the Bias page's game-results column, "Refit tonight" for the Power page's weights), one process below normal
# priority, one step at a time:
#   0. waits for the noise control noise_est151a to end; on status 0, incumbent151.py names est151a and it as the
#      chain's incumbent, committed
#   1. the Bias page's column: extract.py on est151a's within-season folds of 2017-2026, heldback_lean151.py over the
#      same seasons with the career null of 200 draws, its summary, write_params.py --build est151a, which writes
#      params/bias_held_back.json; committed
#   2. the Power page's weights: check 166's seven season-so-far fold sets on est151a, 1997-2026, under the names
#      est151a_power_cut*, since est151a_cut10_held is the season-so-far check's own; then
#      166_power_forecast_refit.py --write, which writes params/power_forecast.json only if its rule holds at both
#      test days, as registered 2026-11-09; committed if written
# The morning job reads both params files from this working tree, so each goes live with the next 6 AM run.  A step
# that finished leaves a marker in outputs/product151/done/ and is skipped on a rerun.  No step starts between 5:20
# and 7:30 AM.  Log: outputs/product151/tonight151.log.
#     nohup bash scratch/2026-12-10_body_estimate/tonight151.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_body_estimate
LOG=outputs/product151/tonight151.log
DONE=outputs/product151/done
FAMILY=est151a_power
TRAILER="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
morning_wait() {      # no step starts between 5:20 and 7:30 AM: the morning job's hours
  while :; do
    local now=$((10#$(date +%H%M)))
    if [ "$now" -ge 520 ] && [ "$now" -lt 730 ]; then sleep 300; else return 0; fi
  done
}
step() {              # step MARKER COMMAND...: run once, marker on success
  local marker=$1; shift
  [ -e "$DONE/$marker" ] && { say "$marker: done before, skipped"; return 0; }
  morning_wait
  say "start $marker: $*"
  if "$@" >> "$LOG" 2>&1; then touch "$DONE/$marker"; say "done $marker"; return 0; fi
  say "FAILED $marker"
  return 1
}
say "start, $(git rev-parse --short HEAD); waiting for the noise control"
until grep -q "ended, status" outputs/product151/noise_est151a.out 2>/dev/null; do sleep 60; done
say "the noise control: $(grep 'ended, status' outputs/product151/noise_est151a.out | tail -1)"

# 0. the chain's incumbent
if grep -q "ended, status 0" outputs/product151/noise_est151a.out && [ ! -e "$DONE/incumbent" ]; then
  morning_wait        # it edits scripts/: never in the morning job's hours
  if $PY -I $HERE/incumbent151.py >> "$LOG" 2>&1; then
    git commit -q -m "The chain's incumbent is est151a and its noise control noise_est151a, their numbers read from the within-season test's own file

$TRAILER" -- scripts/experiment_chain.sh scripts/checks/101_log_run.py CONTRIBUTING.md GLOSSARY.md notes/HANDOFF.md \
      >> "$LOG" 2>&1 && touch "$DONE/incumbent" && say "done incumbent, $(git rev-parse --short HEAD)"
  else
    say "FAILED incumbent151.py: nothing written, the chain still names wing149"
  fi
fi

# 1. the Bias page's game-results column
BIAS_OK=1
step bias_extract $PY -u $HERE/../2026-11-23_synergy/extract.py --folds=est151a --out=outputs/synergy/est151a \
    --first 2017 --last 2026 || BIAS_OK=0
[ "$BIAS_OK" = 1 ] && { step bias_lean $PY -u $HERE/heldback_lean151.py --data outputs/synergy/est151a \
    --out outputs/bias_heldback151 --only=2017:2026 || BIAS_OK=0; }
[ "$BIAS_OK" = 1 ] && { step bias_summary $PY -u $HERE/heldback_lean151.py --summary --out outputs/bias_heldback151 \
    --first 2017 --last 2026 --check outputs/csv/wowy_est151a_seasons.csv:est151a || BIAS_OK=0; }
if [ "$BIAS_OK" = 1 ] && [ ! -e "$DONE/bias_params" ]; then
  cp -p params/bias_held_back.json outputs/product151/bias_held_back_before_est151.json
  if step bias_params $PY -u $HERE/../2026-11-24_bias_heldback/write_params.py \
      --summary outputs/bias_heldback151/summary.csv --build est151a; then
    git commit -q -m "The Bias page's game-results column on est151a's held-back games of 2017-2026, by the method of 2026-11-24 (the owner, 2026-12-11: \"Refresh tonight\")

$TRAILER" -- params/bias_held_back.json >> "$LOG" 2>&1 && say "committed the Bias column, $(git rev-parse --short HEAD)"
  fi
fi

# 2. the Power page's weights
POWER_OK=1
for CUT in 0715 10 175; do
  [ "$POWER_OK" = 1 ] || break
  step power_cut${CUT} $PY -u -m openrapm folds --models est151a --base season_ratings_est151a_step3 \
      --seasons 1997-2026 --tag ${FAMILY}_cut${CUT}_held --cut 0.$CUT \
      --hold-prior-scale season_ratings_est151a_step3 --jobs 1 || POWER_OK=0
done
for CUT in 25 50 625 75; do
  [ "$POWER_OK" = 1 ] || break
  step power_cut${CUT} $PY -u -m openrapm folds --models est151a --base season_ratings_est151a_step3 \
      --seasons 1997-2026 --tag ${FAMILY}_cut${CUT}_line --cut 0.$CUT \
      --hold-prior-scale season_ratings_est151a_step3 --blend-through 0.75 --blend-from 0.25 --jobs 1 || POWER_OK=0
done
if [ "$POWER_OK" = 1 ] && [ ! -e "$DONE/power_refit" ]; then
  cp -p params/power_forecast.json outputs/product151/power_forecast_before_est151.json
  export POWER_NEXT10_FAMILY=$FAMILY
  if step power_refit $PY -u scripts/checks/166_power_forecast_refit.py --write; then
    if git diff --quiet -- params/power_forecast.json; then
      say "the Power weights: not written, the rule failed (check 166's own lines above say where)"
    else
      git commit -q -m "The Power page's weights refitted on est151a by check 166, its rule holding at both test days (the owner, 2026-12-11: \"Refit tonight\")

$TRAILER" -- params/power_forecast.json >> "$LOG" 2>&1 && say "committed the Power weights, $(git rev-parse --short HEAD)"
    fi
  fi
fi
say "finished: bias $BIAS_OK, power $POWER_OK"

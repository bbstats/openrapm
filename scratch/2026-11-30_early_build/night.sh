# The rest of the early-columns build as the owner scheduled it (2026-11-30, through the question tool: "Tonight at
# 9:30 PM"): it waits for 9:30 PM, then runs one process at a time at below-normal priority, and starts no new step
# from 5:15 AM on (guard.sh), so the 6 AM job has the machine.  A step recorded as finished in night.done is skipped,
# so a stopped run goes on where it stopped; a file named STOP in outputs/early_build stops it at the next step.
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/night.sh > /dev/null 2>&1 &
#
# Part 1, the proof that nothing changes while off: identity.sh before, identity.sh after, compare_identity.py.
# Then it waits, until 11:20 PM at most, for a file named GO in outputs/early_build, and for as long as one named HOLD
# is there: the session checks the proof, and may run the morning job's dry run, before the rest takes the machine.
# Part 2: 2026-27 built three ways on the same data (off, on, the two-point pair alone) and its table; the morning
# job's rating half with the early columns on (candidate_morning.sh); the season-so-far arms (off_arm.sh, on_arm.sh)
# and their scores (score.sh); the test suite against the data folder.
S=/a/code/spmm_early/scratch/2026-11-30_early_build
. $S/guard.sh
O=$EARLY_BUILD
L=$O/logs
PY=/a/code/spmm/.venv/Scripts/python
say() { echo "$(date '+%F %I:%M:%S %p') $*" >> $L/night.log; }
side() {   # the side checkout's code against the main folder's data
  ( cd /a/code/spmm_early && PYTHONPATH="A:/code/spmm_early/src" \
    OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml" "$@" )
}
step() {   # $1 the step's name, then the command; its output goes to night_<name>.log
  name=$1; shift
  grep -q "^$name exit 0 " $L/night.done 2>/dev/null && return 0
  if stop_now; then say "stopped before $name"; exit 0; fi
  say "start $name"
  "$@" > "$L/night_$name.log" 2>&1
  code=$?
  echo "$name exit $code $(date '+%I:%M %p')" >> $L/night.done
  say "end $name, exit $code"
}
say "waiting for 9:30 PM"
until ! stop_now; do
  [ -f $O/STOP ] && { say "STOP found while waiting"; exit 0; }
  sleep 30
done
low_priority
say "=== part 1"
step identity_before bash $S/identity.sh before
step identity_after bash $S/identity.sh after
step compare side $PY scratch/2026-11-30_early_build/compare_identity.py
may_go() {   # GO, or 11:20 PM, and no HOLD; from 12:45 AM nothing holds it back
  now=$(clock)
  [ $now -ge 45 ] && [ $now -lt 515 ] && return 0
  [ -f $O/HOLD ] && return 1
  [ -f $O/GO ] && return 0
  [ $now -ge 2320 ] || [ $now -lt 45 ]
}
say "waiting for GO, until 11:20 PM, and while HOLD is there, until 12:45 AM at most"
until may_go; do sleep 20; done
say "=== part 2"
for arm in "off:" "on:--early-columns rd143_so_far" "pair:--early-columns rd143_so_far --early-columns-set twos"; do
  step table_${arm%%:*} side $PY -u -m openrapm build --seasons 2027 --name early_tbl_${arm%%:*} ${arm#*:}
done
step table side $PY scratch/2026-11-30_early_build/table_2027.py
step candidate_morning bash $S/candidate_morning.sh
step off_arm bash $S/off_arm.sh
step on_arm bash $S/on_arm.sh
for cut in 10 25 50 05 15 35 75; do step score_$cut bash $S/score.sh $cut; done
step pytest side $PY -m pytest tests -q -p no:cacheprovider
say "ALL DONE"
echo "ALL DONE $(date '+%I:%M %p')" >> $L/night.done

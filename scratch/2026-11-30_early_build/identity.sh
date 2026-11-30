# CONTRIBUTING.md's refactor rule for the early columns: the same tables built by the code before the change (the
# main folder, `before`) and with it switched off (the side checkout, `after`), to be compared byte for byte by
# compare_identity.sh.  One process at a time.
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/identity.sh before > /dev/null 2>&1 &
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/identity.sh after > /dev/null 2>&1 &
#
#   1. the season in progress alone, as the morning job rates it, its boosters saved
#   2. its standard errors' folds from those boosters (`openrapm folds --in-progress`)
#   3. three finished seasons and the season in progress in one run, product setting, every step and WOSA
#   4. one season at the test setting
#   5. three seasons' season-so-far folds at a quarter, from the shipped test-setting boosters
arm=$1
cd /a/code/spmm
PY=/a/code/spmm/.venv/Scripts/python
if [ "$arm" = "after" ]; then
  export PYTHONPATH="A:/code/spmm_early/src"
  export OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml"
  cd /a/code/spmm_early
fi
L=/a/code/spmm/outputs/early_build/logs
N=early_$arm
step() {   # $1 the log's name, then the command
  log=$L/identity_${arm}_$1.log; shift
  "$@" > "$log" 2>&1
  echo "$arm $(basename $log .log) exit $? $(date '+%I:%M %p')" >> $L/identity.done
}
step season $PY -u -m openrapm build --seasons 2027 --name ${N}_2027 --save-models ${N}_2027
rm -rf /a/code/spmm/outputs/within/${N}_k10
step errors_folds $PY -u -m openrapm folds --models ${N}_2027 --base season_ratings_${N}_2027_step3 --seasons 2027 \
  --tag ${N}_k10 --folds-per-repeat 10 --in-progress
step four $PY -u -m openrapm build --seasons 1999,2012,2026,2027 --name $N
step test $PY -u -m openrapm rate --setting test --seasons 2012 --name ${N}_test
rm -rf /a/code/spmm/outputs/within/${N}_cut25
step cut $PY -u -m openrapm folds --models rd143 --base season_ratings_rd143_step3 --seasons 1999,2012,2026 \
  --tag ${N}_cut25 --cut 0.25 --hold-prior-scale season_ratings_rd143_step3 --blend-through 0.75 --blend-from 0.25 \
  --jobs 1
echo "$arm ALL DONE $(date '+%I:%M %p')" >> $L/identity.done

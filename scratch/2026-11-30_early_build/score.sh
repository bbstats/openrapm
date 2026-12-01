# The within-season WOWY test on the season-so-far arms (off_arm.sh, on_arm.sh), each share on its own: every arm
# against `off`, step 4 the whole season's as shipped for a season so far (the folds of rd143; the noise control's own,
# noise_rd143).  Writes outputs/csv/wowy_early_cutNN.csv, _seasons.csv and _eras.csv and a log each.
#   bash A:/code/spmm_early/scratch/2026-11-30_early_build/score.sh 10 25
cd /a/code/spmm_early
export PYTHONPATH="A:/code/spmm_early/src"
export OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml"
PY=/a/code/spmm/.venv/Scripts/python
L=/a/code/spmm/outputs/early_build/logs
W=/a/code/spmm/outputs/within
failed=0
for cut in "$@"; do
  systems="off=early_off_cut$cut,on=early_on_cut$cut"
  from="off:rd143,on:rd143"
  if [ -d $W/early_pair_cut$cut ]; then systems="$systems,pair=early_pair_cut$cut"; from="$from,pair:rd143"; fi
  if [ -d $W/early_gap_cut$cut ]; then systems="$systems,gap=early_gap_cut$cut"; from="$from,gap:rd143"; fi
  if [ -d $W/early_noise_cut$cut ]; then systems="$systems,noise=early_noise_cut$cut"; from="$from,noise:noise_rd143"; fi
  $PY -u scripts/checks/151_wowy.py --systems=$systems --ref=off --step4-from=$from --tag=early_cut$cut \
    > $L/score_cut$cut.log 2>&1
  code=$?
  echo "score cut $cut exit $code $(date '+%I:%M %p')" >> $L/score.done
  [ $code -eq 0 ] || failed=1
done
exit $failed

# The morning job's rating half with the early columns on, under a name of its own: nothing here touches the published
# tables or the site.  The published build's files are copied to the name `early_site`; then, as
# scripts/daily_update.sh does after its data steps: 2026-27 rated and written in place of its rows, its boosters
# saved; its standard errors' folds and standard errors; the site's files, written to outputs/early_build/site_on.
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/candidate_morning.sh > /dev/null 2>&1 &
# With CODE=main it runs the main folder's code (once the new code is there); the default is the side checkout's.
cd /a/code/spmm
O=/a/code/spmm/outputs
PY=/a/code/spmm/.venv/Scripts/python
L=$O/early_build/logs
if [ "${CODE:-side}" = "side" ]; then
  export PYTHONPATH="A:/code/spmm_early/src"
  export OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml"
  cd /a/code/spmm_early
fi
N=early_site
for suffix in "" _step3 _step4 _regular; do cp $O/season_ratings_product$suffix.parquet $O/season_ratings_$N$suffix.parquet; done
cp $O/csv/season_ratings_product_step4_multipliers.csv $O/csv/season_ratings_${N}_step4_multipliers.csv
cp $O/csv/wins_product_seasons.csv $O/csv/wins_${N}_seasons.csv
cp $O/rating_errors_product.parquet $O/rating_errors_$N.parquet
step() {   # $1 the log's name, then the command
  log=$L/candidate_$1.log; shift
  "$@" > "$log" 2>&1
  code=$?
  echo "candidate $(basename $log .log) exit $code $(date '+%I:%M %p')" >> $L/candidate.done
  [ $code -eq 0 ] || failed=1
}
failed=0
step build $PY -u -m openrapm build --seasons 2027 --name $N --replace-seasons --early-columns rd143_so_far \
  --save-models $N
rm -rf $O/within/${N}_k10
step folds $PY -u -m openrapm folds --models $N --base season_ratings_${N}_step3 --seasons 2027 --tag ${N}_k10 \
  --folds-per-repeat 10 --in-progress
step errors $PY -u -m openrapm errors --name $N --seasons 2027 --folds ${N}_k10
mkdir -p $O/early_build/site_on
step site $PY -u -m openrapm site --ratings $O/season_ratings_$N.parquet --openrapm-decomposition --power \
  --power-forecast --out-dir $O/early_build/site_on
[ $failed -eq 0 ] && echo "candidate ALL DONE $(date '+%I:%M %p')" >> $L/candidate.done
exit $failed

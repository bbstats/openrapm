# Every candidate table and every sum, in three processes: the random folds, then the three date fold sets.
#   bash scratch/2026-11-25_closest_defender/screen/rebuild_all.sh
cd /a/code/spmm
P=.venv/Scripts/python
S=scratch/2026-11-25_closest_defender/screen
L=outputs/direct/looks/logs
$P $S/screen.py prepare > $L/prepare.log 2>&1 || exit 1
i=0
for seasons in "1997,2000,2003,2006,2009,2012,2015,2018,2021,2024" "1998,2001,2004,2007,2010,2013,2016,2019,2022,2025" \
               "1999,2002,2005,2008,2011,2014,2017,2020,2023,2026"; do
  ( $P $S/looks.py --seasons $seasons --force > $L/r3_cands_$i.log 2>&1
    $P $S/screen.py build --seasons $seasons > $L/r3_build_$i.log 2>&1 ) &
  i=$((i + 1))
done
wait
for cut in 10 25 50; do
  ( $P $S/looks.py --split date --folds looks_cut$cut --seasons 1997-2026 --force > $L/r3_cands_cut$cut.log 2>&1
    $P $S/screen.py build --date looks_cut$cut > $L/r3_build_cut$cut.log 2>&1 ) &
done
wait
echo done > $L/rebuild_all.done

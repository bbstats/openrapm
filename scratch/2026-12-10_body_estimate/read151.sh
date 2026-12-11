#!/usr/bin/env bash
# Experiment 151's readings (notes/DECISIONS.md, "Experiment 151", readings 1 to 5), once build151.sh's lanes are
# done; build151.sh runs it last, and it can be run alone.  Every reading writes outputs/est151/readings.log.
#   5 first: each chain's own readings 151, 63 and 66 looked for in its log, from its last start; one missing is run
#     again with the chain's own command (experiment 150's chain once printed nothing and no FAILED line)
#   1-2. check 151 with the four arms, oncourt150 and wing149, reference oncourt150; then the rule (pairs151.py)
#   3. year over year against oncourt150 and wing149, as built and at matched width, by direction (yoy150.py)
#   4. the 2026 top 20 and who moves, beside oncourt150 (leaders151.py)
# The row of experiments/runs.csv is keyed by experiment, one a number: it is logged by hand with the report.
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
export OPENRAPM_CONFIG=A:/code/spmm/scratch/2026-12-10_body_estimate/config_est151.yaml
HERE=scratch/2026-12-10_body_estimate
DIR=outputs/est151
LOG=$DIR/driver.log
OUT=$DIR/readings.log
ARMS="est151p est151s est151a est151as"
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
reading() {                                       # reading MARKER python-arguments...: a failure is noted, not fatal
  local name=$1; shift
  [ -f "$DIR/done/read_$name" ] && { say "skip reading $name"; return 0; }
  say "start reading $name"
  echo "=== $(date '+%F %I:%M:%S %p') $name: $*" >> "$OUT"
  if $PY -u "$@" >> "$OUT" 2>&1; then touch "$DIR/done/read_$name"; say "done reading $name"
  else say "FAILED reading $name, see $OUT"; fi
}
since_start() {                                   # the chain log from its last start
  awk '/chain start:/ {buffer=""} {buffer = buffer $0 "\n"} END {printf "%s", buffer}' "outputs/$1_chain.log"
}

INC=outputs/season_ratings_wing149.parquet
for name in $ARMS; do
  log=$(since_start $name)
  grep -q "the shipped stage, every stint, by era" <<< "$log" \
    || reading chain151_$name scripts/checks/151_wowy.py --systems=wing149,noise_wing149,$name --ref=wing149 --tag=$name
  grep -q "year-over-year, pooled over scored seasons" <<< "$log" \
    || reading chain63_$name scripts/checks/63_yoy.py \
         --rankings=$name=outputs/season_ratings_$name.parquet,incumbent=$INC --ref=incumbent --tag=$name --splits=
  grep -q "compare_incumbent_${name}_2026.html" <<< "$log" \
    || reading chain66_$name scripts/checks/66_compare.py incumbent=$INC $name=outputs/season_ratings_$name.parquet \
         --season=2026 --top=20 --yoy=outputs/yoy_$name.parquet --ref=incumbent --open=0
done

reading wowy scripts/checks/151_wowy.py --systems=oncourt150,est151p,est151s,est151a,est151as,wing149 \
    --ref=oncourt150 --tag=est151
reading rule $HERE/pairs151.py est151

for name in $ARMS; do
  reading matched_$name scratch/2026-12-10_no_body/matched150.py $name matched$name
  reading yoy150_$name scripts/checks/63_yoy.py \
      --rankings=${name}_vs150=outputs/season_ratings_$name.parquet,incumbent=outputs/season_ratings_oncourt150.parquet \
      --ref=incumbent --tag=${name}_vs150 --splits=
  reading yoy150m_$name scripts/checks/63_yoy.py \
      --rankings=matched${name}_vs150=outputs/season_ratings_matched$name.parquet,incumbent=outputs/season_ratings_matched150.parquet \
      --ref=incumbent --tag=matched${name}_vs150 --splits=
  reading yoy149m_$name scripts/checks/63_yoy.py \
      --rankings=matched$name=outputs/season_ratings_matched$name.parquet,incumbent=$INC \
      --ref=incumbent --tag=matched$name --splits=
  reading directions150_$name scratch/2026-12-10_no_body/yoy150.py ${name}_vs150 matched${name}_vs150
  reading directions149_$name scratch/2026-12-10_no_body/yoy150.py $name matched$name
  reading leaders_$name $HERE/leaders151.py --today oncourt150 --new $name
done

say "readings done"

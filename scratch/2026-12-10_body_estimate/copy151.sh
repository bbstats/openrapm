#!/usr/bin/env bash
# Experiment 151's tables into the published ones, under the morning job's lock (the owner, 2026-12-11, through the
# question tool: "Adopt and publish both (Recommended)").  copy151.py does the work: every published file takes the
# full build's rows of every season, the files before kept as *_before_est151*, and the season panel with the
# estimate and its lines go into place.  Then the standard errors of 1997-2026 made again from est151a_k10 with the
# new multipliers, the file before kept.  After scratch/2026-12-08_wing_defense/copy149.sh.
#     bash scratch/2026-12-10_body_estimate/copy151.sh
set -euo pipefail
cd /a/code/spmm
. scripts/daily_lock.sh
take_lock "experiment 151's tables into the published ones" || exit 1
trap release_lock EXIT
export OPENRAPM_WRITE_PUBLISHED=1 PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
.venv/Scripts/python -I scratch/2026-12-10_body_estimate/copy151.py write
.venv/Scripts/python -I scratch/2026-12-10_body_estimate/copy151.py verify
[ -e outputs/rating_errors_product_before_est151.parquet ] || cp -p outputs/rating_errors_product.parquet outputs/rating_errors_product_before_est151.parquet
.venv/Scripts/python -u -m openrapm errors --seasons 1997-2026 --folds est151a_k10

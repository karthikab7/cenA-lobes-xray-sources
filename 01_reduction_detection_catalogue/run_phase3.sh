#!/bin/bash
# Phase 3: statistics chain, released catalogue, tables (henv python).
set -eo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/henv/bin/python
( cd work
  for s in k_audit k_response k_broad flux_scale sensitivity selection omega_and_test final_stats2 hr_bins; do
    echo "== $s"; $PY -W ignore $s.py > ../logs/20_$s.log 2>&1
  done )
# released catalogue
$PY -W ignore scripts/make_published_catalog.py > logs/30_published.log 2>&1
cp paper/cena_catalog.fits paper/cena_catalog.mrt paper/anc/
$PY -W ignore scripts/augment_published_catalog.py > logs/31_augment.log 2>&1
( cd work && $PY -W ignore update_anc_catalog.py > ../logs/32_update_anc.log 2>&1 )
$PY -W ignore scripts/finalize_anc_catalog.py > logs/33_finalize_anc.log 2>&1
# tables (make_tables first: obslog/spectra; tables.py then owns hrcensus/sampleflow/cxbmodels)
$PY -W ignore scripts/make_tables.py > logs/34_make_tables.log 2>&1 || echo "make_tables needs spectra (run after phase 4)"
( cd work && for s in fig2 fig6 fig7_tables tables; do echo "== $s"; $PY -W ignore $s.py > ../logs/35_$s.log 2>&1; done )
echo PHASE3_DONE > logs/phase3.status

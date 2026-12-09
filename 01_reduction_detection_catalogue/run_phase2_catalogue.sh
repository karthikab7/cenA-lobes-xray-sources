#!/bin/bash
# Phase 2: catalogue, cross-matches and HR posteriors (henv python).
set -eo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/henv/bin/python
$PY scripts/collate_photometry.py   > logs/05_collate.log 2>&1
$PY scripts/vet_catalog.py          > logs/06_vet.log 2>&1
$PY scripts/analysis_cenA.py        > logs/07_analysis_pass1.log 2>&1   # Gaia match + catalogue
( cd work && $PY build_ingredients.py > ../logs/08_pk14_ingredients.log 2>&1 )
( cd work && $PY pk14_hr.py           > ../logs/09_pk14_hr.log 2>&1 )
$PY scripts/analysis_cenA.py        > logs/10_analysis_pass2.log 2>&1   # with PK14 HR
$PY scripts/crossmatch_wise.py      > logs/11_wise.log 2>&1
echo PHASE2_DONE > logs/phase2.status

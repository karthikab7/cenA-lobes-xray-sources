#!/bin/bash
# Phase 4: bright-source spectra from the re-analysed catalogue.
# Usage: run_phase4_spectra.sh <hard_id> <star_ids comma-separated>
#   (IDs follow the regenerated cenA/spectra/bright_sources.txt; inspect it first)
set -eo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/henv/bin/python
$PY -W ignore scripts/make_bright_list.py > logs/40_bright_list.log 2>&1
bash scripts/extract_spectra_cenA.sh > logs/41_specextract.log 2>&1
export CONDA_PREFIX=$HOME/miniconda3/envs/henv HEADAS=$HOME/miniconda3/envs/henv/heasoft
source $HEADAS/BUILD_DIR/headas-init.sh >/dev/null 2>&1
export PYTHONPATH=$HEADAS/lib/python:$PYTHONPATH
$PY scripts/fit_spectra_cenA.py > logs/42_fit_baseline.log 2>&1
$PY scripts/fit_spectra_special.py "$1" "$2" > logs/43_fit_special.log 2>&1
$PY -W ignore scripts/make_tables.py > logs/44_make_tables.log 2>&1
# make_tables also writes an old-style tab_hrcensus; tables.py owns that table
( cd work && $PY -W ignore tables.py > ../logs/45_tables_after_spectra.log 2>&1 )
echo PHASE4_DONE > logs/phase4.status

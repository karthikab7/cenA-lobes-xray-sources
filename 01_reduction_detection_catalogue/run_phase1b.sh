#!/bin/bash
# Phase 1b: merge (henv python: astropy) then srcflux photometry (CIAO).
set -eo pipefail
cd "$(dirname "$0")/.."
~/miniconda3/envs/henv/bin/python scripts/merge_sources.py > logs/03_merge.log 2>&1
bash scripts/photometry_cenA.sh > logs/04_photometry.log 2>&1
echo PHASE1_DONE > logs/phase1.status

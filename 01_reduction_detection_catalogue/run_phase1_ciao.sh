#!/bin/bash
# Phase 1 of the 2026-10-08 re-analysis: everything in ONE astrometric frame.
# Fresh chandra_repro from the archive data (the original reduced/ evt2 files were
# modified in place by wcs_update after detection), then detection, merge,
# photometry and spectral extraction on those untouched evt2 files.
# astrometry_cenA.sh is deliberately NOT run (the paper applies no correction).
set -eo pipefail
cd /home/hashirama/research/paper1_cenA/reanalysis_2026-10-08
bash scripts/reduce_cenA.sh            > logs/01_reduce.log 2>&1
bash scripts/detect_cenA.sh            > logs/02_detect.log 2>&1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ciao-4.18
python scripts/merge_sources.py        > logs/03_merge.log 2>&1
bash scripts/photometry_cenA.sh        > logs/04_photometry.log 2>&1
echo PHASE1_DONE > logs/phase1.status

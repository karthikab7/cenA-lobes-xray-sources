#!/bin/bash
# Released catalogue, from scratch, in order (henv python).
set -eo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/henv/bin/python
$PY -W ignore scripts/make_published_catalog.py > logs/30_published.log 2>&1
cp paper/cena_catalog.fits paper/cena_catalog.mrt paper/anc/
$PY -W ignore scripts/augment_published_catalog.py > logs/31_augment.log 2>&1
( cd work && $PY -W ignore update_anc_catalog.py > ../logs/32_update_anc.log 2>&1 )
$PY -W ignore scripts/finalize_anc_catalog.py > logs/33_finalize_anc.log 2>&1
$PY -W ignore scripts/flag_partial_apertures.py > logs/34_flag_partial.log 2>&1
cat logs/33_finalize_anc.log logs/34_flag_partial.log

#!/bin/bash
# Reprocess Cen A ACIS-I data with CIAO 4.18 (chandra_repro -> level-2 evt2).
# Output: cenA/reduced/<ObsID>/repro/  (input to reproject_obs + wavdetect)
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ciao-4.18
source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null

RAW=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/raw
OUT=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/reduced
mkdir -p "$OUT"

for id in 15199 15200 15201 15202 15203; do
  echo "=== chandra_repro $id ==="
  mkdir -p "$OUT/$id"
  chandra_repro indir="$RAW/$id" outdir="$OUT/$id/repro" \
    cleanup=yes clobber=yes verbose=1
done

echo "=== reduction complete ==="
for id in 15199 15200 15201 15202 15203; do
  evt=$(ls "$OUT/$id/repro"/*repro_evt2.fits 2>/dev/null | head -1)
  printf "%s: %s\n" "$id" "$([ -n "$evt" ] && echo "$evt" || echo MISSING)"
done

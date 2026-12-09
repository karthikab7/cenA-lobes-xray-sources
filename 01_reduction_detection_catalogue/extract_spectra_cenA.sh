#!/bin/bash
# Extract spectra for the bright Cen A point sources (NET_broad >= 100 ct) listed
# in cenA/spectra/bright_sources.txt (srcid obsid ra dec field net), for spectral
# fitting in fit_spectra_cenA.py.
#
# For each source: source = 4" circle, background = 8"-30" annulus, both in
# celestial coords. specextract builds source+background PHA + ARF + RMF with PSF
# aperture correction, grouped to >=1 count/bin (we fit with C-statistic).
#
# Output: cenA/spectra/src<NN>_grp.pi (+ .arf .rmf and _bkg.pi) per source.
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ciao-4.18
source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null 2>&1

RED=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/reduced
SPEC=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/spectra
LIST="$SPEC/bright_sources.txt"
mkdir -p "$SPEC"

[[ ! -f "$LIST" ]] && { echo "ERROR: $LIST not found"; exit 1; }

while read -r id obsid ra dec field net; do
  [[ "$id" == \#* || -z "$id" ]] && continue
  evt="$RED/$obsid/repro/acisf${obsid}_repro_evt2.fits"
  out="$SPEC/src${id}"
  echo "=== src$id  ObsID $obsid  $field  (RA=$ra DEC=$dec, ~$net ct) ==="

  src="circle(${ra}d,${dec}d,4\")"
  bkg="annulus(${ra}d,${dec}d,8\",30\")"

  specextract \
    infile="${evt}[sky=${src}]" \
    bkgfile="${evt}[sky=${bkg}]" \
    outroot="$out" \
    weight=no correctpsf=yes \
    bkgresp=yes \
    grouptype=NUM_CTS binspec=1 \
    clobber=yes verbose=1
done < "$LIST"

echo
echo "=== Spectral extraction complete ==="
echo "Next: python scripts/fit_spectra_cenA.py"

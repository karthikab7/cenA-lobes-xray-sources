#!/bin/bash
# Referee comment 5: radio-X-ray spatial comparison, all variants. Outputs in out/.
# Parkes runs: done 2026-10-29. MWA runs: need ../radio_data/mwa_mckinley2022_raw/cena_mwa.fits
# (CDS J/other/NatAs/6.109; CDS was unreachable on 2026-10-29 from both the laptop and c16).
set -e
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate henv
P=../radio_data/parkes_osullivan2013/CenA_1400_totalintensity.fits
M=../radio_data/mwa_mckinley2022_raw/cena_mwa.fits
# 1. reproduce the published (as-reviewed) numbers: flux-image weights, nearest pixel
python radio_compare.py $P --label parkes1400 --beam-arcmin 14.4 --weight fluximg --interp nearest
# 2. corrected weights, and the off-axis-preserving rotation null
python radio_compare.py $P --label parkes1400 --beam-arcmin 14.4 --weight expmap --interp bilinear
for hp in 3 5 8; do
  python radio_compare.py $P --label parkes1400_hp$hp --hp-factor $hp --beam-arcmin 14.4 --weight rotate --interp bilinear
done
# 3. ATCA+Parkes 1.4 GHz (Feain et al. 2011, from NED, 2026-11-02): native resolution, diffuse
#    (compact sources median-filtered out, 3 arcmin window), high-pass of the diffuse map at
#    5, 10, 20 arcmin (6, 12, 24 beams), beam-matched to Parkes, and compact radio counterparts
A=../radio_data/atca_feain2011/fce2011.fits.gz
for hp in 6 12 24; do
  python radio_compare.py $A --label atca1400_hp$hp --hp-factor $hp --weight rotate --interp bilinear \
    --median-arcmin 3 --match-beam-arcmin 14.4 --compact-snr 5 --match-arcsec 20
done
python radio_compare.py $A --label atca1400 --hp-factor 12 --weight expmap --interp bilinear --median-arcmin 3
# 4. MWA 185 MHz (when available): native resolution, then convolved to the Parkes beam
if [ -f "$M" ]; then
  for hp in 3 5 8; do
    python radio_compare.py $M --label mwa185_hp$hp --hp-factor $hp --weight rotate --interp bilinear --match-beam-arcmin 14.4
  done
  python radio_compare.py $M --label mwa185 --weight expmap --interp bilinear --match-beam-arcmin 14.4
else
  echo "MWA image not present: $M" >&2
fi

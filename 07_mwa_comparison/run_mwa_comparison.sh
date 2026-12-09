#!/bin/bash
# Referee 2, comment 4: MWA 185 MHz image (McKinley et al. 2022), received from S. Tingay on 19 Nov 2026.
# Same tests and null (rotation about the aimpoint, off-axis angle kept) as the ATCA comparison of Sect. 4.1
# (../referee_revision_v3_2026-10-29/radio_analysis/run_radio_comparison.sh). Outputs in out/.
# High-pass factors chosen so that the smoothing FWHM is 5, 10, 20 arcmin for the 1.48' MWA beam,
# i.e. the same angular scales as quoted in the paper for ATCA.
set -e
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate henv
RC=../referee_revision_v3_2026-10-29/radio_analysis/radio_compare.py
M=../referee_revision_v3_2026-10-29/radio_data/mwa_mckinley2022/CenA_2015_2018_joint_145_robust0_image_pb_8_ims_08_weighted.fits
for hp in 3.38 6.76 13.51; do
  python -I $RC $M --label mwa185_hp$hp --hp-factor $hp --weight rotate --interp bilinear \
    --median-arcmin 3 --match-beam-arcmin 14.4 --compact-snr 5 --match-arcsec 30 --outdir out
done
python -I $RC $M --label mwa185 --hp-factor 6.76 --weight expmap --interp bilinear --median-arcmin 3 --outdir out
# larger median window (compact sources are only ~2 MWA beams inside a 3' window)
python -I $RC $M --label mwa185_med5 --hp-factor 6.76 --weight rotate --interp bilinear --median-arcmin 5 --outdir out

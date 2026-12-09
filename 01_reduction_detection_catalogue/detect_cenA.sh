#!/bin/bash
# Multi-band wavdetect for Cen A GRL point-source census.
# Runs wavdetect on all 4 bands (broad/soft/medium/hard) per ObsID so that
# sources only visible in one band are not missed.
# Changes from v1: 4 bands; scales include 16.0; sigthresh=1e-6 (looser →
#   more sources; false positives cleaned by merge_sources.py NET_COUNTS cut).
# Output: per-band source lists in cenA/sources/<obsid>/<obsid>_<band>_src.fits
# Next step: python scripts/merge_sources.py
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ciao-4.18
source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null 2>&1

RED=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/reduced
SRC=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources
mkdir -p "$SRC"
declare -A REG=([15199]=S1 [15200]=S2 [15201]=N1 [15202]=N2 [15203]=N3)

for id in 15199 15200 15201 15202 15203; do
  # Prefer astrometry-corrected evt2 if it exists (after running astrometry_cenA.sh)
  evt="$RED/$id/repro/acisf${id}_repro_evt2_wcs.fits"
  [[ ! -f "$evt" ]] && evt="$RED/$id/repro/acisf${id}_repro_evt2.fits"
  od="$SRC/$id"; mkdir -p "$od"

  echo "=== fluximage $id (${REG[$id]}) ==="
  fluximage "$evt" outroot="$od/${id}_" \
    bands=broad,soft,medium,hard binsize=1 psfecf=0.9 clobber=yes

  for band in broad soft medium hard; do
    img=$(ls "$od/${id}_${band}"*thresh.img    2>/dev/null | head -1)
    exp=$(ls "$od/${id}_${band}"*thresh.expmap 2>/dev/null | head -1)
    psf=$(ls "$od/${id}_${band}"*.psfmap       2>/dev/null | head -1)
    [[ -z "$img" ]] && { echo "  WARNING: no $band image for $id, skipping"; continue; }

    echo "=== wavdetect $id $band ==="
    wavdetect infile="$img" expfile="$exp" psffile="$psf" \
      outfile="$od/${id}_${band}_src.fits" \
      scellfile="$od/${id}_${band}_scell.fits" \
      imagefile="$od/${id}_${band}_recon.fits" \
      defnbkgfile="$od/${id}_${band}_nbkg.fits" \
      regfile="$od/${id}_${band}_src.reg" \
      scales="1.0 2.0 4.0 8.0 16.0" sigthresh=1e-6 clobber=yes
  done
done

echo
echo "=== per-band source counts (published: S1=34 S2=41 N1=52 N2=40 N3=47, tot=214) ==="
for id in 15199 15200 15201 15202 15203; do
  for band in broad soft medium hard; do
    f="$SRC/$id/${id}_${band}_src.fits"
    [[ -f "$f" ]] && n=$(dmlist "$f" counts 2>/dev/null) || n="-"
    printf "  %s %s %-6s: %s sources\n" "$id" "${REG[$id]}" "$band" "$n"
  done
done
echo
echo "Next: python scripts/merge_sources.py"

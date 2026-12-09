#!/bin/bash
# Source photometry for the merged Cen A point-source catalog.
# Uses CIAO srcflux to compute net counts, count rates, and absorbed fluxes
# in soft (0.5-1.2), medium (1.2-2.0), hard (2.0-7.0), broad (0.5-7.0) keV
# for every source in every ObsID where it falls within the FOV.
#
# Spectral model: absorbed powerlaw (Gamma=1.7, NH=8.36e20 cm^-2 = Galactic)
# This is the standard assumption for XRB census papers.
#
# Output: cenA/photometry/<obsid>_src<NNN>_<band>_flux.fits per source per band
#         cenA/photometry/photom_master.fits  (collated by analysis_cenA.py)
#
# Runtime: ~5-10 min for 200 sources × 5 ObsIDs (srcflux is parallelised)
#
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ciao-4.18
source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null 2>&1

RED=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/reduced
SRC=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources
PHOT=/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/photometry
# Per-ObsID RA/DEC-only position lists written by merge_sources.py (psfsize_srcs
# rejects the full multi-column catalogue with its int64 OBSID column). Using one
# list per field means srcflux only processes in-FOV sources instead of erroring
# on every out-of-field position.
mkdir -p "$PHOT"
# 2026-10-08: private, clean tmpdir per field (a shared /tmp left by an
# interrupted run made parallel arfcorr fail with "could not find key xpos").
TMPROOT="$(dirname "$PHOT")/../tmp_srcflux"

# Galactic NH toward Cen A = 8.36e20 cm^-2 = 0.0836 in XSPEC units (1e22 cm^-2)
# CIAO 4.18 srcflux: spectral model and absorption are separate parameters;
# absmodel/absparams are used only to derive the *unabsorbed* flux.
NH=0.0836
GAMMA=1.7
MODEL="xspowerlaw.pow1"
PARAMS="pow1.PhoIndex=${GAMMA}"
ABSMODEL="xsphabs.abs1"
ABSPARAMS="abs1.nH=${NH}"

for id in ${OBSIDS:-15199 15200 15201 15202 15203}; do
  evt="$RED/$id/repro/acisf${id}_repro_evt2_wcs.fits"
  [[ ! -f "$evt" ]] && evt="$RED/$id/repro/acisf${id}_repro_evt2.fits"
  fov="$SRC/$id/${id}.fov"
  asol=$(ls "$RED/$id/repro/pcadf"*asol1.fits 2>/dev/null | head -1)
  msk=$(ls "$RED/$id/repro/acisf${id}"*msk1.fits 2>/dev/null | head -1)
  bpix=$(ls "$RED/$id/repro/acisf${id}_repro_bpix1.fits" 2>/dev/null | head -1)
  pos="$SRC/cenA_positions_${id}.fits"
  od="$PHOT/$id"; mkdir -p "$od"
  TMPD="$TMPROOT/$id"; rm -rf "$TMPD"; mkdir -p "$TMPD"

  [[ ! -f "$pos" ]] && {
    echo "ERROR: $pos not found. Run merge_sources.py first."
    exit 1
  }

  echo "=== srcflux ObsID $id ($(dmlist "$pos" counts 2>/dev/null) sources) ==="

  # srcflux reads RA/DEC from this field's source list; fovfile guards the edge.
  srcflux "$evt" \
    pos="$pos" \
    outroot="$od/${id}_" \
    bands=broad,soft,medium,hard \
    model="$MODEL" \
    paramvals="$PARAMS" \
    absmodel="$ABSMODEL" \
    absparams="$ABSPARAMS" \
    fovfile="$fov" \
    asolfile="$asol" \
    mskfile="$msk" \
    bpixfile="$bpix" \
    psfmethod=arfcorr \
    tmpdir="$TMPD" \
    verbose=1 \
    clobber=yes

  echo "  Output in $od/"
done

echo
echo "=== Photometry complete ==="
echo "Next: python scripts/analysis_cenA.py"

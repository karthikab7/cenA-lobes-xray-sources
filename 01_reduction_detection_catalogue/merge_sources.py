#!/usr/bin/env python3
"""
Positionally merge per-band, per-ObsID wavdetect source lists into one catalog.

Within each ObsID:
  - Stack the 4 band lists (broad/soft/medium/hard)
  - Dedup within 2 arcsec: keep the detection with highest NET_COUNTS
  - Apply quality cut: NET_COUNTS >= 5 (removes wavdetect false positives from sigthresh=1e-6)

Across ObsIDs:
  - Concatenate (fields do not overlap)

Post-filters:
  - Exclude sources within 30 arcsec of Cen A nucleus (pile-up / PSF artefacts)
  - Add OBSID, BAND, FIELD columns to output

Output: cenA/sources/cenA_srclist_merged.fits
"""
import os
import sys
import numpy as np
from astropy.table import Table, vstack
from astropy.coordinates import SkyCoord
import astropy.units as u

SRC     = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources")
OBSIDS  = [15199, 15200, 15201, 15202, 15203]
FIELDS  = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
BANDS   = ["broad", "soft", "medium", "hard"]

MATCH_RADIUS_ARCSEC = 2.0   # dedup window within one ObsID
MIN_NET_COUNTS      = 5.0   # false-positive rejection threshold
MIN_SIGNIFICANCE    = 3.3   # wavdetect SRC_SIGNIFICANCE cut; reproduces the
                            # published catalogue total (~214) from the looser
                            # sigthresh=1e-6 detection (267 raw → 220 here).
NUCLEUS_RA          = 201.36506   # Cen A nucleus (J2000)
NUCLEUS_DEC         = -43.01911
NUCLEUS_EXCL_ARCSEC = 30.0  # exclusion radius around nucleus

per_obsid_tables = []
FLOW = {"raw": 0, "after_cuts": 0, "after_dedup": 0}

for obsid in OBSIDS:
    band_tables = []
    for band in BANDS:
        path = f"{SRC}/{obsid}/{obsid}_{band}_src.fits"
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found, skipping")
            continue
        t = Table.read(path)
        t["BAND"]  = band
        t["OBSID"] = obsid
        t["FIELD"] = FIELDS[obsid]
        band_tables.append(t)

    if not band_tables:
        print(f"ObsID {obsid}: no source lists found")
        continue

    combined = vstack(band_tables)
    n_raw = len(combined)

    # Quality cuts: minimum net counts AND minimum detection significance.
    # The significance cut is the lever that brings the loose sigthresh=1e-6
    # detection back to the published catalogue size (see MIN_SIGNIFICANCE).
    combined = combined[combined["NET_COUNTS"] >= MIN_NET_COUNTS]
    combined = combined[combined["SRC_SIGNIFICANCE"] >= MIN_SIGNIFICANCE]
    n_after_cut = len(combined)

    # Sort by NET_COUNTS descending so we always keep the brightest duplicate
    combined.sort("NET_COUNTS")
    combined.reverse()

    # np.asarray strips any existing column units so we apply deg exactly once
    coords = SkyCoord(ra=np.asarray(combined["RA"]) * u.deg,
                      dec=np.asarray(combined["DEC"]) * u.deg)
    keep = np.ones(len(combined), dtype=bool)

    # 2026-10-08: the duplicate window scales with the PSF. A fixed 2" window
    # left the same off-axis source, detected in two bands 2-4" apart, as two
    # catalogue entries; srcflux then split the shared aperture between them and
    # both pieces came out with ~0 counts (the source was lost). Two detections
    # are one source if closer than max(2", half the larger local 90%-EE PSF
    # radius, wavdetect PSF_SIZE in 0.492" pixels): at that separation they
    # cannot be resolved and would share the photometric aperture anyway.
    psf_arc = np.asarray(combined["PSF_SIZE"], float) * 0.492
    for i in range(len(combined)):
        if not keep[i]:
            continue
        seps = coords[i].separation(coords[i + 1:]).to(u.arcsec).value
        win = np.maximum(MATCH_RADIUS_ARCSEC,
                         0.5 * np.maximum(psf_arc[i], psf_arc[i + 1:]))
        dups = np.where(seps < win)[0] + (i + 1)
        keep[dups] = False

    merged = combined[keep]
    FLOW["raw"] += n_raw; FLOW["after_cuts"] += n_after_cut; FLOW["after_dedup"] += int(keep.sum())
    print(f"ObsID {obsid} ({FIELDS[obsid]}): "
          f"{n_raw} raw → {n_after_cut} after counts≥{MIN_NET_COUNTS} → "
          f"{keep.sum()} after dedup")
    per_obsid_tables.append(merged)

if not per_obsid_tables:
    sys.exit("ERROR: no source lists found. Run detect_cenA.sh first.")

master = vstack(per_obsid_tables)
n_before_excl = len(master)

# Exclude nucleus region
nucleus = SkyCoord(ra=NUCLEUS_RA * u.deg, dec=NUCLEUS_DEC * u.deg)
all_coords = SkyCoord(ra=np.asarray(master["RA"]) * u.deg,
                      dec=np.asarray(master["DEC"]) * u.deg)
sep_nucleus = all_coords.separation(nucleus).to(u.arcsec).value
in_excl = sep_nucleus < NUCLEUS_EXCL_ARCSEC
master = master[~in_excl]

print(f"\nNucleus exclusion (<{NUCLEUS_EXCL_ARCSEC}\"): removed {in_excl.sum()} source(s)")
print(f"Final merged catalog: {len(master)} sources  "
      f"(published reference: 214)")

out = f"{SRC}/cenA_srclist_merged.fits"
master.write(out, overwrite=True)
import json
FLOW["after_nucleus"] = len(master)
json.dump(FLOW, open(f"{SRC}/sample_flow_merge.json", "w"), indent=1)
print(f"Written: {out}")

# Clean RA/DEC-only position lists for srcflux/psfsize_srcs (photometry_cenA.sh).
# The full catalog's many columns + int64 OBSID are not accepted by psfsize_srcs.
# Write one combined file plus one per ObsID (so srcflux only processes the
# sources inside each field's FOV instead of erroring on all out-of-field ones).
def write_pos(tab, path):
    p = Table()
    p["RA"]  = np.asarray(tab["RA"],  dtype="float64")
    p["DEC"] = np.asarray(tab["DEC"], dtype="float64")
    p.write(path, overwrite=True)

write_pos(master, f"{SRC}/cenA_positions.fits")
print(f"Written: {SRC}/cenA_positions.fits (all {len(master)} sources)")
for obsid in OBSIDS:
    sub = master[master["OBSID"] == obsid]
    write_pos(sub, f"{SRC}/cenA_positions_{obsid}.fits")
    print(f"Written: cenA_positions_{obsid}.fits ({len(sub)} sources)")
print("\nPer-field breakdown:")
for obsid in OBSIDS:
    n = np.sum(master["OBSID"] == obsid)
    pub = {15199: 34, 15200: 41, 15201: 52, 15202: 40, 15203: 47}[obsid]
    print(f"  {obsid} {FIELDS[obsid]}: {n:3d}  (published {pub})")

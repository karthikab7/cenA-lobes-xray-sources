#!/usr/bin/env python3
"""
Produce the final vetted Cen A point-source catalogue from the collated
photometry (cenA_photometry_master.fits, written by collate_photometry.py).

Vetting policy (deliberately conservative — see ANALYSIS_NOTES.txt):
  * REMOVE only what is provably spurious: detections with zero broad-band gross
    counts in the srcflux aperture (wavdetect noise peaks at sigthresh=1e-6,
    concentrated in the off-axis northern fields). These are NOT real sources.
  * KEEP everything with real counts, but add a QUALITY flag so faint/marginal
    sources are transparent and a stricter science cut can be applied downstream:
        QUALITY = "good"     : broad NET >= NET_GOOD and SIGNIF >= SIG_GOOD
                  "marginal" : confirmed (gross>=1) but below those thresholds
  * A CONFIRMED boolean marks survivors of the spurious removal.

Output:
  cenA/catalog/cenA_catalog_final.fits / .csv  (confirmed sources only)
  Prints per-field good/marginal/removed breakdown.
"""
import os
import numpy as np
from astropy.table import Table

CAT   = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog")
MASTER = f"{CAT}/cenA_photometry_master.fits"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}

# Spurious removal: require at least this many raw counts in the broad aperture.
MIN_GROSS_BROAD = 1.0
# Quality flagging (kept either way):
NET_GOOD = 5.0     # broad net counts for a "good" source
SIG_GOOD = 3.0     # srcflux broad significance for a "good" source

t = Table.read(MASTER)
gross = np.asarray(t["GROSS_broad"])
net   = np.asarray(t["NET_broad"])
sig   = np.asarray(t["SIGNIF"])

confirmed = gross >= MIN_GROSS_BROAD
removed   = ~confirmed

t["CONFIRMED"] = confirmed
quality = np.where((net >= NET_GOOD) & (sig >= SIG_GOOD), "good", "marginal")
quality = np.array(quality, dtype="U8")
quality[removed] = "spurious"
t["QUALITY"] = quality

final = t[confirmed]
final.sort(["FIELD", "NET_broad"]); final.reverse()

fits_out = f"{CAT}/cenA_catalog_final.fits"
csv_out  = f"{CAT}/cenA_catalog_final.csv"
final.write(fits_out, overwrite=True)
final.write(csv_out, overwrite=True, format="ascii.csv")

# ---- report ----
print(f"Vetting policy: remove broad gross<{MIN_GROSS_BROAD:.0f} ct (spurious); "
      f"flag good = net>={NET_GOOD:.0f} & signif>={SIG_GOOD:.0f}\n")
print(f"{'Field':6s}{'raw':>5s}{'removed':>9s}{'good':>6s}{'marg':>6s}{'final':>7s}{'pub':>6s}")
pub = {"S1": 34, "S2": 41, "N1": 52, "N2": 40, "N3": 47}
tg = tm = tf = tr = traw = 0
for oid in OBSIDS:
    f = FIELDS[oid]
    m = t["OBSID"] == oid
    nraw = int(m.sum())
    nrem = int((m & removed).sum())
    ngood = int((m & confirmed & (t["QUALITY"] == "good")).sum())
    nmarg = int((m & confirmed & (t["QUALITY"] == "marginal")).sum())
    nfin = ngood + nmarg
    print(f"{f:6s}{nraw:>5d}{nrem:>9d}{ngood:>6d}{nmarg:>6d}{nfin:>7d}{pub[f]:>6d}")
    traw += nraw; tr += nrem; tg += ngood; tm += nmarg; tf += nfin
print(f"{'TOTAL':6s}{traw:>5d}{tr:>9d}{tg:>6d}{tm:>6d}{tf:>7d}{214:>6d}")
print(f"\nFinal vetted catalogue: {len(final)} sources "
      f"({tg} good, {tm} marginal) -> {fits_out}")

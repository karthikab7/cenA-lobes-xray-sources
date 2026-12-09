#!/usr/bin/env python3
"""
Collate per-ObsID, per-band srcflux output (.flux tables from photometry_cenA.sh)
into a single photometry catalogue for the Cen A point-source census.

For each ObsID the four band files (broad/soft/medium/hard) share the same row
order (same input position list), so bands are combined by row index.

Per source we keep: position, field, net counts + rate per band, broad-band
absorbed and unabsorbed model fluxes (aperture-corrected, erg/cm^2/s), detection
significance, and a hardness ratio HR = (H - S) / (H + S) from net counts.

Output: cenA/catalog/cenA_photometry_master.fits  (+ .csv)
"""
import os
import numpy as np
from astropy.table import Table, vstack

PHOT   = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/photometry")
OUTDIR = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog")
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
BANDS  = ["broad", "soft", "medium", "hard"]
os.makedirs(OUTDIR, exist_ok=True)

rows = []
for obsid in OBSIDS:
    bt = {}
    for b in BANDS:
        p = f"{PHOT}/{obsid}/{obsid}__{b}.flux"
        bt[b] = Table.read(p)
    n = len(bt["broad"])
    t = Table()
    t["FIELD"] = [FIELDS[obsid]] * n
    t["OBSID"] = [obsid] * n
    t["RA"]    = np.asarray(bt["broad"]["RA"], dtype="float64")
    t["DEC"]   = np.asarray(bt["broad"]["Dec"], dtype="float64")
    t["INSIDE_FOV"] = np.asarray(bt["broad"]["INSIDE_FOV"])
    t["SIGNIF"] = np.asarray(bt["broad"]["SRC_SIGNIFICANCE"])
    for b in BANDS:
        t[f"GROSS_{b}"] = np.asarray(bt[b]["COUNTS"])      # raw counts in aperture
        t[f"NET_{b}"]  = np.asarray(bt[b]["NET_COUNTS"])   # background-subtracted
        t[f"NETERR_{b}"] = np.asarray(bt[b]["NET_ERR"])
        t[f"RATE_{b}"] = np.asarray(bt[b]["NET_RATE"])
    # broad-band model fluxes (erg/cm^2/s), aperture-corrected
    t["FLUX_ABS"]   = np.asarray(bt["broad"]["NET_MFLUX_APER"])
    t["FLUX_UNABS"] = np.asarray(bt["broad"]["NET_UMFLUX_APER"])
    t["UPPER_LIMIT"] = np.asarray(bt["broad"]["UPPER_LIMIT"])
    # hardness ratio from net counts, S = 0.5-2.0 keV (soft + medium),
    # H = 2.0-7.0 keV (hard) -- matches the band definition stated in the paper
    # and the logN-logS soft band.
    S = np.asarray(bt["soft"]["NET_COUNTS"]) + np.asarray(bt["medium"]["NET_COUNTS"])
    H = np.asarray(bt["hard"]["NET_COUNTS"])
    denom = H + S
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = np.where(denom != 0, (H - S) / denom, np.nan)
    t["HR"] = hr
    rows.append(t)

cat = vstack(rows)
cat.sort(["FIELD", "NET_broad"])
cat.reverse()

fits_out = f"{OUTDIR}/cenA_photometry_master.fits"
csv_out  = f"{OUTDIR}/cenA_photometry_master.csv"
cat.write(fits_out, overwrite=True)
cat.write(csv_out, overwrite=True, format="ascii.csv")

# ---- summary ----
print(f"Collated {len(cat)} sources -> {fits_out}")
print(f"\nPer-field (sources, median broad net cts, total broad net cts):")
for oid in OBSIDS:
    m = cat["OBSID"] == oid
    nc = cat["NET_broad"][m]
    print(f"  {FIELDS[oid]} ({oid}): {m.sum():3d} src   "
          f"median={np.median(nc):6.1f} ct   total={nc.sum():7.0f} ct")

fa = cat["FLUX_ABS"]; fa = fa[np.isfinite(fa) & (fa > 0)]
print(f"\nBroad-band absorbed flux (0.5-7 keV), {len(fa)} with positive flux:")
print(f"  min  = {fa.min():.2e} erg/cm^2/s")
print(f"  med  = {np.median(fa):.2e} erg/cm^2/s")
print(f"  max  = {fa.max():.2e} erg/cm^2/s")

print(f"\nHardness ratio HR=(H-S)/(H+S): "
      f"median={np.nanmedian(cat['HR']):+.2f}  "
      f"soft(HR<-0.3)={np.sum(cat['HR']<-0.3)}  "
      f"hard(HR>+0.3)={np.sum(cat['HR']>0.3)}")

print(f"\n10 brightest sources (broad net counts):")
top = cat[:10]
print(f"  {'FIELD':5s} {'RA':>9s} {'DEC':>9s} {'NET_b':>7s} {'RATE_b':>10s} "
      f"{'FLUX_ABS':>10s} {'HR':>6s}")
for r in top:
    print(f"  {r['FIELD']:5s} {r['RA']:9.4f} {r['DEC']:9.4f} {r['NET_broad']:7.1f} "
          f"{r['RATE_broad']:10.2e} {r['FLUX_ABS']:10.2e} {r['HR']:+6.2f}")

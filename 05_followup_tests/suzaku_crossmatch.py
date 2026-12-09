#!/usr/bin/env python3
"""Chandra counterparts of the Suzaku XIS 'spots' of Stawarz et al. (2013), within
their 1.5' extraction radius, from the re-analysed 194-source catalogue."""
import numpy as np
from astropy.table import Table
cat = Table.read("/home/hashirama/research/paper1_cenA/submission_2026-10-09/arxiv/source/anc/cena_catalog.fits")
sz = Table.read("suzaku/stawarz2013_spots.csv", format="ascii.csv")
s = lambda c: np.array([str(x).strip() for x in cat[c]])
ra, de = np.asarray(cat["RAdeg"], float), np.asarray(cat["DEdeg"], float)
F = np.asarray(cat["Fabs"], float)
out = []
for r in sz:
    d = np.hypot((ra - r["ra"]) * np.cos(np.radians(r["dec"])), de - r["dec"]) * 60
    m = d < 1.5
    idx = np.where(m)[0][np.argsort(d[m])]
    tot = np.nansum(F[m])
    desc = "; ".join(f"ID{int(cat['ID'][i])} {d[i]:.2f}' {s('Qual')[i]} {s('Class')[i]} N={cat['NETb'][i]:.0f} "
                     f"HR={cat['HR'][i]:+.2f} F={F[i]:.2g}" + (f" G={cat['Gmag'][i]:.1f}" if s('Gaia')[i]=='Y' else "")
                     for i in idx)
    top = idx[np.nanargmax(F[idx])] if len(idx) else None
    frac = F[top]/tot if top is not None and tot > 0 else np.nan
    print(f"{r['label']:14s} {r['field']:6s} n_Chandra={m.sum():2d}  sumF(0.5-7)={tot:.2g}  brightest share={frac:.2f}\n   {desc}")
    out.append((r["label"], r["field"], int(m.sum()), tot, frac, desc))
Table(rows=out, names=("label", "field", "n_chandra_1p5arcmin", "sum_Fabs_0p5_7", "brightest_share", "members")).write(
    "suzaku/suzaku_chandra_crossmatch.csv", format="ascii.csv", overwrite=True)

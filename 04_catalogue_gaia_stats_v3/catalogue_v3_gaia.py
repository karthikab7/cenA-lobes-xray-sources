#!/usr/bin/env python3
"""v3 catalogue: Gaia DR3 match radius max(1.5", 3*ePos) instead of a fixed 1.5".

The fixed radius missed bright stars off-axis (e.g. HD 116386 = ID 156 at 2.15").
Re-matches every source against the same per-field Gaia cones used before
(reanalysis cenA/astrometry/gaia_<obsid>.fits; G<19, as in the original query),
updates Gaia/Gmag, re-derives Class with the paper's rule (AGN: W1-W2>=0.8;
star: Gaia match that is not a WISE AGN; uncl otherwise), and reports the
chance-alignment expectation for the scaled radii.  Writes anc/cena_catalog.{fits,mrt}.
"""
import os
import numpy as np
from astropy.io import ascii
from astropy.table import Table, MaskedColumn

V = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AST = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/astrometry"
F2O = {"S1": 15199, "S2": 15200, "N1": 15201, "N2": 15202, "N3": 15203}
t = Table.read(f"{V}/anc/cena_catalog.fits")
s = lambda k: np.array([str(x).strip() for x in t[k]])
fld = s("Field")
gaia = np.zeros(len(t), bool); gmag = np.full(len(t), np.nan); nch = 0.0
for f, o in F2O.items():
    g = Table.read(f"{AST}/gaia_{o}.fits")
    gr, gd, gm = (np.asarray(g[k], float) for k in ("RA", "DEC", "G_MAG"))
    rho = len(g)/(np.pi*0.4**2)                     # deg^-2 (0.4-deg cones, as for the published density)
    for i in np.where(fld == f)[0]:
        rad = max(1.5, 3*float(t["ePos"][i]))
        d = np.hypot((gr - t["RAdeg"][i])*np.cos(np.radians(t["DEdeg"][i])), gd - t["DEdeg"][i])*3600
        k = int(np.argmin(d)); nch += rho*np.pi*(rad/3600)**2
        if d[k] < rad:
            gaia[i] = True; gmag[i] = gm[k]
old_g = s("Gaia") == "Y"
w12 = np.asarray(t["W1W2"], float)
agn = (s("WISE") == "Y") & np.isfinite(w12) & (w12 >= 0.8)
cls = np.where(agn, "AGN", np.where(gaia, "star", "uncl"))
print(f"Gaia matches: {old_g.sum()} (1.5\") -> {gaia.sum()} (scaled); lost: {(old_g & ~gaia).sum()}; "
      f"expected chance alignments {nch:.2f}")
print("new matches (ID, G, class):", [(int(t['ID'][i]), round(float(gmag[i]), 2), cls[i]) for i in np.where(gaia & ~old_g)[0]])
t["Gaia"] = np.where(gaia, "Y", "N"); t["Gmag"] = gmag; t["Class"] = np.asarray(cls, dtype="U4")
t["Gaia"].description = "Gaia DR3 counterpart within max(1.5 arcsec, 3*ePos) (Y/N)"
print("Class totals:", {k: int((cls == k).sum()) for k in ("AGN", "star", "uncl")})
t.write(f"{V}/anc/cena_catalog.fits", overwrite=True)
r2 = t.copy()
for c in r2.colnames:
    if np.asarray(r2[c]).dtype.kind == "f":
        r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
hdr = open(f"{V}/anc/cena_catalog.mrt").read().split("====", 1)[0]
ascii.write(r2, f"{V}/anc/cena_catalog.mrt", format="mrt", overwrite=True)
txt = open(f"{V}/anc/cena_catalog.mrt").read()
open(f"{V}/anc/cena_catalog.mrt", "w").write(hdr + "====" + txt.split("====", 1)[1])
np.save(f"{V}/logs/gaia_chance.npy", np.array([nch]))

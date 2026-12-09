#!/usr/bin/env python3
"""Stern et al. (2012) W1-W2>=0.8 (calibrated for W2<=15.05) versus the
magnitude-dependent R90 criterion of Assef et al. (2018, ApJS 234, 23, Eq. 4:
W1-W2 > 0.650 exp[0.153 (W2-13.86)^2] for W2>13.86, else > 0.650), applied to
the AllWISE matches of the re-analysed catalogue."""
import numpy as np
from astropy.table import Table
w = Table.read("../cenA/catalog/cenA_wise_xmatch.csv", format="ascii.csv")
c = Table.read("../cenA/catalog/cenA_catalog_paper.fits")
m = np.asarray(w["WISE_MATCH"]).astype(str) == "True"
c12 = np.asarray(w["W1W2"], float); w2 = np.asarray(w["W2MAG"], float)
stern = m & (c12 >= 0.8)
thr = np.where(w2 > 13.86, 0.650*np.exp(0.153*(w2-13.86)**2), 0.650)
r90 = m & (c12 > thr)
gaia = np.asarray(c["GAIA_MATCH"]).astype(bool)
print(f"matches {m.sum()}; Stern AGN {stern.sum()} (of which W2>15.05: {(stern & (w2>15.05)).sum()}); "
      f"R90 AGN {r90.sum()}; Stern & R90 {(stern & r90).sum()}; Stern not R90 {(stern & ~r90).sum()}; R90 not Stern {(r90 & ~stern).sum()}")
for i in np.where(stern & gaia)[0]:
    print(f"  Gaia+Stern-AGN row {i}: G={c['GAIA_GMAG'][i]:.2f} W2={w2[i]:.2f} W1-W2={c12[i]:.2f} R90 thr={thr[i]:.2f} -> R90 {'AGN' if r90[i] else 'NOT AGN'}")

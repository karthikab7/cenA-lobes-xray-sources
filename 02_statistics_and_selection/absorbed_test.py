"""Is the count deficit a flux-definition mismatch?

Our source fluxes are srcflux NET_MFLUX_APER: the ABSORBED 0.5-2 keV model flux,
i.e. what the detector sees through the Galactic column toward Cen A
(N_H = 8.4e20 cm^-2).  Extragalactic number-count compilations are normally
quoted in terms of fluxes corrected for Galactic absorption.  If so, comparing
our absorbed fluxes with Moretti et al. (2003) compares two different flux
scales, and the counts will appear low.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
r = []
for o in OBSIDS:
    s = Table.read(f"{RES}/photometry/{o}/{o}__soft.flux", hdu=1)
    m = Table.read(f"{RES}/photometry/{o}/{o}__medium.flux", hdu=1)
    b = Table.read(f"{RES}/photometry/{o}/{o}__broad.flux", hdu=1)
    conf = np.asarray(b["COUNTS"], float) >= 1
    fa = (np.asarray(s["NET_MFLUX_APER"], float) + np.asarray(m["NET_MFLUX_APER"], float))[conf]
    fu = (np.asarray(s["NET_UMFLUX_APER"], float) + np.asarray(m["NET_UMFLUX_APER"], float))[conf]
    r.append(np.column_stack([fa, fu]))
r = np.vstack(r)
good = np.isfinite(r).all(axis=1) & (r > 0).all(axis=1)
ratio = r[good, 1]/r[good, 0]
print(f"N = {int(good.sum())} sources with both flux flavours")
print(f"unabsorbed / absorbed 0.5-2 keV flux: median {np.median(ratio):.4f}  "
      f"(16-84 pct {np.percentile(ratio,16):.4f} - {np.percentile(ratio,84):.4f})")
print(f"  -> de-absorbing raises the flux scale by {100*(np.median(ratio)-1):.1f}%")
for a in (1.82, 0.60):
    print(f"  at a cumulative-count slope of {a:.2f}, that alone changes N(>S) by "
          f"x{np.median(ratio)**a:.2f}")

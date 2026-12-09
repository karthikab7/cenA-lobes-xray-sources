#!/usr/bin/env python3
"""Robustness: repeat the empirical comparison only where the broad-band R90 < 15"
(the Gaussian-PSF injection is least reliable far off-axis).  Area fraction from the
uniformly placed injections; observed sources selected with the same R90 cut, read
from the same psfmaps at the catalogue positions."""
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import minimize
RE = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
R, FLUXCAL, S_REF, AREA, RCUT = 1.1979, 0.961, 4.676e-15, 0.5104, 15.0
N0, A1, A2, S0 = 6150.0, 1.82, 0.60, 1.48e-14
t = Table.read("injection/all_injections.fits")
inner = np.asarray(t["R90b_arcsec"]) < RCUT
Sc = np.asarray(t["S"])*R
sel = np.asarray(t["recovered"], bool) & np.asarray(t["good"], bool) & (np.asarray(t["S_meas"])*R*FLUXCAL > S_REF)
nll = lambda p, x, y: -np.sum(y*np.log(np.clip(p[2]/(1+np.exp(-(x-p[0])/p[1])), 1e-9, 1-1e-9)) +
                             (1-y)*np.log(np.clip(1-p[2]/(1+np.exp(-(x-p[0])/p[1])), 1e-9, 1)))
x = np.log10(Sc[inner]); y = sel[inner].astype(float)
f = minimize(nll, [-14.2, 0.12, 0.95], args=(x, y), bounds=[(-15.5, -13), (0.02, 1), (0.5, 1)]).x
Sg = np.logspace(-15.8, -12, 2000); NM = N0*(2e-15)**A1/(Sg**A1 + S0**(A1-A2)*Sg**A2); nS = -np.gradient(NM, Sg)
area_in = AREA*inner.mean()
Nexp = area_in*np.trapezoid(nS*f[2]/(1+np.exp(-(np.log10(Sg)-f[0])/f[1])), Sg)
print(f"inner area (R90<{RCUT}\"): {inner.mean():.2f} of footprint = {area_in:.3f} deg2; plateau {f[2]:.3f}, centre {10**f[0]:.2e}")
cat = Table.read("/home/hashirama/research/paper1_cenA/submission_2026-10-09/arxiv/source/anc/cena_catalog.fits")
F2O = {"S1": 15199, "S2": 15200, "N1": 15201, "N2": 15202, "N3": 15203}
s = lambda k: np.array([str(x).strip() for x in cat[k]])
r90 = np.full(len(cat), np.nan)
for fld, o in F2O.items():
    h = fits.getheader(f"{RE}/sources/{o}/{o}_broad_thresh.psfmap"); p = np.nan_to_num(fits.getdata(f"{RE}/sources/{o}/{o}_broad_thresh.psfmap"))
    from astropy.wcs import WCS
    w = WCS(h)
    m = s("Field") == fld
    px, py = w.world_to_pixel_values(np.asarray(cat["RAdeg"])[m], np.asarray(cat["DEdeg"])[m])
    r90[m] = p[np.round(py).astype(int), np.round(px).astype(int)]
good = (s("Good") == "Y") & (np.asarray(cat["Fsoft"], float)*R > S_REF)
star = s("Class") == "star"
gaia_extra = np.isin(np.asarray(cat["ID"]), [156, 159, 30])
ins = good & (r90 < RCUT)
nst, nst2 = (ins & star).sum(), (ins & (star | gaia_extra)).sum()
print(f"observed above S_ref with R90<{RCUT}\": {ins.sum()} ({nst} stars; {nst2} incl. the 3 extra Gaia stars)")
for lab, ns_ in (("published classes", nst), ("+3 Gaia stars", nst2)):
    nagn = ins.sum()-ns_
    z = (nagn-Nexp)/np.sqrt(Nexp+(0.16*Nexp)**2)
    print(f"  {lab}: N_AGN={nagn} vs N_exp={Nexp:.1f} -> ratio {nagn/Nexp:.2f}, z={z:+.2f}")

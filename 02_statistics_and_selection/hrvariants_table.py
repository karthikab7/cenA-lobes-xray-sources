#!/usr/bin/env python3
"""Numbers for Appendix A / Table A.1 of the re-analysis: median HR, per-source
shifts relative to the fixed-background estimator (P0), and the census in the
response-folded bins (HR0=-0.284, HR22=+0.222) for each estimator variant."""
import numpy as np
from astropy.table import Table
P = Table.read("pk14_hr.fits")
_z = np.load("hr_bins.npz"); E0, E22 = float(_z["HR_unabs"]), float(_z["HR_22"])
q = np.array([str(x).strip() for x in P["QUALITY"]]); good = q == "good"
lab = {"P0": "Fixed bkg.", "P1": "Adopted", "P2": "gamma=0", "P3": "Flat priors", "P4": "PSF-corr. frame"}
h0 = np.asarray(P["HR_P0"], float)
cen = {}
for k, n in lab.items():
    h = np.asarray(P[f"HR_{k}"], float); d = np.abs(h - h0)
    c = ((h < E0).sum(), ((h >= E0) & (h < E22)).sum(), (h >= E22).sum()); cen[k] = c
    print(f"{n:16s} med HR {np.median(h):+.3f}  med|dHR| {np.median(d):.4f}  max|dHR| {d.max():.3f}  "
          f"none/mild/abs {c[0]}/{c[1]}/{c[2]}  unabs frac {100*c[0]/len(h):.1f}%")
h1 = np.asarray(P["HR_P1"], float)
mv = ((h0 < E0) != (h1 < E0)).sum(); ma = ((h0 >= E22) != (h1 >= E22)).sum()
print(f"P0->P1: {mv} cross the unabsorbed edge, {ma} cross the 1e22 edge")
lo, hi = np.asarray(P["HPDLO_P1"], float), np.asarray(P["HPDHI_P1"], float)
cross = ((lo < E0) & (hi > E0)) | ((lo < E22) & (hi > E22))
print(f"68% HPD interval crosses a response-folded edge: {100*cross.mean():.0f}% ({cross.sum()}/{len(h1)})")
g = h1[good]
print(f"good only: none/mild/abs {(g<E0).sum()}/{((g>=E0)&(g<E22)).sum()}/{(g>=E22).sum()} of {len(g)}  median {np.median(g):+.3f}")
d = np.abs(h1 - h0); ok = np.isfinite(d)
print(f"shift P0->P1 max for good: {d[good].max():.3f}; for marginal: {d[~good].max():.3f}")

"""Appendix A.1 check: bin-to-bin flows between the adopted HR (P1) and the PSF-corrected
frame (P4), using the 11-06 mixture run and the response-folded bin edges."""
import numpy as np
from astropy.table import Table
P = Table.read("../review_fixes_2026-11-06/out/pk14_hr_mixture.fits")
b = np.load("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/hr_bins.npz")
H0, H22 = float(b["HR_unabs"]), float(b["HR_22"])
def binof(h): return np.where(h < H0, 0, np.where(h < H22, 1, 2))
a, p = binof(np.asarray(P["HR_P1"])), binof(np.asarray(P["HR_P4"]))
print("edges", H0, H22)
print("census P1", np.bincount(a, minlength=3), "P4", np.bincount(p, minlength=3))
M = np.zeros((3, 3), int)
for i, j in zip(a, p): M[i, j] += 1
print("flow matrix rows=adopted cols=PSF-corr (none/mild/abs)\n", M)
print("out of unabsorbed:", M[0, 1:].sum(), " into unabsorbed:", M[1:, 0].sum())
print("out of absorbed:", M[2, :2].sum(), " into absorbed:", M[:2, 2].sum())

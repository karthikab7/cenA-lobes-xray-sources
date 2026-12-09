"""Resolved soft-CXB fraction above S_ref, with and without foreground stars (as-reviewed catalogue).
Reproduces stable_review_2026-09-20/work/final2.out line 38 (4.35e-12, 58%, all 83 sources) first."""
import numpy as np
from astropy.table import Table
W = "/home/hashirama/research/paper1_cenA/stable_review_2026-09-20/work"
d = np.load(f"{W}/final_common_scale.npz")
t = Table.read("/home/hashirama/research/paper1_cenA/referee_revision_2026-10-29/manuscript/anc/cena_catalog.fits")
s = lambda c: np.array([(x.decode() if isinstance(x, bytes) else str(x)).strip() for x in t[c]])
R = float(d["R"]); Sref = float(d["S_ref"]); area = float(d["area"]); CXB = 7.5e-12   # Moretti 2003 0.5-2 keV (paper value)
print(f"R={R:.3f} S_ref(common)={Sref:.3e} area={area:.3f} deg2; saved res_flux={float(d['res_flux']):.3e}")
F = np.asarray(t["Fsoft"], float) * R
a = (s("Good") == "Y") & (F > Sref)
star = s("Class") == "star"
print(f"N above S_ref: {a.sum()}  (stars {np.sum(a & star)})")
for lab, m in [("all", a), ("AGN only (stars removed)", a & ~star)]:
    f = F[m].sum() / area
    print(f"{lab:26s}: {f:.2e} erg/cm2/s/deg2 = {100*f/CXB:.0f}% of CXB")
print("sum of saved S array check:", d["S"].sum() / area)

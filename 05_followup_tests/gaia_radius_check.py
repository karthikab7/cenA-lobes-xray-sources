#!/usr/bin/env python3
"""Gaia matches missed by the fixed 1.5" radius: match within max(1.5", 3*ePos)
(ePos = wavdetect 1-sigma position error) and list new matches, their G, HR, class,
and whether they are in the matched sample (Good, Fsoft*1.198 > S_ref), with the
expected number of chance alignments for the enlarged radii."""
import numpy as np
from astropy.table import Table
CAT = "/home/hashirama/research/paper1_cenA/submission_2026-10-09/arxiv/source/anc/cena_catalog.fits"
AST = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/astrometry"
F2O = {"S1": 15199, "S2": 15200, "N1": 15201, "N2": 15202, "N3": 15203}
SREF, R = 4.676e-15, 1.1979
c = Table.read(CAT); s = lambda k: np.array([str(x).strip() for x in c[k]])
fld = s("Field"); new = []; nchance = 0.0
for f, o in F2O.items():
    g = Table.read(f"{AST}/gaia_{o}.fits"); gr, gd, gm = (np.asarray(g[k], float) for k in ("RA", "DEC", "G_MAG"))
    rho = len(g) / (np.pi * 0.4**2) if True else 0      # cones of 0.4 deg radius (as for WISE)
    for i in np.where(fld == f)[0]:
        rad = max(1.5, 3 * float(c["ePos"][i]))
        d = np.hypot((gr - c["RAdeg"][i]) * np.cos(np.radians(c["DEdeg"][i])), gd - c["DEdeg"][i]) * 3600
        k = int(np.argmin(d))
        nchance += rho * np.pi * ((rad / 3600) ** 2 - (1.5 / 3600) ** 2)
        if s("Gaia")[i] != "Y" and d[k] < rad:
            insel = s("Good")[i] == "Y" and np.isfinite(c["Fsoft"][i]) and c["Fsoft"][i] * R > SREF
            new.append((int(c["ID"][i]), f, round(float(d[k]), 2), round(rad, 2), round(float(gm[k]), 2),
                        round(float(c["HR"][i]), 2), s("Class")[i], s("Qual")[i], bool(insel)))
t = Table(rows=new, names=("ID", "field", "sep", "radius", "G", "HR", "class", "qual", "in_matched_sample")) if new else Table()
print(t); print(f"expected chance alignments in the added annuli: {nchance:.2f}")
if new: t.write("gaia_radius/new_gaia_matches.csv", format="ascii.csv", overwrite=True)

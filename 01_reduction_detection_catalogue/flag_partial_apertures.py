#!/usr/bin/env python3
"""Add the broad-band PSF fraction enclosed by each srcflux aperture (PSFfrac) to
the released catalogue and null Fabs/Funabs/logLX/Fsoft/e_Fsoft wherever it is
below 0.5: such a flux is an extrapolation from a split aperture (two detections
whose apertures overlap), not a measurement. Run after finalize_anc_catalog.py."""
import os
import numpy as np
from astropy.io import ascii
from astropy.table import Table, MaskedColumn, vstack

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANC = f"{R}/paper/anc"
t = Table.read(f"{ANC}/cena_catalog.fits")
ph = vstack([Table.read(f"{R}/cenA/photometry/{o}/{o}__broad.flux")
             for o in (15199, 15200, 15201, 15202, 15203)])
pf = np.full(len(t), np.nan)
for i, r in enumerate(t):
    d = np.hypot((ph["RA"] - r["RAdeg"]) * np.cos(np.radians(r["DEdeg"])), ph["Dec"] - r["DEdeg"]) * 3600
    k = int(np.argmin(d)); assert d[k] < 0.05, f"ID {r['ID']}: no photometry row"
    pf[i] = float(ph["PSFFRAC"][k])
t.add_column(np.round(pf, 3), name="PSFfrac", index=t.colnames.index("PSFsize") + 1)
t["PSFfrac"].description = ("Fraction of the broad-band PSF enclosed by the photometric "
                            "aperture; fluxes and L_X are null where < 0.5")
bad = pf < 0.5
for c in ("Fabs", "Funabs", "logLX", "Fsoft", "e_Fsoft"):
    a = np.asarray(t[c], float); a[bad] = np.nan; t[c] = a
t.write(f"{ANC}/cena_catalog.fits", overwrite=True)
r2 = t.copy()
for c in r2.colnames:
    if np.asarray(r2[c]).dtype.kind == "f":
        r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
hdr = open(f"{ANC}/cena_catalog.mrt").read().split("====", 1)[0]
ascii.write(r2, f"{ANC}/cena_catalog.mrt", format="mrt", overwrite=True)
txt = open(f"{ANC}/cena_catalog.mrt").read()
txt = hdr + "====" + txt.split("====", 1)[1]
open(f"{ANC}/cena_catalog.mrt", "w").write(txt)
print(f"PSFfrac added; fluxes nulled for {bad.sum()} source(s): IDs {list(np.asarray(t['ID'])[bad])}")

# keep the printed stub consistent with the nulled L_X
STUB = f"{R}/paper/tab_catalog_stub.tex"
if os.path.exists(STUB):
    lines = open(STUB).read().split("\n")
    for i, l in enumerate(lines):
        p = l.split(" & ")
        if len(p) == 10 and p[0].strip().isdigit() and int(p[0]) in set(np.asarray(t["ID"])[bad].tolist()):
            p[7] = "---"; lines[i] = " & ".join(p)
    open(STUB, "w").write("\n".join(lines))

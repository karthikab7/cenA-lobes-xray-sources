"""Propagate the adopted PK14 posterior into the released ancillary catalogue.

Replaces HR / e_HR with the background-marginalised values and adds the 68% HPD
bounds and the aperture intensity used as the Fig. 2 abscissa.  Matching is by
sky position (the released table is ordered by field/ID, the posterior table in
internal catalogue order), and the pre-existing HR column is verified against
the internal table first so a mis-match cannot pass silently.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.coordinates import SkyCoord
from astropy.io import ascii
import astropy.units as u

ANC = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/paper/anc"
P = Table.read("pk14_hr.fits")
rel = Table.read(f"{ANC}/cena_catalog.fits")

sc = lambda ra, de: SkyCoord(np.asarray(ra, float)*u.deg, np.asarray(de, float)*u.deg)
idx, sep, _ = sc(rel["RAdeg"], rel["DEdeg"]).match_to_catalog_sky(sc(P["RA"], P["DEC"]))
idx = np.asarray(idx)
assert len(set(idx.tolist())) == len(rel), "position match is not one-to-one"
print(f"matched {len(rel)} rows, max separation {sep.arcsec.max():.4f}\"")

# sanity: the released HR must be the one the posterior table carries as published
# 2026-10-08 re-analysis: the catalogue (analysis_cenA.py pass 2) already
# carries the adopted P1 posterior median, so compare against HR_P1.
d = np.abs(np.asarray(rel["HR"], float) - np.asarray(P["HR_P1"], float)[idx])
print(f"released HR vs internal published HR: max |d| = {np.nanmax(d):.2e} "
      f"(the released column is rounded to 3 decimals, so <=5e-4 is expected)")
assert np.nanmax(d) <= 5.01e-4, "released HR does not match the internal column"

hr = np.asarray(P["HR_P1"], float)[idx]
et = 0.5*(np.asarray(P["HI_P1"], float) - np.asarray(P["LO_P1"], float))[idx]
lo = np.asarray(P["HPDLO_P1"], float)[idx]
hi = np.asarray(P["HPDHI_P1"], float)[idx]
lam = np.asarray(P["LAM_P1"], float)[idx]

print(f"HR: median {np.median(np.asarray(rel['HR'],float)):+.4f} -> {np.median(hr):+.4f}")
rel["HR"] = np.round(hr, 3)
rel["e_HR"] = np.round(et, 3)
# insert the new columns straight after e_HR so the byte order stays readable
pos = rel.colnames.index("e_HR") + 1
rel.add_column(np.round(lo, 3), name="HRlo", index=pos)
rel.add_column(np.round(hi, 3), name="HRhi", index=pos + 1)
rel.add_column(np.round(lam, 2), name="Lam", index=pos + 2)
rel["Lam"].unit = "ct"

rel.write(f"{ANC}/cena_catalog.fits", overwrite=True)
r2 = rel.copy()
for c in r2.colnames:
    if np.asarray(r2[c]).dtype.kind == "f":
        r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
ascii.write(r2, f"{ANC}/cena_catalog.mrt", format="mrt", overwrite=True)
print(f"wrote {len(rel.colnames)}-col catalogue to {ANC}")

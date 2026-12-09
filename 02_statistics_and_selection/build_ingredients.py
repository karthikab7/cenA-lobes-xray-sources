"""Assemble the PK14 photometry ingredients in CATALOGUE ROW ORDER.

Lesson from 2026-09-17: work/behr_audit.fits is in photometry-loop order, not
catalogue order, so anything joined to the released catalogue row-by-row is
scrambled.  Here we cross-match on (OBSID, RA, Dec) and assert agreement of
the gross counts before using a row.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table

PHOT = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/photometry"
CAT = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_catalog_paper.fits"
BANDS = ["soft", "medium", "hard"]

cat = Table.read(CAT)
cols = {}
for k in ["C", "B", "Om_s", "Om_b", "f", "g"]:
    for bnd in BANDS:
        cols[f"{k}_{bnd}"] = np.full(len(cat), np.nan)
sep_arc = np.full(len(cat), np.nan)

for o in np.unique(cat["OBSID"]):
    tb = {b: Table.read(f"{PHOT}/{o}/{o}__{b}.flux", hdu=1) for b in BANDS}
    br = Table.read(f"{PHOT}/{o}/{o}__broad.flux", hdu=1)
    keep = np.where(np.asarray(br["COUNTS"]) >= 1)[0]          # photometric confirmation
    ra_p = np.asarray(br["RA"], float)[keep]
    dec_p = np.asarray(br["Dec"], float)[keep]
    rows = np.where(cat["OBSID"] == o)[0]
    used = set()
    for ir in rows:
        ra, dec = float(cat["RA"][ir]), float(cat["DEC"][ir])
        d = np.hypot((ra_p - ra) * np.cos(np.radians(dec)), dec_p - dec) * 3600.0
        k = int(np.argmin(d))
        assert k not in used, f"obsid {o}: photometry row {k} claimed twice"
        used.add(k)
        sep_arc[ir] = d[k]
        i = keep[k]
        for b in BANDS:
            t = tb[b]
            cols[f"C_{b}"][ir] = float(t["COUNTS"][i])
            cols[f"B_{b}"][ir] = float(t["BG_COUNTS"][i])
            cols[f"Om_s_{b}"][ir] = float(t["AREA"][i])
            cols[f"Om_b_{b}"][ir] = float(t["BG_AREA"][i])
            cols[f"f_{b}"][ir] = float(t["PSFFRAC"][i])
            cols[f"g_{b}"][ir] = float(t["BG_PSFFRAC"][i])

print(f"matched {np.isfinite(sep_arc).sum()}/{len(cat)} rows; "
      f"max separation {np.nanmax(sep_arc):.4f}\"")
# hard assertion: the gross counts recorded in the catalogue must agree
for b in BANDS:
    a = np.asarray(cat[f"GROSS_{b}"], float)
    d = np.abs(a - cols[f"C_{b}"])
    print(f"  GROSS_{b}: max |catalogue - photometry| = {np.nanmax(d):.3f} "
          f"({int((d > 0.5).sum())} rows disagree)")
    assert np.nanmax(d) < 0.5, f"gross counts mismatch in {b} -> ordering is wrong"

out = Table()
out["ROW"] = np.arange(len(cat))
for k in ["FIELD", "OBSID", "RA", "DEC", "HR", "HR_ERR", "QUALITY", "NET_broad", "GROSS_broad"]:
    out[k] = cat[k]
out["SEP_ARCSEC"] = sep_arc
for k, v in cols.items():
    out[k] = v
out.write("pk14_ingredients.fits", overwrite=True)
print("wrote pk14_ingredients.fits")
print("PSF fraction ranges:")
for b in BANDS:
    print(f"  f_{b}: {np.nanmin(out[f'f_{b}']):.4f} - {np.nanmax(out[f'f_{b}']):.4f}  "
          f"(median {np.nanmedian(out[f'f_{b}']):.3f});  "
          f"g_{b} median {np.nanmedian(out[f'g_{b}']):.4f}, max {np.nanmax(out[f'g_{b}']):.4f}")
print(f"rows with f_soft < 0.5: {int((out['f_soft'] < 0.5).sum())}")
print("area ratio Om_b/Om_s: median %.1f, range %.1f-%.1f" % (
    np.nanmedian(out['Om_b_soft']/out['Om_s_soft']),
    np.nanmin(out['Om_b_soft']/out['Om_s_soft']), np.nanmax(out['Om_b_soft']/out['Om_s_soft'])))

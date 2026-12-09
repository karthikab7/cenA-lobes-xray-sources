"""v4 catalogue: the v3 catalogue (manuscript_v3_2026-10-09/anc) with HR, e_HR, HRlo, HRhi and Lam
replaced by the exact-mixture posterior (out/pk14_hr_mixture.fits, variant P1). Nothing else changes.
Writes anc/cena_catalog.{fits,mrt} and out/tab_catalog_stub.tex (HR column of the excerpt)."""
import re, numpy as np
from astropy.table import Table, MaskedColumn
from astropy.io import ascii
from astropy.coordinates import SkyCoord
V3 = "/home/hashirama/research/paper1_cenA/manuscript_v3_2026-10-09/anc"
MS = "/home/hashirama/research/paper1_cenA/referee_revision_v3_2026-10-29/manuscript"
t = Table.read(f"{V3}/cena_catalog.fits"); P = Table.read("out/pk14_hr_mixture.fits")
a = SkyCoord(P["RA"], P["DEC"], unit="deg"); b = SkyCoord(np.asarray(t["RAdeg"]), np.asarray(t["DEdeg"]), unit="deg")
idx, d, _ = b.match_to_catalog_sky(a); assert d.arcsec.max() < 0.01 and len(set(idx)) == len(t)
old = np.asarray(t["HR"], float).copy()
t["HR"] = np.round(np.asarray(P["HR_P1"])[idx], 3)
t["e_HR"] = np.round(0.5*(np.asarray(P["HI_P1"]) - np.asarray(P["LO_P1"]))[idx], 3)
t["HRlo"] = np.round(np.asarray(P["HPDLO_P1"])[idx], 3); t["HRhi"] = np.round(np.asarray(P["HPDHI_P1"])[idx], 3)
t["Lam"] = np.round(np.asarray(P["LAM_P1"])[idx], 2)
dh = np.asarray(t["HR"]) - old
print(f"HR median {np.median(old):+.4f} -> {np.median(t['HR']):+.4f}; |dHR| median {np.median(np.abs(dh)):.3f}, max {np.abs(dh).max():.3f}")
t.meta["COMMENT"] = ["v4 2026-11-06: HR/e_HR/HRlo/HRhi/Lam from the exact finite-mixture posterior"]
t.write("anc/cena_catalog.fits", overwrite=True)
r2 = t.copy()
for c in r2.colnames:
    if np.asarray(r2[c]).dtype.kind == "f":
        r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
hdr = open(f"{V3}/cena_catalog.mrt").read().split("====", 1)[0]
ascii.write(r2, "anc/cena_catalog.mrt", format="mrt", overwrite=True)
txt = open("anc/cena_catalog.mrt").read()
open("anc/cena_catalog.mrt", "w").write(hdr + "====" + txt.split("====", 1)[1])
# stub: rewrite the HR column of the excerpt rows from the new catalogue
stub = open(f"{MS}/tab_catalog_stub.tex").read().split("\n"); hr = dict(zip(np.asarray(t["ID"]), np.asarray(t["HR"])))
for i, l in enumerate(stub):
    m = re.match(r"^(\d+) & CXOU", l)
    if m:
        c = l.split(" & "); c[6] = f"{hr[int(m.group(1))]:.2f}"; stub[i] = " & ".join(c)
open("out/tab_catalog_stub.tex", "w").write("\n".join(stub))
for i in (189, 149, 158, 134, 5, 90, 123):
    r = t[t["ID"] == i][0]; print(f"  ID{i}: HR {old[np.where(np.asarray(t['ID'])==i)[0][0]]:+.2f} -> {r['HR']:+.2f}")

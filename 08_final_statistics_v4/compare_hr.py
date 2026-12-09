import numpy as np
from astropy.table import Table
o = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/pk14_hr.fits")
n = Table.read("out/pk14_hr_mixture.fits")
cat = Table.read("/home/hashirama/research/paper1_cenA/manuscript_v3_2026-10-09/anc/cena_catalog.fits")
print("catalogue HR == old HR_P1 (max diff):", np.nanmax(np.abs(np.asarray(cat["HR"], float) - np.round(np.asarray(o["HR_P1"]), 2))))
E0, E22 = -0.284, 0.222
q = np.array([str(x).strip() for x in o["QUALITY"]]); good = q == "good"
def census(h, m=slice(None)):
    h = h[m]; return (h < E0).sum(), ((h >= E0) & (h < E22)).sum(), (h >= E22).sum()
for v in ("P0", "P1", "P2", "P3", "P4"):
    ho, hn = np.asarray(o[f"HR_{v}"]), np.asarray(n[f"HR_{v}"])
    d = hn - ho
    print(f"{v}: median HR old {np.median(ho):+.3f} new {np.median(hn):+.3f} | per-source |dHR| median {np.median(np.abs(d)):.3f} max {np.abs(d).max():.3f} | census old {census(ho)} new {census(hn)} | good new {census(hn, good)}")
P0 = np.asarray(n["HR_P0"])
for v in ("P1", "P2", "P3", "P4"):
    d = np.abs(np.asarray(n[f"HR_{v}"]) - P0); print(f"  vs P0 (new): {v} med|dHR| {np.median(d):.3f} max {d.max():.2f}")
hw_o = 0.5*(np.asarray(o["HPDHI_P1"]) - np.asarray(o["HPDLO_P1"])); hw_n = 0.5*(np.asarray(n["HPDHI_P1"]) - np.asarray(n["HPDLO_P1"]))
print("HPD half-width median good/marg old", np.median(hw_o[good]).round(3), np.median(hw_o[~good]).round(3), "new", np.median(hw_n[good]).round(3), np.median(hw_n[~good]).round(3))
et = 0.5*(np.asarray(n["HI_P1"]) - np.asarray(n["LO_P1"])); print("HPD narrower than equal-tail for", (hw_n <= et).sum(), "of", len(n))
mo = np.abs(np.asarray(n["MODE_P1"]) - np.asarray(n["HR_P1"])) > 0.1
print("mode differs >0.1: marginal %.0f%%  good %.0f%%" % (100*mo[~good].mean(), 100*mo[good].mean()))
cross = lambda lo, hi: ((lo < E0) & (hi > E0)) | ((lo < E22) & (hi > E22))
print("HPD crosses an edge: old %.0f%% new %.0f%%" % (100*cross(o["HPDLO_P1"], o["HPDHI_P1"]).mean(), 100*cross(n["HPDLO_P1"], n["HPDHI_P1"]).mean()))
lam_o, lam_n = np.asarray(o["LAM_P1"]), np.asarray(n["LAM_P1"]); nb = np.asarray(o["NET_broad"], float)
print("LAM/NET_broad median old %.3f new %.3f" % (np.median(lam_o/nb), np.median(lam_n/nb)))
big = np.argsort(-np.abs(np.asarray(n["HR_P1"]) - np.asarray(o["HR_P1"])))[:8]
for i in big: print("   row", i, q[i], "HR old %.3f new %.3f" % (o["HR_P1"][i], n["HR_P1"][i]))

#!/usr/bin/env python3
"""
V3 verification: Gaia DR3 and AllWISE cross-match robustness for the Cen A
lobe-field X-ray catalogue.

 (1) Gaia DR3 counterparts (1.5") : reproduce the match count, compute the
     chance-alignment expectation from the LOCAL Gaia surface density of the same
     G<19 / aen<1.0 catalogue used for matching, and pull parallax + proper motion
     for the two bright G~10 foreground-star candidates (src01, src02) via a live
     Gaia TAP query (reported honestly if the network is down).
 (2) AllWISE (3") : reproduce the match count, verify the Stern (2012) W1-W2>=0.8
     AGN colour cut, and recompute the expected spurious-match fraction from the
     local AllWISE surface density.

All densities/counts are recomputed here from the on-disk cone catalogues
(gaia_<obsid>.fits, wise_<obsid>.fits) so the numbers are reproducible offline;
only the src01/02 astrometry uses the network.

  ~/miniconda3/envs/henv/bin/python scripts/verify_gaia_wise.py
"""
import os
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08"
CAT = Table.read(f"{RES}/cenA/catalog/cenA_catalog_paper.fits")
ASTRO = f"{RES}/cenA/astrometry"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELD = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
GAIA_R = 1.5           # arcsec Gaia match radius
WISE_R = 3.0           # arcsec AllWISE match radius
CONE_R = 0.4           # deg cone radius used by the query scripts
W1W2_AGN = 0.8         # Stern et al. (2012) AGN colour cut (Vega)


def fld_col(c):
    return np.array([x.decode().strip() if isinstance(x, (bytes, bytearray))
                     else str(x).strip() for x in c])


fld = fld_col(CAT["FIELD"])
ra = np.asarray(CAT["RA"], float)
dec = np.asarray(CAT["DEC"], float)

# ── Gaia chance alignment ───────────────────────────────────────────────────
print("=" * 74)
print("V3.1  GAIA DR3 CROSS-MATCH  (r = 1.5 arcsec)")
print("=" * 74)
print(f"{'Fld':4s}{'Nx':>4s}{'N_gaia':>8s}{'rho[/deg2]':>12s}{'matches':>9s}{'exp_false':>11s}")
tot_hit = tot_false = 0
cone_area = np.pi * CONE_R**2
for o in OBSIDS:
    g = Table.read(f"{ASTRO}/gaia_{o}.fits")
    gc = SkyCoord(np.asarray(g["RA"], float) * u.deg, np.asarray(g["DEC"], float) * u.deg)
    rho = len(g) / cone_area                                   # deg^-2
    m = fld == FIELD[o]
    xc = SkyCoord(ra[m] * u.deg, dec[m] * u.deg)
    idx, sep, _ = xc.match_to_catalog_sky(gc)
    hit = sep.to(u.arcsec).value < GAIA_R
    nfalse = m.sum() * rho * np.pi * (GAIA_R / 3600.0)**2
    tot_hit += int(hit.sum()); tot_false += nfalse
    print(f"{FIELD[o]:4s}{int(m.sum()):>4d}{len(g):>8d}{rho:>12.0f}{int(hit.sum()):>9d}{nfalse:>11.3f}")
print("-" * 74)
print(f"TOTAL Gaia matches = {tot_hit};  expected chance alignments = {tot_false:.2f} "
      f"({100 * tot_false / max(tot_hit, 1):.1f}% of matches)")
# global density cross-check
allg = np.sum([len(Table.read(f'{ASTRO}/gaia_{o}.fits')) for o in OBSIDS])
rho_mean = allg / (len(OBSIDS) * cone_area)
p_single = rho_mean * np.pi * (GAIA_R / 3600.0)**2
print(f"Mean Gaia density = {rho_mean:.0f} deg^-2; P(chance within 1.5\") per source "
      f"= {p_single:.4f} ({p_single*100:.2f}%)")
print(f"Match radius justification: Chandra on-axis absolute astrometry ~0.4-0.6\"; "
      f"raw WCS agrees with Gaia to 0.09-0.37\" in the 3 well-matched fields "
      f"(ANALYSIS_NOTES sec 4). 1.5\" covers on- + moderate off-axis PSF centroiding "
      f"while keeping chance alignments low (P~{p_single*100:.1f}% per source).")

# ── src01 / src02 : live Gaia parallax + proper motion ──────────────────────
print("\n" + "-" * 74)
print("src01/src02 Gaia DR3 astrometry (live TAP query)")
print("-" * 74)
STARS = {"src01": (200.518375, -45.056446), "src02": (200.934771, -45.198081)}
try:
    from astroquery.gaia import Gaia
    for name, (sra, sdec) in STARS.items():
        q = (f"SELECT TOP 3 source_id, ra, dec, phot_g_mean_mag, parallax, "
             f"parallax_error, pmra, pmdec, "
             f"DISTANCE(POINT(ra,dec), POINT({sra},{sdec})) AS d "
             f"FROM gaiadr3.gaia_source "
             f"WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE(POINT({sra},{sdec}), 0.0011)) "
             f"ORDER BY d ASC")
        r = Gaia.launch_job(q).get_results()
        if len(r) == 0:
            print(f"{name}: no Gaia source within 4\" -- unexpected, check position")
            continue
        row = r[0]
        sep = row["d"] * 3600.0
        plx = float(row["parallax"]); eplx = float(row["parallax_error"])
        pm = float(np.hypot(row["pmra"], row["pmdec"]))
        dist_pc = 1000.0 / plx if plx > 0 else np.nan
        print(f"{name}: G={float(row['phot_g_mean_mag']):.2f}  sep={sep:.2f}\"  "
              f"parallax={plx:.3f}+/-{eplx:.3f} mas ({plx/eplx:.0f}sigma)  "
              f"d={dist_pc:.0f} pc  |PM|={pm:.1f} mas/yr")
except Exception as e:
    print(f"LIVE GAIA QUERY FAILED ({type(e).__name__}: {e}) -- parallax/PM NOT verified.")

# ── AllWISE chance alignment + Stern cut ────────────────────────────────────
print("\n" + "=" * 74)
print(f"V3.2  ALLWISE CROSS-MATCH  (r = 3 arcsec);  Stern+2012 AGN cut W1-W2>={W1W2_AGN}")
print("=" * 74)
print(f"{'Fld':4s}{'Nx':>4s}{'N_wise':>8s}{'rho[/deg2]':>12s}{'matches':>9s}"
      f"{'exp_false':>11s}{'AGN':>5s}")
tot_hit = tot_false = tot_agn = 0
w1w2_all = []
for o in OBSIDS:
    w = Table.read(f"{ASTRO}/wise_{o}.fits")
    wc = SkyCoord(np.asarray(w["RAJ2000"], float) * u.deg,
                  np.asarray(w["DEJ2000"], float) * u.deg)
    rho = len(w) / cone_area
    m = fld == FIELD[o]
    xc = SkyCoord(ra[m] * u.deg, dec[m] * u.deg)
    idx, sep, _ = xc.match_to_catalog_sky(wc)
    hit = sep.to(u.arcsec).value < WISE_R
    nfalse = m.sum() * rho * np.pi * (WISE_R / 3600.0)**2
    w1 = np.asarray(w["W1mag"], float)[idx][hit]
    w2 = np.asarray(w["W2mag"], float)[idx][hit]
    col = w1 - w2
    w1w2_all.append(col)
    nagn = int(np.nansum(col >= W1W2_AGN))
    tot_hit += int(hit.sum()); tot_false += nfalse; tot_agn += nagn
    print(f"{FIELD[o]:4s}{int(m.sum()):>4d}{len(w):>8d}{rho:>12.0f}{int(hit.sum()):>9d}"
          f"{nfalse:>11.2f}{nagn:>5d}")
w1w2_all = np.concatenate(w1w2_all)
print("-" * 74)
print(f"TOTAL WISE matches = {tot_hit};  expected spurious = {tot_false:.1f} "
      f"({100 * tot_false / max(tot_hit, 1):.1f}% false-match rate)")
print(f"AGN-like (W1-W2 >= {W1W2_AGN}): {tot_agn}  "
      f"(expected spurious among matches ~{tot_false:.1f})")
# Poisson probability that the 29 AGN-cut sources are all chance: n/a, but report
print(f"Stern+2012 threshold used = {W1W2_AGN} mag (Vega); this is the canonical "
      f"simple one-colour AGN selection (Stern et al. 2012, ApJ 753, 30).")
print("\nDone.")

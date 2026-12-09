#!/usr/bin/env python3
"""
AllWISE mid-IR cross-match of the Cen A lobe-field X-ray sources, with an
explicit chance-alignment (false-match) calculation and a W1-W2 AGN/star
classification.

Per ObsID: query AllWISE (Vizier II/328/allwise) around the pointing, match the
vetted X-ray sources within MATCH_ARCSEC, and:
  * record W1, W2, separation;
  * classify W1-W2 >= 0.8 (Vega) as AGN-like (Stern et al. 2012 wedge);
  * estimate the expected number of spurious matches from the local AllWISE
    surface density: N_false = N_xray * rho_WISE * pi * r^2.

Run after: analysis_cenA.py (cena_catalog_paper.fits). Environment: henv.
Output: cenA/astrometry/wise_<obsid>.fits, cenA/catalog/cenA_wise_xmatch.csv,
printed summary + chance-alignment.
"""
import os
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier

RES   = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08"
ASTRO = f"{RES}/cenA/astrometry"; os.makedirs(ASTRO, exist_ok=True)
RED   = f"{RES}/cenA/reduced"
CAT   = Table.read(f"{RES}/cenA/catalog/cenA_catalog_paper.fits")
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199:"S1",15200:"S2",15201:"N1",15202:"N2",15203:"N3"}
OID_OF = {v:k for k,v in FIELDS.items()}
MATCH_ARCSEC = 3.0
RADIUS_DEG   = 0.4
W1W2_AGN     = 0.8     # Stern et al. (2012) simple AGN colour cut (Vega)

def col(c):
    return np.array([x.decode().strip() if isinstance(x,(bytes,bytearray)) else str(x).strip() for x in c])
fld = col(CAT["FIELD"])
ra  = np.asarray(CAT["RA"],float); dec = np.asarray(CAT["DEC"],float)

v = Vizier(columns=["RAJ2000","DEJ2000","W1mag","W2mag"], row_limit=-1)

wise_match = np.zeros(len(CAT), bool)
w1w2 = np.full(len(CAT), np.nan)
wsep = np.full(len(CAT), np.nan)
w2mag = np.full(len(CAT), np.nan)
tot_obs = tot_false = 0

print(f"AllWISE cross-match (r={MATCH_ARCSEC}\"), W1-W2>={W1W2_AGN} -> AGN-like\n")
print(f"{'Fld':4s}{'Nx':>4s}{'N_WISE':>8s}{'matches':>8s}{'expected_false':>15s}{'AGN':>5s}{'star/gal':>9s}")
for oid in OBSIDS:
    h = fits.getheader(f"{RED}/{oid}/repro/acisf{oid}_repro_evt2.fits", 1)
    center = SkyCoord(h["RA_PNT"], h["DEC_PNT"], unit="deg")
    # 2026-10-08 re-analysis: reuse the AllWISE cone already on disk (same
    # pointing, same radius) instead of re-querying VizieR.
    if os.path.exists(f"{ASTRO}/wise_{oid}.fits"):
        w = Table.read(f"{ASTRO}/wise_{oid}.fits")
    else:
        res = v.query_region(center, radius=RADIUS_DEG*u.deg, catalog="II/328/allwise")
        w = res[0]
        w.write(f"{ASTRO}/wise_{oid}.fits", overwrite=True)
    wc = SkyCoord(np.asarray(w["RAJ2000"],float)*u.deg, np.asarray(w["DEJ2000"],float)*u.deg)
    # local WISE surface density (deg^-2) within the queried cone
    rho = len(w) / (np.pi*RADIUS_DEG**2)
    m = fld == FIELDS[oid]; idxm = np.where(m)[0]
    xc = SkyCoord(ra[m]*u.deg, dec[m]*u.deg)
    idx, sep, _ = xc.match_to_catalog_sky(wc)
    hit = sep.to(u.arcsec).value < MATCH_ARCSEC
    nfalse = len(idxm) * rho * np.pi * (MATCH_ARCSEC/3600.0)**2
    sub = idxm[hit]
    wise_match[sub] = True
    w1 = np.asarray(w["W1mag"],float)[idx][hit]; w2 = np.asarray(w["W2mag"],float)[idx][hit]
    w1w2[sub] = w1 - w2
    w2mag[sub] = w2
    wsep[sub] = sep.to(u.arcsec).value[hit]
    agn = np.nansum((w1-w2) >= W1W2_AGN); other = int(hit.sum()) - agn
    tot_obs += int(hit.sum()); tot_false += nfalse
    print(f"{FIELDS[oid]:4s}{int(m.sum()):>4d}{len(w):>8d}{int(hit.sum()):>8d}{nfalse:>15.1f}{int(agn):>5d}{int(other):>9d}")

print(f"\nTOTAL matches = {tot_obs};  expected spurious = {tot_false:.1f} "
      f"({100*tot_false/max(tot_obs,1):.0f}% false-match rate)")
nagn = int(np.nansum(w1w2 >= W1W2_AGN))
print(f"AGN-like (W1-W2>={W1W2_AGN}): {nagn};  other (star/galaxy): {tot_obs-nagn}")

CAT["WISE_MATCH"] = wise_match
CAT["W1W2"] = w1w2
CAT["WISE_SEP"] = wsep
CAT["W2MAG"] = w2mag
out = f"{RES}/cenA/catalog/cenA_wise_xmatch.csv"
CAT["FIELD","RA","DEC","HR","QUALITY","GAIA_MATCH","WISE_MATCH","W1W2","WISE_SEP","W2MAG"].write(
    out, overwrite=True, format="ascii.csv")
print(f"\nWritten: {out}")

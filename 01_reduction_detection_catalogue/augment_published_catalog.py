#!/usr/bin/env python3
"""
Augment the released Cen A point-source catalogue with the columns needed to
reproduce the manuscript's population statistics: soft-band (0.5-2 keV) model
flux and its error, soft/hard net-count errors, broad/soft count rates, and the
'good' selection flag.

Inputs (read-only):
  paper1_cenA/_WORK_extracted/anc/cena_catalog.fits   base 21-col released catalogue
  cenA/catalog/cenA_catalog_paper.fits                internal science table (errors, rates, QUALITY)
  cenA/photometry/<obsid>/<obsid>__{soft,medium}.flux  srcflux model fluxes (0.5-2 keV = soft+medium)

Output (overwrites, in the working submission tree only):
  paper1_cenA/_WORK_extracted/anc/cena_catalog.{fits,mrt}   28-col catalogue

Matching is by sky position (released<->internal median sep 0.001"; flux files <0.6").
Run:  python3 -W ignore scripts/augment_published_catalog.py
"""
import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.coordinates import SkyCoord
from astropy.io import ascii
import astropy.units as u

WORK = "paper"   # 2026-10-08 re-analysis tree (run from its root)
F2O = {'S1': 15199, 'S2': 15200, 'N1': 15201, 'N2': 15202, 'N3': 15203}

def col(t, n): return np.asarray(t[n], float)
def sc(ra, de): return SkyCoord(np.asarray(ra, float)*u.deg, np.asarray(de, float)*u.deg)

def main():
    rel = Table.read(f"{WORK}/anc/cena_catalog.fits")
    intr = Table.read("cenA/catalog/cenA_catalog_paper.fits")
    idx, _, _ = sc(rel['RAdeg'], rel['DEdeg']).match_to_catalog_sky(sc(intr['RA'], intr['DEC']))
    idx = np.asarray(idx)
    Q = np.array([str(x).strip() for x in intr['QUALITY']])
    rel['e_NETs'] = np.round(col(intr, 'NETERR_soft')[idx], 1)
    rel['e_NETh'] = np.round(col(intr, 'NETERR_hard')[idx], 1)
    rel['RATEb'] = col(intr, 'RATE_broad')[idx]
    rel['RATEs'] = col(intr, 'RATE_soft')[idx]
    rel['Good'] = np.where(Q[idx] == 'good', 'Y', 'N')

    cache = {}
    for o in set(F2O.values()):
        s = Table.read(f"cenA/photometry/{o}/{o}__soft.flux")
        m = Table.read(f"cenA/photometry/{o}/{o}__medium.flux")
        fx = col(s, 'NET_MFLUX_APER') + col(m, 'NET_MFLUX_APER')
        ex = np.hypot(col(s, 'NET_MFLUX_APER_HI') - col(s, 'NET_MFLUX_APER'),
                      col(m, 'NET_MFLUX_APER_HI') - col(m, 'NET_MFLUX_APER'))
        cache[o] = (sc(s['RA'], s['Dec']), fx, ex)
    Fs = np.full(len(rel), np.nan); eFs = np.full(len(rel), np.nan)
    for i in range(len(rel)):
        scc, fx, ex = cache[F2O[str(rel['Field'][i]).strip()]]
        j, sp, _ = sc([rel['RAdeg'][i]], [rel['DEdeg'][i]]).match_to_catalog_sky(scc)
        if sp.arcsec[0] < 0.6:
            Fs[i] = fx[int(j[0])]; eFs[i] = ex[int(j[0])]
    rel['Fsoft'] = Fs; rel['e_Fsoft'] = eFs

    # positional error + PSF size from the merged wavdetect source list
    mg = Table.read("cenA/sources/cenA_srclist_merged.fits")
    mi, _, _ = sc(rel['RAdeg'], rel['DEdeg']).match_to_catalog_sky(sc(mg['RA'], mg['DEC']))
    mi = np.asarray(mi)
    dec = col(rel, 'DEdeg')
    ePos = np.hypot(col(mg, 'RA_ERR')[mi]*np.cos(np.radians(dec)), col(mg, 'DEC_ERR')[mi])*3600.0
    rel['ePos'] = np.round(ePos, 3)                 # 1-sigma positional uncertainty (arcsec)
    rel['PSFsize'] = np.round(col(mg, 'PSF_SIZE')[mi], 2)

    for c, un in [('e_NETs', 'ct'), ('e_NETh', 'ct'), ('RATEb', 'ct/s'),
                  ('RATEs', 'ct/s'), ('Fsoft', 'erg/cm2/s'), ('e_Fsoft', 'erg/cm2/s'),
                  ('ePos', 'arcsec'), ('PSFsize', 'arcsec')]:
        rel[c].unit = un
    rel.write(f"{WORK}/anc/cena_catalog.fits", overwrite=True)
    r2 = rel.copy()
    for c in r2.colnames:
        if np.asarray(r2[c]).dtype.kind == 'f':
            r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
    ascii.write(r2, f"{WORK}/anc/cena_catalog.mrt", format="mrt", overwrite=True)
    print(f"wrote {len(rel.colnames)}-col catalogue; soft-flux matched "
          f"{int(np.isfinite(Fs).sum())}/{len(rel)}")

if __name__ == "__main__":
    main()

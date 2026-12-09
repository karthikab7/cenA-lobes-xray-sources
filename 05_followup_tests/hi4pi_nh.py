#!/usr/bin/env python3
"""Galactic N_H (HI4PI, HEASoft refdata h1_nh_HI4PI.fits) at the five field
centres, at every catalogue source, and at the Cen A nucleus."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
F = "/home/hashirama/miniconda3/envs/henv/heasoft/refdata/h1_nh_HI4PI.fits"
h = fits.open(F); print(h.info()); hd = h[0].header if h[0].data is not None else h[1].header
print({k: hd[k] for k in ("CTYPE1", "CTYPE2", "CDELT1", "CDELT2", "NAXIS1", "NAXIS2", "BUNIT") if k in hd})
data = h[0].data if h[0].data is not None else h[1].data
w = WCS(hd).celestial
def nh(ra, dec):
    c = SkyCoord(np.atleast_1d(ra)*u.deg, np.atleast_1d(dec)*u.deg)
    if "GLON" in hd["CTYPE1"]:
        x, y = w.world_to_pixel_values(c.galactic.l.deg, c.galactic.b.deg)
    else:
        x, y = w.world_to_pixel_values(c.ra.deg, c.dec.deg)
    return np.squeeze(data)[np.round(y).astype(int), np.round(x).astype(int)]
fields = {"S1": (200.8666, -45.1635), "S2": (200.3966, -45.1398), "N1": (201.4693, -38.9377),
          "N2": (201.7864, -39.7622), "N3": (201.1586, -39.3101)}
print("nucleus (201.36506,-43.01911): N_H = %.3g" % nh(201.36506, -43.01911)[0])
cat = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_catalog_paper.fits")
fld = np.array([str(x).strip() for x in cat["FIELD"]])
out = []
for f, (ra, de) in fields.items():
    v = nh(np.asarray(cat["RA"], float)[fld == f], np.asarray(cat["DEC"], float)[fld == f])
    c = nh(ra, de)[0]
    print(f"{f}: centre N_H = {c:.3g}; over its sources {v.min():.3g}-{v.max():.3g} (median {np.median(v):.3g})")
    out.append((f, c, v.min(), v.max(), np.median(v)))
Table(rows=out, names=("field", "NH_centre", "NH_min", "NH_max", "NH_med")).write("nh/hi4pi_per_field.csv", overwrite=True, format="ascii.csv")

#!/usr/bin/env python3
"""
Diagnostic for the srcflux photometry defect found on 2026-10-08.

For every wavdetect broad-band detection in each ObsID, compare
  (a) the wavdetect sky position (X, Y) with the srcflux aperture centre
      (XPOS, YPOS) at the same RA/Dec, and
  (b) the photons actually present in the evt2 file around the wavdetect
      position with the srcflux gross COUNTS.
srcflux was run on acisf<obsid>_repro_evt2.fits[energy=500:7000][sky=region(<obsid>.fov)].

Run from ~/research:  python3 -W ignore <this file>
"""
import numpy as np
from astropy.io import fits
from astropy.table import Table

import sys
for o in [int(x) for x in sys.argv[1:]]:
    w = Table.read(f"cenA/sources/{o}/{o}_broad_src.fits")
    f = Table.read(f"cenA/photometry/{o}/{o}__broad.flux")
    e = fits.open(f"cenA/reduced/{o}/repro/acisf{o}_repro_evt2.fits")["EVENTS"].data
    s = (e["energy"] > 500) & (e["energy"] < 7000)
    ex, ey = e["x"][s], e["y"][s]
    dx, dy, zero_real, under = [], [], 0, 0
    for r in w:
        k = np.argmin(np.hypot((f["RA"] - r["RA"]) * np.cos(np.radians(r["DEC"])), f["Dec"] - r["DEC"]))
        dx.append(f["XPOS"][k] - r["X"]); dy.append(f["YPOS"][k] - r["Y"])
        R = max(np.ravel(f["R"][k])[0], 4.0)
        n = (np.hypot(ex - r["X"], ey - r["Y"]) < R).sum()
        zero_real += (f["COUNTS"][k] == 0) and (n >= 5)
        under += f["COUNTS"][k] < 0.5 * n - 3
    print(f"{o}: aperture offset median dx={np.median(dx):+.2f} dy={np.median(dy):+.2f} sky px; "
          f"zero-count apertures on >=5 real photons: {zero_real}/{len(w)}; "
          f"COUNTS << photons present: {under}")

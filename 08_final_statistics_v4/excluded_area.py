"""Fraction of the exposed footprint lying within 25" of an original detection (any band) -- the area the
injections avoid. Monte Carlo over 200k exposed pixels per field."""
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
RE = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"; rng = np.random.default_rng(1); fr = []
for o in (15199, 15200, 15201, 15202, 15203):
    h = fits.getheader(f"{RE}/{o}/{o}_broad_thresh.img"); e = fits.getdata(f"{RE}/{o}/{o}_broad_thresh.expmap")
    yy, xx = np.where(np.nan_to_num(e) > 0); k = rng.integers(0, len(xx), 200000)
    ex = []
    for b in ("soft", "medium", "hard", "broad"):
        t = Table.read(f"{RE}/{o}/{o}_{b}_src.fits"); ex += list(zip(np.asarray(t["X"]) + h["LTV1"], np.asarray(t["Y"]) + h["LTV2"]))
    d, _ = cKDTree(np.array(ex)).query(np.c_[xx[k] + 1.0, yy[k] + 1.0])
    fr.append(np.mean(d*0.492 < 25)); print(o, len(ex), "detections; excluded fraction %.3f" % fr[-1])
print("mean excluded fraction %.3f" % np.mean(fr))

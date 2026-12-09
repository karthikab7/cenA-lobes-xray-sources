#!/usr/bin/env python3
"""Write cenA/spectra/bright_sources.txt (srcid obsid ra dec field net_broad) for
every vetted source with >= 100 broad-band net counts, numbered by decreasing
counts (B1, B2, ...), from the re-analysed catalogue. Same format as the
original hand-made list, so extract_spectra_cenA.sh runs unchanged."""
import os
import numpy as np
from astropy.table import Table
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cat = Table.read(f"{R}/cenA/catalog/cenA_catalog_paper.fits")
net = np.asarray(cat["NET_broad"], float)
idx = [i for i in np.argsort(-net) if net[i] >= 100]
fld = lambda x: x.decode().strip() if isinstance(x, bytes) else str(x).strip()
os.makedirs(f"{R}/cenA/spectra", exist_ok=True)
with open(f"{R}/cenA/spectra/bright_sources.txt", "w") as fh:
    fh.write("# srcid obsid ra dec field net_broad\n")
    for n, i in enumerate(idx, 1):
        r = cat[i]
        fh.write(f"{n:02d} {int(r['OBSID'])} {r['RA']:.6f} {r['DEC']:.6f} {fld(r['FIELD'])} {net[i]:.1f}\n")
print(open(f"{R}/cenA/spectra/bright_sources.txt").read())

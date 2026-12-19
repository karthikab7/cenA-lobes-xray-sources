"""Final catalogue files (FITS, MRT, PDF), without the log L_X column.

The luminosity column assumed every source lies at the distance of Cen A. It was removed from the
paper and from the catalogue after the third referee report. All other columns are unchanged.

Input : cena_catalog.fits and cena_catalog.mrt written by catalog_metadata_v4b.py
Output: cena_catalog.fits, cena_catalog.mrt, cena_catalog_full.pdf

Run:  python3 final_catalogue_products.py INPUT_DIR OUTPUT_DIR
"""
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from astropy.io import ascii
from astropy.table import MaskedColumn, Table

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert src != out, "write to a new directory"
out.mkdir(parents=True, exist_ok=True)
old = Table.read(src / "cena_catalog.fits")
t = old.copy()
t.remove_column("logLX")
t.meta = {"COMMENT": ["v4c 2026-12-20: v4b without the logLX column; other columns unchanged"]}
t.write(out / "cena_catalog.fits", overwrite=True)

# MRT: keep the title, author and table lines of the input file
m = t.copy()
for c in m.colnames:
    if m[c].format:                           # drop the field width read from the FITS TDISP keyword
        m[c].format = "%" + re.search(r"\.\d+[efg]", m[c].format).group()
    if np.asarray(m[c]).dtype.kind == "f":
        m[c] = MaskedColumn(m[c], mask=~np.isfinite(np.asarray(m[c])))
ascii.write(m, out / "cena_catalog.mrt", format="mrt", overwrite=True)
head = (src / "cena_catalog.mrt").read_text().split("====", 1)[0]
body = (out / "cena_catalog.mrt").read_text().split("====", 1)[1]
body = body.replace("[0.0/0.01]? ", "? ")     # astropy rounds the flux limits to 0.0/0.01
(out / "cena_catalog.mrt").write_text(head + "====" + body)


def same(a, b):
    """Two tables agree in every column except logLX."""
    names = [c for c in a.colnames if c != "logLX"]
    assert b.colnames == names and len(a) == len(b)
    for c in names:
        x, y = np.ma.array(a[c]), np.ma.array(b[c])
        mx, my = np.ma.getmaskarray(x), np.ma.getmaskarray(y)
        assert (mx == my).all() and a[c].unit == b[c].unit, c
        x, y = x.data[~mx], y.data[~my]
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), c


same(old, Table.read(out / "cena_catalog.fits"))
same(Table.read(src / "cena_catalog.mrt", format="ascii.mrt"),
     Table.read(out / "cena_catalog.mrt", format="ascii.mrt"))
pdf = Path(__file__).resolve().parents[1] / "01_reduction_detection_catalogue/make_catalog_pdf.py"
subprocess.run([sys.executable, str(pdf), str(out)], check=True)
print(f"{len(t)} sources, {len(t.colnames)} columns; all columns except logLX match the input")

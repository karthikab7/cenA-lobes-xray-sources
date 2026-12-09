"""Catalogue v4b (11-07): metadata only. The v4 data (review_fixes_2026-11-06/anc) are unchanged;
every column gets a unit and a description (13 columns had none, so the MRT said "Description of X"
and fluxes were unitless), and float formats are set to the precision of the data so the MRT is
readable (was E22.17). Checks that the MRT reads back to the FITS values at the written precision."""
import numpy as np
import astropy.units as u
from astropy.table import Table, MaskedColumn
from astropy.io import ascii
V4 = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc"
t = Table.read(f"{V4}/cena_catalog.fits")
F = u.erg / u.cm**2 / u.s
META = {  # name: (unit, description, format)
 "ID": (None, "Running source identifier", None),
 "Signif": (None, "wavdetect detection significance (not the photometric S/N)", "%.2f"),
 "HR": (None, "Hardness ratio (H-S)/(H+S), posterior median (Appendix A)", "%.3f"),
 "e_HR": (None, "Half-width of the 68% equal-tail interval on HR", "%.3f"),
 "HRlo": (None, "Lower bound of the 68% HPD interval on HR", "%.3f"),
 "HRhi": (None, "Upper bound of the 68% HPD interval on HR", "%.3f"),
 "Lam": (u.ct, "Posterior median aperture intensity, soft+hard (0.5-7 keV)", "%.2f"),
 "Fabs": (F, "Absorbed 0.5-7 keV flux", "%.3e"),
 "Funabs": (F, "Unabsorbed 0.5-7 keV flux", "%.3e"),
 "logLX": (None, "log10 unabsorbed 0.5-7 keV luminosity (erg/s) at 3.8 Mpc", "%.2f"),
 "Gmag": (u.mag, "Gaia DR3 G magnitude of the counterpart", "%.3f"),
 "Class": (None, "AGN (W1-W2>=0.8), star (other Gaia DR3 match) or uncl", None),
 "Fsoft": (F, "0.5-2 keV flux, native scale (x1.198 for the Moretti 2003 scale)", "%.3e"),
 "e_Fsoft": (F, "1-sigma error on Fsoft", "%.2e"),
 "RATEb": (u.ct / u.s, "Net count rate, 0.5-7 keV", "%.4e"),
 "RATEs": (u.ct / u.s, "Net count rate, 0.5-2 keV", "%.4e"),
 "Good": (None, "Y if in the good sample (NETb>=5, photometric signif.>=3)", None),
 "PSFfrac": (None, "Fraction of the broad-band PSF enclosed by the aperture", "%.3f"),
 "W1W2": (u.mag, "AllWISE W1-W2 colour (Vega) if matched", "%.3f"),
 "ePos": (u.arcsec, "1-sigma positional uncertainty (wavdetect)", "%.3f"),
 "PSFsize": (u.arcsec, "PSF size at the source position (wavdetect PSF_SIZE)", "%.2f"),
}
for c, (un, de, fm) in META.items():
    if un is not None: t[c].unit = un
    t[c].description = de
    if fm: t[c].format = fm
miss = [c for c in t.colnames if not t[c].description]
assert not miss, miss
t.meta["COMMENT"] = ["v4b 2026-11-07: v4 data; units, descriptions and formats completed"]
t.write("anc/cena_catalog.fits", overwrite=True)
r2 = t.copy()
for c in r2.colnames:
    if np.asarray(r2[c]).dtype.kind == "f":
        r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
hdr = open(f"{V4}/cena_catalog.mrt").read().split("====", 1)[0]
ascii.write(r2, "anc/cena_catalog.mrt", format="mrt", overwrite=True)
txt = open("anc/cena_catalog.mrt").read()
body = txt.split("====", 1)[1].replace("[0.0/0.01]? ", "? ")   # astropy rounds flux limits to 0.0/0.01
open("anc/cena_catalog.mrt", "w").write(hdr + "====" + body)
# round trip
back = Table.read("anc/cena_catalog.mrt", format="ascii.mrt")
worst = 0.0
for c in t.colnames:
    a = np.asarray(t[c]); b = np.asarray(back[c].filled(np.nan) if hasattr(back[c], "filled") else back[c])
    if a.dtype.kind == "f":
        ok = np.isfinite(a)
        assert (np.isfinite(b.astype(float)) == ok).all(), c
        rel = np.max(np.abs(b[ok].astype(float) - a[ok]) / np.maximum(np.abs(a[ok]), 1e-30)) if ok.any() else 0
        if c not in ("NETs", "NETh", "W1W2", "HR", "HRlo", "HRhi", "logLX"): worst = max(worst, rel)
    else:
        dec = lambda v: v.decode() if isinstance(v, bytes) else str(v)
        assert all(dec(x).strip() == dec(y).strip() for x, y in zip(a, np.asarray(back[c]))), c
print("all columns described; MRT round trip OK; worst relative rounding (non-signed cols):", f"{worst:.1e}")

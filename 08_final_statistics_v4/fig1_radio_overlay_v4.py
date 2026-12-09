#!/usr/bin/env python3
"""Fig. 1 of the revised paper (referee comment 5): the five Chandra/ACIS-I fields and the 194
catalogued X-ray sources (coloured by HR) on the ATCA+Parkes 1.4 GHz image of Feain et al. (2011),
obtained from NED on 2026-11-02 (../radio_data/atca_feain2011/README.txt).
Same layout as reanalysis_2026-10-08/scripts/make_radio_overlay.py (the Parkes version).
Output: ../manuscript/cena_radio_overlay.pdf"""
import sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import PowerNorm
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.table import Table
warnings.simplefilter("ignore", FITSFixedWarning)
sys.path.insert(0, "/home/hashirama/research/scripts")
try:
    import cena_plotstyle  # noqa
except Exception:
    pass

RADIO = "/home/hashirama/research/paper1_cenA/referee_revision_2026-10-29/radio_data/atca_feain2011/fce2011.fits.gz"
CAT = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc/cena_catalog.fits"
SRCDIR = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"
OUT = sys.argv[1] if len(sys.argv) > 1 else "../manuscript/cena_radio_overlay.pdf"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
NUC = (201.36506, -43.01911)
HALO = [pe.withStroke(linewidth=3.0, foreground="black")]

t = Table.read(CAT)
fld = np.array([(x.decode() if isinstance(x, bytes) else str(x)).strip() for x in t["Field"]])
ra, dec, hr = (np.asarray(t[c], float) for c in ("RAdeg", "DEdeg", "HR"))

h = fits.getheader(RADIO)
data = np.squeeze(fits.getdata(RADIO)).astype(float)
w = WCS(h).celestial
# show the lobes and all five fields: Dec -46.6 .. -37.6
y0, y1 = (int(v) for v in w.world_to_pixel_values([201.4, 201.4], [-46.6, -37.6])[1])
x1, x0 = (int(v) for v in w.world_to_pixel_values([197.8, 205.0], [-42.5, -42.5])[0])
x0, x1 = max(0, min(x0, x1)), min(data.shape[1], max(x0, x1))
y0, y1 = max(0, y0), min(data.shape[0], y1)
cut = data[y0:y1, x0:x1]
wc = w[y0:y1, x0:x1]

fig = plt.figure(figsize=(8.6, 8.8))
ax = fig.add_subplot(111, projection=wc)
im = ax.imshow(np.clip(cut, 0, None), origin="lower", cmap="magma",
               norm=PowerNorm(0.4, vmin=0.0, vmax=np.nanpercentile(cut, 99.7)),
               rasterized=True, interpolation="nearest")
tr = ax.get_transform("world")
sc = ax.scatter(ra, dec, c=hr, cmap="Spectral_r", vmin=-1, vmax=1, s=22,
                edgecolors="black", linewidths=0.5, transform=tr, zorder=5)
ax.scatter([NUC[0]], [NUC[1]], marker="*", s=320, facecolor="gold", edgecolor="black",
           linewidths=1.0, transform=tr, zorder=6, label="Cen A nucleus")
for oid in OBSIDS:
    fn = f"{SRCDIR}/{oid}/{oid}_broad_flux.img"
    iw = WCS(fits.getheader(fn)).celestial
    ny, nx = fits.getdata(fn).shape
    cr = iw.pixel_to_world_values([0, nx, nx, 0, 0], [0, 0, ny, ny, 0])
    ln, = ax.plot(cr[0], cr[1], "-", color="cyan", lw=2.0, transform=tr, zorder=4)
    ln.set_path_effects(HALO)
    # label beside its own box, on the side away from the neighbouring fields
    bra, bde = np.mean(cr[0][:4]), np.mean(cr[1][:4])
    east = {"S1": True, "S2": False, "N1": True, "N2": True, "N3": False}[FIELDS[oid]]
    dra = (0.42 if east else -0.42) / np.cos(np.radians(bde))
    tx = ax.text(bra + dra, bde, FIELDS[oid], color="white", fontsize=15, fontweight="bold",
                 ha="center", va="center", transform=tr, zorder=7)
    tx.set_path_effects(HALO)
ax.set_xlim(-0.5, cut.shape[1] - 0.5); ax.set_ylim(-0.5, cut.shape[0] - 0.5)
ax.coords[0].set_axislabel("R.A. (J2000)"); ax.coords[1].set_axislabel("Dec. (J2000)")
ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd:mm")
ax.coords.grid(color="white", ls=":", lw=0.4, alpha=0.4)
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02); cb.set_label("hardness ratio")
cbr = fig.colorbar(im, ax=ax, location="bottom", fraction=0.046, pad=0.10)
cbr.set_label("1.4 GHz intensity (Jy beam$^{-1}$)")
ax.legend(loc="lower left", fontsize=10, facecolor="0.12", edgecolor="0.4", labelcolor="white")
fig.savefig(OUT, dpi=220); plt.close(fig)
print("wrote", OUT, "cutout", cut.shape)

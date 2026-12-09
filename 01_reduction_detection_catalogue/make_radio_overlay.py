#!/usr/bin/env python3
"""
Multi-wavelength context figure: the 1400 MHz total-intensity radio map of the
Centaurus A giant lobes with the five Chandra/ACIS-I fields and the 185 vetted
X-ray point sources overlaid (coloured by hardness ratio).  Shows that the
lobe-field sources are distributed across the radio lobes with no concentration
on the lobe structure -- consistent with a background population.

Radio map: 1400 MHz total intensity (Jy/beam), from the project archive
(backup/CENTAURUS/contours/CenA_1400_totalintensity.fits). Its stored WCS has a
degenerate extra axis, so a clean 2-D ARC WCS is rebuilt from the celestial
keywords (identical to the working polarised-intensity map).

Output: cenA/figures/cena_radio_overlay.pdf
"""
import os
import numpy as np
import cena_plotstyle  # noqa
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from astropy.io import fits

HALO = [pe.withStroke(linewidth=3.0, foreground="black")]  # text/line halo
from astropy.wcs import WCS
from astropy.table import Table

DRV = "/media/hashirama/Seagate Backup Plus Drive/backup/CENTAURUS/contours"
RADIO = f"{DRV}/CenA_1400_totalintensity.fits"
FIG = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/figures")
CAT = Table.read(os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_catalog_paper.fits"))
SRCDIR = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources")
OBSIDS = [15199,15200,15201,15202,15203]; FIELDS={15199:"S1",15200:"S2",15201:"N1",15202:"N2",15203:"N3"}
NUC = (201.36506, -43.01911)

def col(c):
    return np.array([x.decode().strip() if isinstance(x,(bytes,bytearray)) else str(x).strip() for x in c])
qual = col(CAT["QUALITY"]); fld = col(CAT["FIELD"])
ra = np.asarray(CAT["RA"],float); dec = np.asarray(CAT["DEC"],float); hr = np.asarray(CAT["HR"],float)

# clean 2-D WCS from the celestial keywords
h = fits.getheader(RADIO); data = np.squeeze(fits.getdata(RADIO)).astype(float)
w = WCS(naxis=2)
w.wcs.ctype = [h["CTYPE1"], h["CTYPE2"]]
w.wcs.crval = [h["CRVAL1"], h["CRVAL2"]]
w.wcs.crpix = [h["CRPIX1"], h["CRPIX2"]]
w.wcs.cdelt = [h["CDELT1"], h["CDELT2"]]

fig = plt.figure(figsize=(8.6,8.8)); ax = fig.add_subplot(111, projection=w)
vmin = max(np.nanpercentile(data,20), 1e-3)
im = ax.imshow(data, origin="lower", cmap="magma",
               norm=LogNorm(vmin=vmin, vmax=np.nanmax(data)), rasterized=True)
levels = np.array([0.05,0.1,0.25,0.5,1,2,5,10])
ax.contour(data, levels=levels, colors="white", linewidths=0.5, alpha=0.5)

tr = ax.get_transform("world")
# X-ray sources coloured by HR (vivid)
sc = ax.scatter(ra, dec, c=hr, cmap="Spectral_r", vmin=-1, vmax=1, s=26,
                edgecolors="black", linewidths=0.5, transform=tr, zorder=5)
# nucleus
ax.scatter([NUC[0]],[NUC[1]], marker="*", s=320, facecolor="gold",
           edgecolor="black", linewidths=1.0, transform=tr, zorder=6, label="Cen A nucleus")
# field footprints (image bounding boxes) + labels -- bright, with dark halo
for oid in OBSIDS:
    iw = WCS(fits.getheader(f"{SRCDIR}/{oid}/{oid}_broad_flux.img"))
    ny,nx = fits.getdata(f"{SRCDIR}/{oid}/{oid}_broad_flux.img").shape
    corners = iw.pixel_to_world_values([0,nx,nx,0,0],[0,0,ny,ny,0])
    ln, = ax.plot(corners[0], corners[1], "-", color="cyan", lw=2.0,
                  transform=tr, zorder=4); ln.set_path_effects(HALO)
    cra = ra[fld==FIELDS[oid]].mean(); cde = dec[fld==FIELDS[oid]].max()+0.35
    t = ax.text(cra, cde, FIELDS[oid], color="white", fontsize=16, fontweight="bold",
                ha="center", transform=tr, zorder=7); t.set_path_effects(HALO)

ax.coords[0].set_axislabel("R.A. (J2000)"); ax.coords[1].set_axislabel("Dec. (J2000)")
ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd:mm")
ax.coords.grid(color="white", ls=":", lw=0.4, alpha=0.4)
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("hardness ratio")
cbr = fig.colorbar(im, ax=ax, location="bottom", fraction=0.046, pad=0.10)
cbr.set_label("1.4 GHz intensity (Jy beam$^{-1}$)")
ax.set_title("Cen A giant lobes (1.4 GHz) with Chandra fields and X-ray sources")
leg = ax.legend(loc="lower left", fontsize=10, facecolor="0.12",
                edgecolor="0.4", labelcolor="white")
fig.savefig(f"{FIG}/cena_radio_overlay.pdf"); plt.close(fig)
print(f"Wrote {FIG}/cena_radio_overlay.pdf")

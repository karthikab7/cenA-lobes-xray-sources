#!/usr/bin/env python3
"""Fig. 2: the five ACIS-I fields with the catalogued sources. Same inputs as
review_fixes_2026-11-06/scripts/fig2_field_montage_v4.py (broad_flux.img, v4 catalogue: Good flag, Gaia, Class=AGN);
restyled 19 Nov 2026: printed size (0.92 textwidth), greyscale images (Gaussian sigma = 2.2 px, asinh),
Okabe-Ito marker colours, field names inside the panels."""
import sys, numpy as np
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.ndimage import gaussian_filter
SRC = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"
CAT = Table.read("/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc/cena_catalog.fits")
OUT = "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/manuscript/cena_field_montage.pdf"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
SIGMA_PX = 2.2
S_SRC, S_GAIA, S_WISE = 22, 30, 40   # marker areas (pt^2); legend uses ms = sqrt(s) so symbols match
col = lambda c: np.array([x.decode().strip() if isinstance(x, (bytes, bytearray)) else str(x).strip() for x in c])
good = col(CAT["Good"]) == "Y"; fld = col(CAT["Field"]); gaia = col(CAT["Gaia"]) == "Y"; wagn = col(CAT["Class"]) == "AGN"
ra, dec = np.asarray(CAT["RAdeg"], float), np.asarray(CAT["DEdeg"], float)
C_GOOD, C_MARG, C_GAIA, C_WISE = SKY, "#FF00FF", YELLOW, VERMILION   # marginal = magenta (Stawarz, 2 Dec)

fig = plt.figure(figsize=(0.92 * TEXTWIDTH, 0.66 * 0.92 * TEXTWIDTH))
W, H = 0.26, 0.40
pos = [(0.08, 0.57), (0.405, 0.57), (0.73, 0.57), (0.08, 0.07), (0.405, 0.07)]
for (x0, y0), oid in zip(pos, OBSIDS):
    fn = f"{SRC}/{oid}/{oid}_broad_flux.img"; d = np.nan_to_num(fits.getdata(fn).astype(float)); w = WCS(fits.getheader(fn))
    ax = fig.add_axes([x0, y0, W, H], projection=w)
    sm = gaussian_filter(d, SIGMA_PX)
    ax.imshow(sm, origin="lower", cmap="gray", rasterized=True,
              norm=ImageNormalize(sm, interval=PercentileInterval(99.7), stretch=AsinhStretch(0.05)))
    ax.set_facecolor("black")
    m = fld == FIELDS[oid]
    px, py = w.world_to_pixel(SkyCoord(ra[m] * u.deg, dec[m] * u.deg))
    gm = good[m].astype(bool)
    ax.scatter(px[gm], py[gm], s=S_SRC, marker="o", facecolors="none", edgecolors=C_GOOD, linewidths=0.8, zorder=3)
    ax.scatter(px[~gm], py[~gm], s=S_SRC, marker="o", facecolors="none", edgecolors=C_MARG, linewidths=0.8, zorder=3)
    ax.scatter(px[gaia[m]], py[gaia[m]], s=S_GAIA, marker="D", facecolors="none", edgecolors=C_GAIA, linewidths=0.7)
    ax.scatter(px[wagn[m]], py[wagn[m]], s=S_WISE, marker="s", facecolors="none", edgecolors=C_WISE, linewidths=0.7)
    ax.text(0.04, 0.96, FIELDS[oid], transform=ax.transAxes, color="white", fontsize=9, va="top", ha="left")
    ax.text(0.96, 0.96, f"{int(m.sum())}", transform=ax.transAxes, color="white", fontsize=7, ha="right", va="top")
    sc = 2 * 60 / 0.492
    xs, ys = d.shape[1] * 0.06, d.shape[0] * 0.07
    ax.plot([xs, xs + sc], [ys, ys], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(xs + sc / 2, ys + d.shape[0] * 0.02, r"$2'$", color="white", ha="center", va="bottom", fontsize=7)
    ra_ax, de_ax = ax.coords[0], ax.coords[1]
    ra_ax.set_major_formatter("hh:mm"); de_ax.set_major_formatter("dd:mm"); de_ax.set_separator((r"$^\circ$", r"$'$", r"$''$"))
    ra_ax.set_ticks(number=3); de_ax.set_ticks(number=4)
    ra_ax.set_ticklabel(size=6.5); de_ax.set_ticklabel(size=6.5)
    ra_ax.display_minor_ticks(True); de_ax.display_minor_ticks(True)
    ra_ax.set_ticks(color="white"); de_ax.set_ticks(color="white")
    ra_ax.set_axislabel("R.A. (J2000)", fontsize=7, minpad=0.4); de_ax.set_axislabel("Dec. (J2000)", fontsize=7, minpad=0.3)
lax = fig.add_axes([0.73, 0.07, W, H]); lax.axis("off")
# legend symbols drawn exactly as in the panels (2 Dec: the 19 Nov legend did not match the images)
handles = [Line2D([], [], marker="o", mfc="none", mec=C_GOOD, mew=0.8, ls="none", ms=S_SRC**0.5, label="good source"),
           Line2D([], [], marker="o", mfc="none", mec=C_MARG, mew=0.8, ls="none", ms=S_SRC**0.5, label="marginal source"),
           Line2D([], [], marker="D", mfc="none", mec=C_GAIA, mew=0.7, ls="none", ms=S_GAIA**0.5, label="Gaia DR3 counterpart"),
           Line2D([], [], marker="s", mfc="none", mec=C_WISE, mew=0.7, ls="none", ms=S_WISE**0.5, label=r"WISE AGN ($W1-W2\geq0.8$)")]
leg = lax.legend(handles=handles, loc="center left", fontsize=7.5, handletextpad=0.5, labelspacing=0.9,
                 frameon=True, facecolor="black", edgecolor="none", framealpha=1)
for tx in leg.get_texts(): tx.set_color("white")
fig.savefig(OUT); plt.close(fig)
print("wrote", OUT, "| good", int(good.sum()), "Gaia", int(gaia.sum()), "WISE AGN", int(wagn.sum()))

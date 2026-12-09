#!/usr/bin/env python3
"""
Per-ObsID X-ray field images for the Cen A lobe census (A&A/ApJ publication style).

Each of the five ACIS-I pointings: broad-band (0.5-7 keV) flux image, Gaussian-
smoothed with an asinh stretch, on celestial (RA/Dec) WCS axes, with the vetted
point sources overlaid as uniform circles (good = solid, marginal = dashed),
Gaia DR3 matches as cyan diamonds and WISE-AGN as lime squares, plus a 2' scale
bar.  Produces clean individual panels and a 5-panel montage.

Run after: analysis_cenA.py and (optional) crossmatch_wise.py.
Output: cenA/figures/field_<obsid>.pdf and cena_field_montage.pdf
"""
import os
import numpy as np
import cena_plotstyle  # noqa  (sets the shared style)
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.ndimage import gaussian_filter

SRC = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources")
FIG = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/figures")
CATP = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_catalog_paper.fits")
WISEP = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_wise_xmatch.csv")
CAT = Table.read(CATP)
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199:"S1",15200:"S2",15201:"N1",15202:"N2",15203:"N3"}

def col(c):
    return np.array([x.decode().strip() if isinstance(x,(bytes,bytearray)) else str(x).strip() for x in c])
qual = col(CAT["QUALITY"]); fld = col(CAT["FIELD"])
ra = np.asarray(CAT["RA"],float); dec = np.asarray(CAT["DEC"],float)
gaia = np.asarray(CAT["GAIA_MATCH"])
# WISE-AGN flag (optional)
wagn = np.zeros(len(CAT), bool)
if os.path.exists(WISEP):
    wt = Table.read(WISEP, format="ascii.csv")
    w1w2 = np.asarray(wt["W1W2"], float)
    wagn = np.isfinite(w1w2) & (w1w2 >= 0.8)

def draw(ax, oid, wcs, d):
    sm = gaussian_filter(np.nan_to_num(d), 2.2)
    norm = ImageNormalize(sm, interval=PercentileInterval(99.7), stretch=AsinhStretch(0.05))
    ax.imshow(sm, origin="lower", cmap="inferno", norm=norm, rasterized=True)
    ax.set_facecolor("black")
    m = fld == FIELDS[oid]
    sc = SkyCoord(ra[m]*u.deg, dec[m]*u.deg)
    px, py = wcs.world_to_pixel(sc)
    good = qual[m]=="good"; gm = gaia[m]; wm = wagn[m]
    # bright, thick source circles: solid cyan = good, dashed white = marginal
    for x,y,g in zip(px,py,good):
        ax.add_patch(Circle((x,y), 9.0, fill=False,
                            ec="cyan" if g else "white",
                            lw=1.7 if g else 1.0,
                            ls="-" if g else (0,(3,2)), alpha=0.95))
    ax.scatter(px[gm], py[gm], s=70, marker="D", facecolors="none",
               edgecolors="magenta", linewidths=1.6, label="Gaia match")
    ax.scatter(px[wm], py[wm], s=85, marker="s", facecolors="none",
               edgecolors="lime", linewidths=1.6, label="WISE AGN")
    # 2 arcmin scale bar (white on dark image)
    scale = 2*60/0.492  # px for 2'
    x0,y0 = d.shape[1]*0.07, d.shape[0]*0.07
    ax.plot([x0,x0+scale],[y0,y0], color="white", lw=2.4, solid_capstyle="butt")
    ax.text(x0+scale/2, y0+d.shape[0]*0.025, "2$'$", color="white",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"{FIELDS[oid]} (ObsID {oid}), {int(m.sum())} sources", pad=5)

def axes_setup(ax):
    ax.coords[0].set_axislabel("R.A. (J2000)"); ax.coords[1].set_axislabel("Dec. (J2000)")
    ax.coords[0].set_ticks(number=4); ax.coords[1].set_ticks(number=4)
    ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd:mm")
    ax.coords.grid(color="0.8", ls=":", lw=0.4)

# individual panels
for oid in OBSIDS:
    img = f"{SRC}/{oid}/{oid}_broad_flux.img"
    d = fits.getdata(img).astype(float); wcs = WCS(fits.getheader(img))
    fig = plt.figure(figsize=(5.2,5.0)); ax = fig.add_subplot(111, projection=wcs)
    draw(ax, oid, wcs, d); axes_setup(ax)
    fig.savefig(f"{FIG}/field_{oid}.pdf"); plt.close(fig)

# montage 2x3
fig = plt.figure(figsize=(13.5,9.2))
for i,oid in enumerate(OBSIDS,1):
    img = f"{SRC}/{oid}/{oid}_broad_flux.img"
    d = fits.getdata(img).astype(float); wcs = WCS(fits.getheader(img))
    ax = fig.add_subplot(2,3,i, projection=wcs); draw(ax, oid, wcs, d); axes_setup(ax)
lax = fig.add_subplot(2,3,6); lax.axis("off")
from matplotlib.lines import Line2D
handles = [Line2D([],[],marker="o",mfc="none",mec="cyan",mew=1.7,ls="none",ms=11,label="source (good)"),
           Line2D([],[],marker="o",mfc="none",mec="white",mew=1.2,ls="none",ms=11,label="source (marginal)"),
           Line2D([],[],marker="D",mfc="none",mec="magenta",mew=1.7,ls="none",ms=10,label="Gaia DR3 match"),
           Line2D([],[],marker="s",mfc="none",mec="lime",mew=1.7,ls="none",ms=10,label="WISE AGN (W1$-$W2$\\geq$0.8)")]
leg = lax.legend(handles=handles, loc="center", fontsize=12,
                 facecolor="0.12", edgecolor="0.4", labelcolor="white", framealpha=1.0)
fig.subplots_adjust(wspace=0.25, hspace=0.18)
fig.savefig(f"{FIG}/cena_field_montage.pdf"); plt.close(fig)
print(f"Wrote field_<obsid>.pdf (x5) and cena_field_montage.pdf to {FIG}")

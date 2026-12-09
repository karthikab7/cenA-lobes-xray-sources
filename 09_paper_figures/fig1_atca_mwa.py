#!/usr/bin/env python3
"""Fig. 1, second revision (19 Nov 2026): the five ACIS-I fields and the 194 catalogued X-ray sources
(coloured by HR) on (a) the 1.4 GHz ATCA+Parkes image of Feain et al. (2011) and (b) the 185 MHz MWA
image of McKinley et al. (2022, received from S. Tingay 19 Nov 2026). Layout and catalogue as
review_fixes_2026-11-06/scripts/fig1_radio_overlay_v4.py (the one-panel version), cropped in Dec to
-45.9 .. -38.1 to save height.  Output: ../manuscript/cena_radio_overlay_atca_mwa.pdf"""
import sys, warnings
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import PowerNorm
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.table import Table
warnings.simplefilter("ignore", FITSFixedWarning)
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *   # house style (19 Nov): printed size, Computer Modern
R = "/home/hashirama/research/paper1_cenA/referee_revision_v3_2026-10-29/radio_data"
MAPS = [(f"{R}/atca_feain2011/fce2011.fits.gz", "(a) ATCA + Parkes, 1.4 GHz", "1.4 GHz"),
        (f"{R}/mwa_mckinley2022/CenA_2015_2018_joint_145_robust0_image_pb_8_ims_08_weighted.fits",
         "(b) MWA, 185 MHz", "185 MHz")]
CAT = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc/cena_catalog.fits"   # as Fig. 1 v4
SRCDIR = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"
OUT = sys.argv[1] if len(sys.argv) > 1 else "../manuscript/cena_radio_overlay_atca_mwa.pdf"
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
EAST = {"S1": True, "S2": False, "N1": True, "N2": True, "N3": False}
NUC = (201.36506, -43.01911); HALO = [pe.withStroke(linewidth=1.4, foreground="black")]
DEC_LO, DEC_HI = -45.9, -38.1

t = Table.read(CAT)
ra, dec, hr = (np.asarray(t[c], float) for c in ("RAdeg", "DEdeg", "HR"))
boxes = {}
for oid, name in FIELDS.items():
    fn = f"{SRCDIR}/{oid}/{oid}_broad_flux.img"; iw = WCS(fits.getheader(fn)).celestial
    ny, nx = fits.getdata(fn).shape
    boxes[name] = iw.pixel_to_world_values([0, nx, nx, 0, 0], [0, 0, ny, ny, 0])

fig = plt.figure(figsize=(12 * CM, 12 * CM * 5.45 / 7.2))
L = [0.085, 0.50]; W, B, H = 0.40, 0.195, 0.785
for k, (fn, title, freq) in enumerate(MAPS):
    h = fits.getheader(fn); d = np.squeeze(fits.getdata(fn)).astype(float); w = WCS(h).celestial
    y0, y1 = (int(v) for v in w.world_to_pixel_values([201.4, 201.4], [DEC_LO, DEC_HI])[1])
    xa, xb = (int(v) for v in w.world_to_pixel_values([197.8, 205.0], [-42.5, -42.5])[0])
    x0, x1 = max(0, min(xa, xb)), min(d.shape[1], max(xa, xb)); y0, y1 = max(0, y0), min(d.shape[0], y1)
    cut = d[y0:y1, x0:x1]
    ax = fig.add_axes([L[k], B, W, H], projection=w[y0:y1, x0:x1])
    im = ax.imshow(np.clip(cut, 0, None), origin="lower", cmap="magma", interpolation="nearest",
                   rasterized=True, norm=PowerNorm(0.4, vmin=0, vmax=np.nanpercentile(cut, 99.7)))
    tr = ax.get_transform("world")
    sc = ax.scatter(ra, dec, c=hr, cmap=HR_CMAP, vmin=-1, vmax=1, s=4, edgecolors="black",
                    linewidths=0.25, transform=tr, zorder=5)
    ax.scatter([NUC[0]], [NUC[1]], marker="*", s=60, facecolor=YELLOW, edgecolor="black",
               linewidths=0.7, transform=tr, zorder=6)
    for name, cr in boxes.items():
        ln, = ax.plot(cr[0], cr[1], "-", color="cyan", lw=0.8, transform=tr, zorder=4)
        ln.set_path_effects(HALO)
        bde = np.mean(cr[1][:4])
        tx = ax.text(np.mean(cr[0][:4]) + (0.5 if EAST[name] else -0.5) / np.cos(np.radians(bde)), bde,
                     name, color="white", fontsize=7, ha="center", va="center",
                     transform=tr, zorder=7)
        tx.set_path_effects(HALO)
    ax.set_xlim(-0.5, cut.shape[1] - 0.5); ax.set_ylim(-0.5, cut.shape[0] - 0.5)
    ax.coords[0].set_axislabel("R.A. (J2000)", fontsize=7)
    ax.coords[1].set_axislabel("Dec. (J2000)" if k == 0 else "", fontsize=7)
    if k == 1:
        ax.coords[1].set_ticklabel_visible(False)
    ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd")
    ax.coords[1].set_separator((r"$^\circ$", r"$'$", r"$''$"))
    ax.coords[0].set_ticklabel(size=6.5); ax.coords[1].set_ticklabel(size=6.5)
    ax.coords[0].set_ticks(color="white"); ax.coords[1].set_ticks(color="white")
    ax.text(0.03, 0.975, title, transform=ax.transAxes, color="white", fontsize=7.5,
            va="top", path_effects=HALO)
    cax = fig.add_axes([L[k] + 0.02, 0.075, W - 0.04, 0.02])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(f"{freq} intensity (Jy beam$^{{-1}}$)", fontsize=7); cb.ax.minorticks_off()
    cb.set_ticks([0, 0.01, 0.03, 0.06, 0.1] if k == 0 else [0, 0.1, 0.3, 0.6])
    cb.ax.tick_params(labelsize=6, direction="out", top=False)
hax = fig.add_axes([0.915, B, 0.016, H])
cb = fig.colorbar(sc, cax=hax, ticks=[-1, -0.5, 0, 0.5, 1]); cb.set_label("hardness ratio", fontsize=7)
cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=6, direction="out", left=False)
fig.savefig(OUT, dpi=400, bbox_inches=None); plt.close(fig)
print("wrote", OUT)

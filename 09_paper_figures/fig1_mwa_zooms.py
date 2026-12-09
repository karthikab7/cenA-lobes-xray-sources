#!/usr/bin/env python3
"""Fig. 1, after L. Stawarz's comments of 2 Dec 2026: (a) the 185 MHz MWA image of McKinley et al. (2022)
with the five ACIS-I fields and the 194 catalogued sources coloured by HR; (b) zoom on the northern fields
N1-N3; (c) zoom on the southern fields S1-S2. The ATCA panel of the 19 Nov version is dropped (the ATCA
image is still the main image of the analysis in Sect. 4.1). Same catalogue, field outlines and style as
fig1_atca_mwa.py.
Optional --pol: overlay contours of the 1.4 GHz fractional polarisation sent by L. Stawarz
(CenA_1400_percent_pol.fits, 8' pixels) on the zooms. Not used in the paper by default.
Output: ../manuscript/cena_radio_overlay_mwa_zooms.pdf (or *_pol.pdf with --pol)"""
import sys, warnings
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.table import Table
warnings.simplefilter("ignore", FITSFixedWarning); warnings.simplefilter("ignore", UserWarning)
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
POL = "--pol" in sys.argv
R = "/home/hashirama/research/paper1_cenA/referee_revision_v3_2026-10-29/radio_data"
MWA = f"{R}/mwa_mckinley2022/CenA_2015_2018_joint_145_robust0_image_pb_8_ims_08_weighted.fits"
PFILE = "/home/hashirama/research/paper1_cenA/lukasz-dec-2-2026/extracted/CenA_1400_percent_pol.fits"
CAT = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc/cena_catalog.fits"
SRCDIR = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"
OUT = "../manuscript/cena_radio_overlay_mwa_zooms" + ("_pol" if POL else "") + ".pdf"
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
EAST = {"S1": True, "S2": False, "N1": True, "N2": True, "N3": False}
NUC = (201.36506, -43.01911); HALO = [pe.withStroke(linewidth=1.4, foreground="black")]
# regions (RA range, Dec range), from the field outlines plus a margin
ZN = ((200.70, 202.20), (-40.05, -38.45))
ZS = ((200.00, 201.32), (-45.47, -44.66))
FULL = ((197.8, 205.0), (-45.9, -38.1))

t = Table.read(CAT)
ra, dec, hr = (np.asarray(t[c], float) for c in ("RAdeg", "DEdeg", "HR"))
boxes = {}
for oid, name in FIELDS.items():
    fn = f"{SRCDIR}/{oid}/{oid}_broad_flux.img"; iw = WCS(fits.getheader(fn)).celestial
    ny, nx = fits.getdata(fn).shape
    boxes[name] = iw.pixel_to_world_values([0, nx, nx, 0, 0], [0, 0, ny, ny, 0])

h = fits.getheader(MWA); d = np.squeeze(fits.getdata(MWA)).astype(float); w = WCS(h).celestial
if POL:
    ph = fits.getheader(PFILE); pd = np.squeeze(fits.getdata(PFILE)).astype(float); pw = WCS(ph).celestial

def cut(region):
    (r0, r1), (d0, d1) = region; dm = 0.5 * (d0 + d1)
    xs, _ = w.world_to_pixel_values([r1, r0], [dm, dm]); _, ys = w.world_to_pixel_values([0.5 * (r0 + r1)] * 2, [d0, d1])
    x0, x1 = int(max(0, min(xs))), int(min(d.shape[1], max(xs))); y0, y1 = int(max(0, min(ys))), int(min(d.shape[0], max(ys)))
    return x0, x1, y0, y1

def panel(rect, region, label, s, full=False, vmax=None):
    x0, x1, y0, y1 = cut(region); c = d[y0:y1, x0:x1]
    ax = fig.add_axes(rect, projection=w[y0:y1, x0:x1])
    vmax = vmax or np.nanpercentile(c, 99.7)
    im = ax.imshow(np.clip(c, 0, None), origin="lower", cmap="magma", interpolation="nearest",
                   rasterized=True, norm=PowerNorm(0.4, vmin=0, vmax=vmax))
    tr = ax.get_transform("world")
    if POL and not full:
        lev = [10, 20, 30, 40]
        ax.contour(pd, levels=lev, colors="white", linewidths=0.5, transform=ax.get_transform(pw), zorder=3)
    sc = ax.scatter(ra, dec, c=hr, cmap=HR_CMAP, vmin=-1, vmax=1, s=s, edgecolors="black",
                    linewidths=0.25 if full else 0.35, transform=tr, zorder=5)
    if full:
        ax.scatter([NUC[0]], [NUC[1]], marker="*", s=60, facecolor=YELLOW, edgecolor="black",
                   linewidths=0.7, transform=tr, zorder=6)
    for name, cr in boxes.items():
        ln, = ax.plot(cr[0], cr[1], "-", color="cyan", lw=0.8 if full else 1.0, transform=tr, zorder=4)
        ln.set_path_effects(HALO)
        bde = np.mean(cr[1][:4])
        if full:
            off = 0.5 * (1 if EAST[name] else -1)
            tx = ax.text(np.mean(cr[0][:4]) + off / np.cos(np.radians(bde)), bde, name, color="white",
                         fontsize=7, ha="center", va="center", transform=tr, zorder=7, clip_on=True)
        else:   # inside the outline, at its northernmost corner, only if the field is in this zoom
            (r0, r1), (d0, d1) = region
            if not (r0 < np.mean(cr[0][:4]) < r1 and d0 < bde < d1):
                continue
            k = int(np.argmax(cr[1][:4]))
            tx = ax.text(cr[0][k], cr[1][k] - 0.03, name, color="white", fontsize=8, ha="center",
                         va="top", transform=tr, zorder=7, clip_on=True)
        tx.set_path_effects(HALO)
    if full:   # outline the two zoom regions
        for (r0, r1), (d0, d1) in (ZN, ZS):
            rr = [r0, r1, r1, r0, r0]; dd = [d0, d0, d1, d1, d0]
            ax.plot(rr, dd, ls=(0, (2, 1.5)), color="white", lw=0.6, transform=tr, zorder=4)
    ax.set_xlim(-0.5, c.shape[1] - 0.5); ax.set_ylim(-0.5, c.shape[0] - 0.5)
    ax.coords[0].set_axislabel("R.A. (J2000)", fontsize=7, minpad=0.4)
    ax.coords[1].set_axislabel("Dec. (J2000)", fontsize=7, minpad=0.3)
    ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd" if full else "dd:mm")
    ax.coords[1].set_separator((r"$^\circ$", r"$'$", r"$''$"))
    ax.coords[0].set_ticklabel(size=6.5); ax.coords[1].set_ticklabel(size=6.5)
    ax.coords[0].set_ticks(color="white", number=4 if full else 3); ax.coords[1].set_ticks(color="white")
    if full:
        ax.text(0.04, 0.975, label, transform=ax.transAxes, color="white", fontsize=7.5, va="top", path_effects=HALO)
    else:
        ax.text(0.04, 0.025, label, transform=ax.transAxes, color="white", fontsize=7.5, va="bottom", path_effects=HALO)
    return ax, im, sc

FW = TEXTWIDTH; FH = 0.44 * FW
fig = plt.figure(figsize=(FW, FH))
# (a) full map: 7.2 x 7.8 deg -> aspect (cos dec ~0.73)
axa, im, sc = panel([0.065, 0.185, 0.30, 0.80], FULL, "(a) MWA, 185 MHz", 4, full=True)
x0, x1, y0, y1 = cut(FULL); vfull = np.nanpercentile(d[y0:y1, x0:x1], 99.7)
axb, _, _ = panel([0.445, 0.185, 0.27, 0.80], ZN, "(b) northern fields", 9, vmax=vfull)
axc, _, _ = panel([0.795, 0.55, 0.20, 0.43], ZS, "(c) southern fields", 9, vmax=vfull)
cax = fig.add_axes([0.08, 0.035, 0.27, 0.025])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label(r"185 MHz intensity (Jy beam$^{-1}$)", fontsize=7); cb.ax.minorticks_off()
cb.set_ticks([0, 0.1, 0.3, 0.6]); cb.ax.tick_params(labelsize=6, direction="out", top=False)
hax = fig.add_axes([0.80, 0.30, 0.18, 0.025])
cb2 = fig.colorbar(sc, cax=hax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
cb2.set_label("hardness ratio", fontsize=7); cb2.ax.minorticks_off()
cb2.ax.tick_params(labelsize=6, direction="out", top=False)
fig.savefig(OUT, dpi=400, bbox_inches=None); plt.close(fig)
print("wrote", OUT)

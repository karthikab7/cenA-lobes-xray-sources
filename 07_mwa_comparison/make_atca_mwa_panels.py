#!/usr/bin/env python3
"""Side-by-side view (not a paper figure): the five ACIS-I fields and the good sources on the 1.4 GHz
ATCA+Parkes image (Feain et al. 2011) and on the 185 MHz MWA image (McKinley et al. 2022).
Same cutout and field outlines as Fig. 1 (review_fixes_2026-11-06/scripts/fig1_radio_overlay_v4.py).
Output: atca_mwa_panels.png / .pdf in this directory."""
import warnings, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import PowerNorm
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.table import Table
warnings.simplefilter("ignore", FITSFixedWarning)
R = "/home/hashirama/research/paper1_cenA/referee_revision_v3_2026-10-29/radio_data"
MAPS = [(f"{R}/atca_feain2011/fce2011.fits.gz", "ATCA+Parkes 1.4 GHz (Feain et al. 2011), beam 60\"x40\""),
        (f"{R}/mwa_mckinley2022/CenA_2015_2018_joint_145_robust0_image_pb_8_ims_08_weighted.fits",
         "MWA 185 MHz (McKinley et al. 2022), beam 1.65'x1.33'")]
CAT = "/home/hashirama/research/paper1_cenA/manuscript_v3_2026-10-09/anc/cena_catalog.fits"
SRCDIR = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
NUC = (201.36506, -43.01911); HALO = [pe.withStroke(linewidth=3.0, foreground="black")]
t = Table.read(CAT)
g = np.array([str(x).strip() == "Y" for x in t["Good"]])
ra, dec = np.asarray(t["RAdeg"], float)[g], np.asarray(t["DEdeg"], float)[g]
fig = plt.figure(figsize=(15, 8.6))
for k, (fn, title) in enumerate(MAPS):
    h = fits.getheader(fn); d = np.squeeze(fits.getdata(fn)).astype(float); w = WCS(h).celestial
    y0, y1 = (int(v) for v in w.world_to_pixel_values([201.4, 201.4], [-46.6, -37.6])[1])
    xa, xb = (int(v) for v in w.world_to_pixel_values([197.8, 205.0], [-42.5, -42.5])[0])
    x0, x1 = max(0, min(xa, xb)), min(d.shape[1], max(xa, xb)); y0, y1 = max(0, y0), min(d.shape[0], y1)
    cut = d[y0:y1, x0:x1]
    ax = fig.add_subplot(1, 2, k + 1, projection=w[y0:y1, x0:x1])
    im = ax.imshow(np.clip(cut, 0, None), origin="lower", cmap="magma", interpolation="nearest",
                   norm=PowerNorm(0.4, vmin=0, vmax=np.nanpercentile(cut, 99.7)))
    tr = ax.get_transform("world")
    ax.scatter(ra, dec, s=9, c="cyan", edgecolors="black", linewidths=0.3, transform=tr, zorder=5)
    ax.scatter([NUC[0]], [NUC[1]], marker="*", s=250, facecolor="gold", edgecolor="black", transform=tr, zorder=6)
    for oid, name in FIELDS.items():
        f2 = f"{SRCDIR}/{oid}/{oid}_broad_flux.img"; iw = WCS(fits.getheader(f2)).celestial
        ny, nx = fits.getdata(f2).shape
        cr = iw.pixel_to_world_values([0, nx, nx, 0, 0], [0, 0, ny, ny, 0])
        ln, = ax.plot(cr[0], cr[1], "-", color="white", lw=1.6, transform=tr, zorder=4); ln.set_path_effects(HALO)
        east = name in ("S1", "N1", "N2"); bde = np.mean(cr[1][:4])
        tx = ax.text(np.mean(cr[0][:4]) + (0.42 if east else -0.42) / np.cos(np.radians(bde)), bde, name,
                     color="white", fontsize=13, fontweight="bold", ha="center", va="center", transform=tr, zorder=7)
        tx.set_path_effects(HALO)
    ax.set_xlim(-0.5, cut.shape[1] - 0.5); ax.set_ylim(-0.5, cut.shape[0] - 0.5)
    ax.coords[0].set_axislabel("R.A. (J2000)"); ax.coords[1].set_axislabel("Dec. (J2000)")
    ax.coords[0].set_major_formatter("hh:mm"); ax.coords[1].set_major_formatter("dd:mm")
    ax.set_title(title, fontsize=11)
    cb = fig.colorbar(im, ax=ax, location="bottom", fraction=0.046, pad=0.09); cb.set_label("Jy beam$^{-1}$")
fig.suptitle("Cen A giant lobes: 152 good X-ray sources (cyan) and the five ACIS-I fields", fontsize=13)
for ext in ("png", "pdf"):
    fig.savefig(f"atca_mwa_panels.{ext}", dpi=170, bbox_inches="tight")
print("done")

"""Regenerate cena_hr_diagram.pdf under the adopted PK14 posterior.

Two changes from the 2026-09-13 version:
  * HR and its 68% HPD interval now come from the background-marginalised
    posterior (work/pk14_hr.fits, variant P1), not the fixed-background
    sampler;
  * the abscissa is the posterior median aperture intensity lambda_S+lambda_H
    (0.5-7 keV) instead of the net counts, which is strictly positive and so
    well defined for the marginal sources.
Mirrors the plotting block of scripts/analysis_cenA.py, which is patched to match.
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import cena_plotstyle  # noqa  (sets pdf.fonttype=42)
from astropy.table import Table

cat = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog/cenA_catalog_paper.fits")
P = Table.read("pk14_hr.fits")
assert len(P) == len(cat), "posterior table length differs from the catalogue"
assert np.allclose(np.asarray(P["RA"], float), np.asarray(cat["RA"], float)), \
    "posterior table is not in catalogue order"

qual = np.array([q.decode() if isinstance(q, bytes) else str(q) for q in cat["QUALITY"]])
good = qual == "good"
lam = np.asarray(P["LAM_P1"], float)
hr = np.asarray(P["HR_P1"], float)
lo = np.asarray(P["HPDLO_P1"], float)
hi = np.asarray(P["HPDHI_P1"], float)
yerr = np.vstack([np.clip(hr - lo, 0, None), np.clip(hi - hr, 0, None)])

fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.errorbar(lam, hr, yerr=yerr, fmt="none", ecolor="0.6", elinewidth=0.6, alpha=0.5, zorder=1)
sc = ax.scatter(lam[good], hr[good], c=hr[good], cmap="Spectral_r", vmin=-1, vmax=1,
                s=70, edgecolors="k", linewidths=0.5, zorder=3, label=f"good ({good.sum()})")
ax.scatter(lam[~good], hr[~good], c=hr[~good], cmap="Spectral_r", vmin=-1, vmax=1,
           s=42, marker="^", edgecolors="0.3", linewidths=0.4, alpha=0.85, zorder=2,
           label=f"marginal ({(~good).sum()})")
ax.axhline(0, color="k", lw=0.7, ls=":", alpha=0.7)
# Locus of an unabsorbed Gamma=1.7 power law seen through the Galactic column
# toward Cen A, folded through the aperture-corrected ACIS-I response
# (work/hr_vs_nh.py); same aperture frame as the plotted intensities.
ax.axhline(-0.284, color="#1f6f8b", lw=0.9, ls="-.", alpha=0.9, zorder=1)
ax.text(0.995, -0.284 + 0.015, r"unabsorbed $\Gamma=1.7$",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=7, color="#1f6f8b")
for thr in (0.3, 0.8):
    ax.axhline(thr, color="0.35", lw=0.8, ls="--", alpha=0.9, zorder=1)
    ax.text(0.995, thr + 0.015, f"{thr}", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color="0.35")
ax.set_xscale("log")
ax.set_xlabel(r"Aperture intensity $\lambda_S+\lambda_H$ (0.5$-$7 keV counts)")
ax.set_ylabel("HR $= (H-S)/(H+S)$")
ax.set_ylim(-1.05, 1.05)
ax.set_title("Cen A X-ray sources: hardness ratio")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("hardness ratio")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout()
out = "cena_hr_diagram_PK14.pdf"
fig.savefig(out); plt.close(fig)
print(f"saved {out};  good={good.sum()} marginal={(~good).sum()}  "
      f"median HR={np.median(hr):+.3f}  lambda range {lam.min():.2f}-{lam.max():.1f}")

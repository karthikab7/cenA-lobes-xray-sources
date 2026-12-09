"""Figure 2: hardness ratio vs posterior aperture intensity, stable-review version.

Changes from the 2026-09-18 version:
  * the plotted boundaries are the response-derived ones actually used in the
    text -- the unabsorbed Gamma=1.7 locus and the N_H = 1e22 cm^-2 locus --
    instead of the inherited 0.3/0.8 colour-scheme values;
  * every line drawn is named in the caption and vice versa.
HR and its 68% HPD interval come from the adopted background-marginalised
posterior (work/pk14_hr.fits, variant P1); the abscissa is the posterior median
aperture intensity lambda_S + lambda_H, which is strictly positive.
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import cena_plotstyle  # noqa  (pdf.fonttype=42)
from astropy.table import Table

KA = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/out"
P = Table.read(f"{KA}/pk14_hr_mixture.fits")
b = np.load("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/hr_bins.npz")
HR_UNABS, HR_22 = float(b["HR_unabs"]), float(b["HR_22"])

q = np.array([str(x).strip().strip("b'") for x in P["QUALITY"]])
good = q == "good"
lam = np.asarray(P["LAM_P1"], float)
hr = np.asarray(P["HR_P1"], float)
lo = np.asarray(P["HPDLO_P1"], float)
hi = np.asarray(P["HPDHI_P1"], float)
yerr = np.vstack([np.clip(hr-lo, 0, None), np.clip(hi-hr, 0, None)])

fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.errorbar(lam, hr, yerr=yerr, fmt="none", ecolor="0.6", elinewidth=0.6,
            alpha=0.5, zorder=1)
sc = ax.scatter(lam[good], hr[good], c=hr[good], cmap="Spectral_r", vmin=-1, vmax=1,
                s=70, edgecolors="k", linewidths=0.5, zorder=3,
                label=f"good ({int(good.sum())})")
ax.scatter(lam[~good], hr[~good], c=hr[~good], cmap="Spectral_r", vmin=-1, vmax=1,
           s=42, marker="^", edgecolors="0.3", linewidths=0.4, alpha=0.85, zorder=2,
           label=f"marginal ({int((~good).sum())})")

ax.axhline(HR_UNABS, color="#1f6f8b", lw=1.1, ls="-.", zorder=1)
ax.text(0.995, HR_UNABS+0.02, r"unabsorbed $\Gamma=1.7$", fontsize=7.5,
        color="#1f6f8b", ha="right", va="bottom", transform=ax.get_yaxis_transform())
ax.axhline(HR_22, color="#a8492a", lw=1.1, ls="--", zorder=1)
ax.text(0.995, HR_22+0.02, r"$N_{\rm H}=10^{22}\,$cm$^{-2}$", fontsize=7.5,
        color="#a8492a", ha="right", va="bottom", transform=ax.get_yaxis_transform())

ax.set_xscale("log")
ax.set_xlabel(r"Aperture intensity $\lambda_S+\lambda_H$ (0.5$-$7 keV counts)")
ax.set_ylabel(r"HR $=(\lambda_H-\lambda_S)/(\lambda_H+\lambda_S)$")
ax.set_ylim(-1.05, 1.05)
ax.set_title("Cen A lobe fields: hardness ratio")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("hardness ratio")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(f"{KA}/cena_hr_diagram.pdf")
plt.close(fig)
n_un = int((hr < HR_UNABS).sum()); n_mid = int(((hr >= HR_UNABS) & (hr < HR_22)).sum())
print(f"saved cena_hr_diagram_stable.pdf; boundaries {HR_UNABS:+.3f} / {HR_22:+.3f}")
print(f"  census: {n_un} below the unabsorbed locus, {n_mid} between, "
      f"{len(hr)-n_un-n_mid} above 1e22; median HR {np.median(hr):+.3f}")

#!/usr/bin/env python3
"""Fig. 3: hardness ratio vs aperture intensity. Same data as review_fixes_2026-11-06/scripts/fig3_hr_diagram_v4.py
(pk14_hr_mixture.fits, variant P1; boundaries from hr_bins.npz); restyled 19 Nov 2026: printed size, no title,
no HR colour bar (colour repeated the y axis), good/marginal by symbol."""
import sys, numpy as np
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
import matplotlib.pyplot as plt
from astropy.table import Table
KA = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/out"
OUT = "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/manuscript/cena_hr_diagram.pdf"
P = Table.read(f"{KA}/pk14_hr_mixture.fits")
b = np.load("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/hr_bins.npz")
HR_UNABS, HR_22 = float(b["HR_unabs"]), float(b["HR_22"])
q = np.array([str(x).strip().strip("b'") for x in P["QUALITY"]]); good = q == "good"
lam, hr = np.asarray(P["LAM_P1"], float), np.asarray(P["HR_P1"], float)
lo, hi = np.asarray(P["HPDLO_P1"], float), np.asarray(P["HPDHI_P1"], float)
yerr = np.vstack([np.clip(hr - lo, 0, None), np.clip(hi - hr, 0, None)])

fig, ax = plt.subplots(figsize=(COL, 0.78 * COL))
for m, kw in ((~good, dict(fmt="^", ms=2.6, mfc="white", mec=GREY, mew=0.6, ecolor="0.8",
                            label=f"marginal ({int((~good).sum())})")),
              (good, dict(fmt="o", ms=2.6, mfc=BLUE, mec=BLUE, mew=0, ecolor="0.7",
                          label=f"good ({int(good.sum())})"))):
    ax.errorbar(lam[m], hr[m], yerr=yerr[:, m], elinewidth=0.4, **kw)
for y, ls, c, txt in ((HR_UNABS, "-.", GREEN, r"unabsorbed, $\Gamma=1.7$"),
                      (HR_22, "--", VERMILION, r"$N_{\rm H}=10^{22}$ cm$^{-2}$")):
    ax.axhline(y, color=c, ls=ls, lw=0.8, zorder=0)
    ax.text(0.98, y + 0.025, txt, color=c, fontsize=6.5, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())
ax.set_xscale("log"); ax.set_ylim(-1.08, 1.32); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_xlabel(r"$\lambda_S+\lambda_H$ (0.5$-$7 keV counts)")
ax.set_ylabel(r"HR $=(\lambda_H-\lambda_S)/(\lambda_H+\lambda_S)$")
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], loc="upper right", ncol=2, columnspacing=1.0, handletextpad=0.3)
fig.savefig(OUT); plt.close(fig)
print("wrote", OUT, "| boundaries", round(HR_UNABS, 3), round(HR_22, 3), "| median HR", round(float(np.median(hr)), 3))

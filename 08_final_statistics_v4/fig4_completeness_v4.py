#!/usr/bin/env python3
"""Fig. 4 (v4): injection-recovery fractions with the analytic model of Eqs. (2)-(4), aperture
background computed with the aperture area in pixels. The curve of the analytic model as first coded
(aperture area in arcsec^2, so 4.1x too little background) is dropped: it is not used anywhere.
Same data and plotting as followup_tests_2026-10-09/scripts/plot_injection.py."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table
t = Table.read("/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/injection/recovery_vs_flux.csv", format="ascii.csv")
fig, ax = plt.subplots(figsize=(5, 3.6))
n = np.asarray(t["N"], float)
for col, lab, st in (("P_rec", "injections: detected", "o-"), ("P_good", "injections: detected + good", "s-"),
                     ("P_sel_ref", "injections: + measured flux $>S_{\\rm ref}$", "^-")):
    p = np.asarray(t[col]); e = np.sqrt(p*(1-p)/n)
    ax.errorbar(t["S_c"], p, yerr=e, fmt=st, ms=4, lw=1, label=lab)
ax.plot(t["S_c"], t["sel_fix"], "k--", lw=1.1, label="analytic model, Eqs. (2)-(4)")
ax.set_xscale("log"); ax.set_xlabel("true $0.5$-$2$ keV flux, common scale (erg cm$^{-2}$ s$^{-1}$)")
ax.set_ylabel("fraction"); ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig("/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/out/cena_completeness.pdf")
print("bins", len(t), "S_c range", float(np.min(t["S_c"])), float(np.max(t["S_c"])), "N per bin", n.tolist())

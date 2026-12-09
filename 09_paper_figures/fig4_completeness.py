#!/usr/bin/env python3
"""Fig. 4: injection-recovery fractions and the analytic model. Same data as
review_fixes_2026-11-06/scripts/fig4_completeness_v4.py (followup_tests_2026-10-09/injection/recovery_vs_flux.csv);
restyled 19 Nov 2026."""
import sys, numpy as np
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
import matplotlib.pyplot as plt
from astropy.table import Table
OUT = "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/manuscript/cena_completeness.pdf"
t = Table.read("/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/injection/recovery_vs_flux.csv", format="ascii.csv")
n, S = np.asarray(t["N"], float), np.asarray(t["S_c"], float)
fig, ax = plt.subplots(figsize=(COL, 0.70 * COL))
for col, lab, mk, c in (("P_rec", "detected", "o", BLUE), ("P_good", "detected and good", "s", ORANGE),
                        ("P_sel_ref", r"and measured flux $>S_{\rm ref}$", "^", GREEN)):
    p = np.asarray(t[col]); e = np.sqrt(p * (1 - p) / n)
    ax.errorbar(S, p, yerr=e, fmt=mk + "-", color=c, ms=3, lw=0.9, elinewidth=0.6, label=lab)
ax.plot(S, t["sel_fix"], "--", color=BLACK, lw=0.9, label="analytic model, Eqs. (2)$-$(4)")
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel(r"true $S_{0.5-2}$ (erg cm$^{-2}$ s$^{-1}$, common scale)")
ax.set_ylabel("fraction of injected sources")
ax.legend(loc="upper left")
fig.savefig(OUT); plt.close(fig); print("wrote", OUT, "bins", len(t))

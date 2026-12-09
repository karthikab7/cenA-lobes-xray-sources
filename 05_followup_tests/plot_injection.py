#!/usr/bin/env python3
"""Recovery fraction vs true flux (common scale): measured vs the paper's analytic model
(as coded, and with the aperture-background units fixed)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table
t = Table.read("injection/recovery_vs_flux.csv", format="ascii.csv")
fig, ax = plt.subplots(figsize=(5, 3.6))
n = np.asarray(t["N"], float)
for col, lab, st in (("P_rec", "measured: detected", "o-"), ("P_good", "measured: detected + good", "s-"),
                     ("P_sel_ref", "measured: + flux above $S_{\\rm ref}$", "^-")):
    p = np.asarray(t[col]); e = np.sqrt(p*(1-p)/n)
    ax.errorbar(t["S_c"], p, yerr=e, fmt=st, ms=4, lw=1, label=lab)
ax.plot(t["S_c"], t["sel_bug"], "k--", lw=1, label="analytic model (as in paper)")
ax.plot(t["S_c"], t["sel_fix"], "k:", lw=1.2, label="analytic model (units fixed)")
ax.set_xscale("log"); ax.set_xlabel("injected $0.5$-$2$ keV flux, common scale (erg cm$^{-2}$ s$^{-1}$)")
ax.set_ylabel("fraction"); ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig("injection/recovery_vs_flux.pdf"); print("saved injection/recovery_vs_flux.pdf")

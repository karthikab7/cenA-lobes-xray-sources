"""Figure 6: completeness-corrected logN-logS, stable-review version.

Fixes the code/caption disagreements found in the audit:
  * the reporting threshold is actually applied (the curve starts at S_ref, the
    flux at which the selection function covers 50% of the footprint) and is
    drawn as a vertical line;
  * the shaded band is a genuine bootstrap on the data, not +-30% on the model;
  * the curve, the threshold and the comparison all use the SAME common flux
    scale (corrected to Moretti's Galactic column).
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import cena_plotstyle  # noqa
d = np.load("final_common_scale.npz")
S, N, lo, hi = d["S"], d["N"], d["lo"], d["hi"]
S_ref, area = float(d["S_ref"]), float(d["area"])
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda x: M_N0*(2e-15)**M_a1/(x**M_a1 + M_S0**(M_a1-M_a2)*x**M_a2)

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.fill_between(S, lo, hi, step="post", color="navy", alpha=0.20, lw=0,
                label="bootstrap 68%")
ax.step(S, N, where="post", color="navy", lw=1.8,
        label=f"Cen A lobe fields, corrected ({len(S)})")
raw = np.arange(1, len(S)+1)/area
ax.step(S, raw, where="post", color="steelblue", lw=1.0, ls=":",
        label="raw / geometric area")
xx = np.logspace(np.log10(S_ref*0.9), np.log10(S.max()*1.6), 200)
ax.plot(xx, moretti(xx), "r--", lw=1.4, label="Moretti et al. (2003)")
ax.axvline(S_ref, color="0.35", lw=1.0, ls="-.")
ax.text(S_ref*1.06, ax.get_ylim()[0] if False else 3, r"$S_{\rm ref}$ (50% coverage)",
        rotation=90, fontsize=7.5, color="0.35", va="bottom")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(S_ref*0.75, S.max()*2)
ax.set_xlabel(r"$S_{0.5-2}$ (erg s$^{-1}$ cm$^{-2}$, common scale)")
ax.set_ylabel(r"$N(>S)$ (deg$^{-2}$)")
ax.set_title("Cen A lobe-field source counts")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("cena_lognlogs_stable.pdf"); plt.close(fig)
print(f"saved cena_lognlogs_stable.pdf; {len(S)} sources above S_ref={S_ref:.2e}")
print(f"  ratio to Moretti at 1e-14: "
      f"{N[int(np.searchsorted(-S,-1e-14,side='right'))-1]/moretti(1e-14):.2f}")

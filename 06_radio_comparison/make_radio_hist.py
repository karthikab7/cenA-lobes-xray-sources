"""Fig. (radio histogram) for the revised paper: 1.4 GHz brightness at the good-source positions vs
random positions from the off-axis-preserving rotation null.
Usage: python make_radio_hist.py [TAG TEST]   default: atca1400_hp12_rotate_bilinear diffuse
(the ATCA image of Feain et al. 2011 with compact sources median-filtered out; the reviewed
version used parkes1400_hp5_rotate_bilinear total).
Same style as reanalysis_2026-10-08/scripts/radio_correlation.py, which made the reviewed figure."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/hashirama/research/scripts")
try:
    import cena_plotstyle  # noqa
except Exception:
    pass
TAG, TEST = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("atca1400_hp12_rotate_bilinear", "diffuse")
d = np.load(f"out/{TAG}_{TEST}.npz"); s, r = d["src"], d["rand"]
j = json.load(open(f"out/{TAG}.json"))["tests"][TEST]
bins = np.linspace(min(0, r.min()), max(np.percentile(r, 99.5), s.max()) * 1.02, 30)
fig, ax = plt.subplots(figsize=(4.2, 3.3))
ax.hist(r, bins=bins, density=True, color="0.75", label="random (same off-axis angles)")
ax.hist(s, bins=bins, density=True, histtype="step", lw=1.6, color="#04064C",
        label=f"X-ray sources ({len(s)})")
ax.axvline(np.median(s), color="#04064C", ls="--", lw=1)
ax.axvline(np.median(r), color="0.4", ls=":", lw=1)
ax.text(0.97, 0.62, f"Mann-Whitney $p$={j['p_mannwhitney_greater']:.2f}\nmedian ratio = {np.median(s) / np.median(r):.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7, bbox=dict(fc="white", ec="0.6", lw=0.5))
ax.set_xlabel("1.4 GHz surface brightness (Jy beam$^{-1}$)"); ax.set_ylabel("normalised density")
ax.legend(fontsize=7, loc="upper right"); fig.tight_layout()
out = "../manuscript/cena_radio_hist.pdf"; fig.savefig(out); print("saved", out, j)

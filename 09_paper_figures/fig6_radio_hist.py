#!/usr/bin/env python3
"""Fig. 6: 1.4 GHz brightness (ATCA, compact sources removed) at the good-source positions and at the
rotation-null random positions. Same data as referee_revision_v3_2026-10-29/radio_analysis/make_radio_hist.py
(out/atca1400_hp12_rotate_bilinear_diffuse.npz and .json); restyled 19 Nov 2026."""
import sys, json, numpy as np
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
import matplotlib.pyplot as plt
RA = "/home/hashirama/research/paper1_cenA/referee_revision_v3_2026-10-29/radio_analysis/out"
OUT = "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/manuscript/cena_radio_hist.pdf"
TAG, TEST = "atca1400_hp12_rotate_bilinear", "diffuse"
d = np.load(f"{RA}/{TAG}_{TEST}.npz"); s, r = d["src"] * 1e3, d["rand"] * 1e3      # mJy/beam
j = json.load(open(f"{RA}/{TAG}.json"))["tests"][TEST]
bins = np.linspace(min(0, r.min()), max(np.percentile(r, 99.5), s.max()) * 1.02, 30)
fig, ax = plt.subplots(figsize=(0.37 * TEXTWIDTH, 0.78 * 0.37 * TEXTWIDTH))
ax.hist(r, bins=bins, density=True, color="0.82", label="random positions")
ax.hist(s, bins=bins, density=True, histtype="step", lw=1.0, color=BLUE, label=f"X-ray sources ({len(s)})")
ax.axvline(np.median(s), color=BLUE, ls="--", lw=0.8)
ax.axvline(np.median(r), color="0.35", ls=":", lw=0.8)
ax.text(0.96, 0.70, f"$p={j['p_mannwhitney_greater']:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7)
ax.set_xlabel(r"1.4 GHz brightness (mJy beam$^{-1}$)"); ax.set_ylabel("normalised density")
ax.set_yticks([])
ax.legend(loc="upper right", fontsize=6.5)
fig.savefig(OUT); plt.close(fig)
print("wrote", OUT, "| p", round(j["p_mannwhitney_greater"], 3), "| median ratio", round(float(np.median(s) / np.median(r)), 3))

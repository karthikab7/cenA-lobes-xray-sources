"""Shared publication style for the Cen A figures: seaborn-based, colourful,
but with A&A/ApJ polish (serif math, inward ticks) and 300 dpi.
Import at the top of each figure script:  import cena_plotstyle  # noqa
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import seaborn as sns

# colourful, readable base
sns.set_theme(context="paper", style="ticks", palette="colorblind", font="serif")

mpl.rcParams.update({
    "mathtext.fontset": "stix",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "legend.frameon": True, "legend.framealpha": 0.85,
    "axes.linewidth": 1.1, "axes.edgecolor": "0.2",
    "lines.linewidth": 1.8, "lines.markersize": 6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.minor.size": 3, "ytick.minor.size": 3,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    # arXiv-safe embedded fonts (no Type 3)
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# a vivid diverging map for hardness ratio (blue=soft -> red=hard)
HR_CMAP = "Spectral_r"

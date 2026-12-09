"""House style for the Cen A figures (second revision, 19 Nov 2026).

Figures are drawn at the size they are printed (no rescaling in LaTeX), so the font sizes below are
the printed sizes. Text is in Computer Modern (cmr10 + cm maths), the body font of the paper
(LaTeX rendering would need cm-super, not installed). Colours are the
Okabe & Ito (2008) colour-blind-safe set. Import before creating any figure:
    sys.path.insert(0, <this dir>); from aa_style import *
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl

CM = 1 / 2.54
TEXTWIDTH = 17.0 * CM          # A&A full width
COL = 0.46 * TEXTWIDTH          # width used for the one-column figures in the paper (0.46\textwidth)

# Okabe & Ito palette
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILION, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")
GREY = "0.55"
HR_CMAP = "RdYlBu_r"           # diverging, soft (blue) -> hard (red)

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3,
    "patch.linewidth": 0.6, "errorbar.capsize": 0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.4,
    "legend.labelspacing": 0.3,
    "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
    "pdf.fonttype": 42, "image.interpolation": "nearest",
})

# cmr10 maps the unicode degree sign to the "fl" ligature: for WCSAxes Dec labels use
#   coord.set_separator((r"$^\circ$", r"$'$", r"$''$"))

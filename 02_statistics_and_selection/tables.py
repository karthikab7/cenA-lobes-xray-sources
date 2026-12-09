"""Regenerate tab_sampleflow, tab_cxbmodels and tab_hrcensus for the stable review."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy.stats import poisson
import selection as SEL

PAPER = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/paper"
d = np.load("final_common_scale.npz")
R = float(d["R"]); S_ref = float(d["S_ref"])
SEL.K_S = SEL.K_S*R
N_obs, N_star, N_agn, N_cxb = int(d["N_obs"]), int(d["N_star"]), int(d["N_agn"]), float(d["N_exp"])
SIG = float(d["sig"])

def marg_UL(nobs, ncxb, nstar, sig, CL=0.90, nmax=160):
    dd = np.linspace(-0.9, 0.9, 721); wd = np.exp(-0.5*(dd/sig)**2)
    nl = np.linspace(0, nmax, 6001); post = np.zeros_like(nl)
    for dj, wj in zip(dd, wd):
        post += wj*poisson.pmf(nobs, np.clip(ncxb*(1+dj) + nstar + nl, 1e-9, None))
    post /= np.trapezoid(post, nl); c = np.cumsum(post); c /= c[-1]
    return float(nl[np.searchsorted(c, CL)])

# ---- tab_cxbmodels ----------------------------------------------------------
S2 = np.logspace(np.log10(S_ref), -12.0, 150)
Om = SEL.Omega(S2)
def nexp(N0=6150.0, a1=1.82, a2=0.60, S0=1.48e-14):
    m = lambda S: N0*(2e-15)**a1/(S**a1 + S0**(a1-a2)*S**a2)
    return float(np.trapezoid(-np.gradient(m(S2), S2)*Om, S2))

models = [("Moretti (2003), fiducial", dict()),
          ("normalisation $-15\\%$", dict(N0=6150*0.85)),
          ("normalisation $+15\\%$", dict(N0=6150*1.15)),
          ("faint slope $a_2{=}0.70$", dict(a2=0.70)),
          ("faint slope $a_2{=}0.50$", dict(a2=0.50))]
rows = []
for lab, kw in models:
    ne = nexp(**kw)
    z = (N_agn - ne)/np.sqrt(ne + (SIG*ne)**2)
    rows.append((lab, ne, N_agn-ne, z, marg_UL(N_obs, ne, N_star, SIG)))
    print(f"  {lab:28s} N_exp={ne:6.1f} diff={N_agn-ne:+6.1f} z={z:+.1f} UL<{rows[-1][4]:.0f}")
with open(f"{PAPER}/tab_cxbmodels.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write("\\caption{Sensitivity of the count comparison to the assumed CXB soft-band "
             "count model, all evaluated above $S_{\\rm ref}$ on the common flux scale "
             "(Sect.~\\ref{sec:lognlogs}).  $N_{\\rm exp}$ is the model folded through the "
             "selection function; the difference is $N_{\\rm AGN}-N_{\\rm exp}$ with "
             f"$N_{{\\rm AGN}}={N_agn}$; $z$ includes the {100*SIG:.0f}\\% systematic on "
             "$N_{\\rm exp}$; UL is the $90\\%$ marginalised limit on $N_{\\rm lobe}$.}\n")
    fh.write("\\label{tab:cxbmodels}\n\\begin{tabular}{@{}lrrrc@{}}\n\\toprule\n")
    fh.write("CXB count model & $N_{\\rm exp}$ & difference & $z$ & UL$_{90}$ \\\\\n\\midrule\n")
    for lab, ne, diff, z, ul in rows:
        fh.write(f"{lab} & {ne:.1f} & ${diff:+.1f}$ & ${z:+.1f}$ & $<{ul:.0f}$ \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("wrote tab_cxbmodels.tex")

# ---- tab_sampleflow ---------------------------------------------------------
cat = Table.read("cat_matched.fits")
F = np.asarray(cat["fsoft"], float)*R
good = np.asarray(cat["good"], bool); star = np.asarray(cat["star"], bool)
fin = np.isfinite(F) & (F > 0)
n_good_flux = int((good & fin).sum())
with open(f"{PAPER}/tab_sampleflow.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write("\\caption{Sample flow from raw detection to the counts analysis.  The last "
             "block is the matched sample: the flux interval, area, quality cut and star "
             "removal used on both sides of the comparison in Sect.~\\ref{sec:constraints}.}\n")
    fh.write("\\label{tab:sampleflow}\n\\begin{tabular}{@{}p{0.80\\linewidth}r@{}}\n\\toprule\n")
    fh.write("Stage & Number \\\\\n\\midrule\n")
    # 2026-10-08: stage counts come from the pipeline, not hard-coded values
    import json
    FL = json.load(open("../cenA/sources/sample_flow_merge.json"))
    n_conf, n_good = len(cat), int(good.sum())
    fh.write(f"\\texttt{{wavdetect}} detections (4 bands, 5 fields) & {FL['raw']} \\\\\n")
    fh.write(f"With \\texttt{{NET\\_COUNTS}}\\,$\\geq5$ and \\texttt{{SRC\\_SIGNIFICANCE}}\\,$\\geq3.3$ & {FL['after_cuts']} \\\\\n")
    fh.write(f"After merging duplicates ($<\\max[2'',R_{{90}}/2]$) & {FL['after_nucleus']} \\\\\n")
    fh.write(f"After photometric confirmation (gross broad ct $\\geq1$) & \\textbf{{{n_conf}}} \\\\\n")
    fh.write(f"\\quad ``good'' (broad $N_{{\\rm net}}\\geq5$ and signif $\\geq3$) & {n_good} \\\\\n")
    fh.write(f"\\quad with $F_{{0.5-2}}>0$ & {n_good_flux} \\\\\n")
    fh.write("\\midrule\n")
    fh.write(f"\\quad above $S_{{\\rm ref}}$ (matched sample) & \\textbf{{{N_obs}}} \\\\\n")
    fh.write(f"\\qquad foreground stars & {N_star} \\\\\n")
    fh.write(f"\\qquad AGN-candidate detections & {N_agn} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(f"wrote tab_sampleflow.tex (good+flux {n_good_flux}, matched {N_obs})")

# ---- tab_hrcensus -----------------------------------------------------------
# 2026-10-08: computed crossing fraction, and a column for the good sample
b = np.load("hr_bins.npz")
H0, H22 = float(b["HR_unabs"]), float(b["HR_22"])
P = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/pk14_hr.fits")
hr = np.asarray(P["HR_P1"], float); n = len(hr)
gd = np.array([str(x).strip() for x in P["QUALITY"]]) == "good"; ng = int(gd.sum())
lo, hi = np.asarray(P["HPDLO_P1"], float), np.asarray(P["HPDHI_P1"], float)
xfrac = np.mean(((lo < H0) & (hi > H0)) | ((lo < H22) & (hi > H22)))
def cnt(h):
    return [int((h < H0).sum()), int(((h >= H0) & (h < H22)).sum()), int((h >= H22).sum())]
c, cg = cnt(hr), cnt(hr[gd])
with open(f"{PAPER}/tab_hrcensus.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write(f"\\caption{{Hardness-ratio distribution of the {n} vetted sources and of the "
             f"{ng} good ones (background-marginalised posterior medians, Appendix~\\ref{{app:hr}}). "
             "Bin edges are response-folded for $\\Gamma=1.7$ behind the Galactic column "
             f"(Sect.~\\ref{{sec:hr}}). A population split: the $68\\%$ interval of "
             f"${100*xfrac:.0f}\\%$ of sources crosses an edge.}}\n")
    fh.write("\\label{tab:hrcensus}\n\\begin{tabular}{@{}l@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}l@{}}\n\\toprule\n")
    fh.write("Bin & HR & All & Good & $\\NH$ \\\\\n\\midrule\n")
    rowsd = [("None", f"$<{H0:+.2f}$", "Galactic only"),
             ("Mild", f"${H0:+.2f}$ to ${H22:+.2f}$", "$\\leq10^{22}$\\,cm$^{-2}$"),
             ("Absorbed", f"$\\geq{H22:+.2f}$", "$>10^{22}$\\,cm$^{-2}$")]
    for k, (nm, rg, nh) in enumerate(rowsd):
        fh.write(f"{nm} & {rg} & {c[k]} ({100*c[k]/n:.0f}\\%) & {cg[k]} ({100*cg[k]/ng:.0f}\\%) & {nh} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(f"wrote tab_hrcensus.tex (all {c}, good {cg}, crossing {100*xfrac:.0f}%)")

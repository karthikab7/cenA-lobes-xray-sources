"""Every HR number quoted in the manuscript, from the exact-mixture posteriors (out/pk14_hr_mixture.fits).
Writes out/tab_hrcensus.tex and out/tab_hrvariants_rows.tex."""
import io, contextlib, sys, json
import numpy as np
from astropy.table import Table
from scipy.optimize import brentq
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
with contextlib.redirect_stdout(io.StringIO()):
    import hr_vs_nh as H
b = np.load("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/hr_bins.npz")
H0, H22 = float(b["HR_unabs"]), float(b["HR_22"])
P = Table.read("out/pk14_hr_mixture.fits"); n = len(P)
gd = np.array([str(x).strip() for x in P["QUALITY"]]) == "good"; ng = int(gd.sum())
hr = np.asarray(P["HR_P1"]); lo, hi = np.asarray(P["HPDLO_P1"]), np.asarray(P["HPDHI_P1"])
cnt = lambda h: [int((h < H0).sum()), int(((h >= H0) & (h < H22)).sum()), int((h >= H22).sum())]
c, cg = cnt(hr), cnt(hr[gd]); xfrac = np.mean(((lo < H0) & (hi > H0)) | ((lo < H22) & (hi > H22)))
med = float(np.median(hr)); nh_med = 1e22*10**brentq(lambda z: H.HR(0.084 + 10**z, 1.7) - med, -3, 1.5)
R = dict(edges=(H0, H22), median=med, nh_median=nh_med, census=c, census_good=cg, cross=float(xfrac),
         frac=[x/n for x in c], frac_good=[x/ng for x in cg], below22=(c[0]+c[1])/n)
hw = 0.5*(hi - lo); et = 0.5*(np.asarray(P["HI_P1"]) - np.asarray(P["LO_P1"]))
R["hw_good"], R["hw_marg"] = float(np.median(hw[gd])), float(np.median(hw[~gd])); R["hpd_narrower"] = int((hw < et).sum())
mo = np.abs(np.asarray(P["MODE_P1"]) - hr) > 0.1; R["mode_marg"], R["mode_good"] = float(mo[~gd].mean()), float(mo[gd].mean())
R["lam_over_net"] = float(np.median(np.asarray(P["LAM_P1"])/np.asarray(P["NET_broad"], float)))
P0 = np.asarray(P["HR_P0"]); rows = []
for v, lab in (("P0", "Fixed bkg.\\tablefootmark{a}"), ("P1", "\\textbf{Adopted}\\tablefootmark{b}"),
               ("P2", "$\\gamma=0$\\tablefootmark{c}"), ("P3", "Flat priors\\tablefootmark{d}"),
               ("P4", "PSF-corr.\\ frame\\tablefootmark{e}")):
    h = np.asarray(P[f"HR_{v}"]); d = np.abs(h - P0); cc = cnt(h)
    R[f"var_{v}"] = dict(median=float(np.median(h)), dmed=float(np.median(d)), dmax=float(d.max()), census=cc)
    s = "---     & ---    " if v == "P0" else f"${np.median(d):.3f}$ & ${d.max():.2f}$ "
    rows.append(f"{lab:34s}& ${np.median(h):+.3f}$ & {s} & {cc[0]}/{cc[1]}/{cc[2]} \\\\")
R["cross_unabs"] = int(((P0 < H0) != (hr < H0)).sum()); R["cross_22"] = int(((P0 < H22) != (hr < H22)).sum())
open("out/tab_hrvariants_rows.tex", "w").write("\n".join(rows) + "\n")
with open("out/tab_hrcensus.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write(f"\\caption{{Hardness-ratio distribution of the {n} vetted sources and of the "
             f"{ng} good ones (background-marginalised posterior medians, Appendix~\\ref{{app:hr}}). "
             "Bin edges are response-folded for $\\Gamma=1.7$ behind the Galactic column "
             f"(Sect.~\\ref{{sec:hr}}). A population split: the $68\\%$ interval of "
             f"${100*xfrac:.0f}\\%$ of sources crosses an edge.}}\n")
    fh.write("\\label{tab:hrcensus}\n\\begin{tabular}{@{}l@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}l@{}}\n\\toprule\n")
    fh.write("Bin & HR & All & Good & $\\NH$ \\\\\n\\midrule\n")
    for k, (nm, rg, nh) in enumerate([("None", f"$<{H0:+.2f}$", "Galactic only"),
                                      ("Mild", f"${H0:+.2f}$ to ${H22:+.2f}$", "$\\leq10^{22}$\\,cm$^{-2}$"),
                                      ("Absorbed", f"$\\geq{H22:+.2f}$", "$>10^{22}$\\,cm$^{-2}$")]):
        fh.write(f"{nm} & {rg} & {c[k]} ({100*c[k]/n:.0f}\\%) & {cg[k]} ({100*cg[k]/ng:.0f}\\%) & {nh} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
json.dump(R, open("out/hr_numbers_v4.json", "w"), indent=1)
print(json.dumps(R, indent=1)); print(open("out/tab_hrvariants_rows.tex").read())

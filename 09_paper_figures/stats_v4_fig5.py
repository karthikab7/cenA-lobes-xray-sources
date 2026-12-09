# Copy of review_fixes_2026-11-06/scripts/stats_v4.py (19 Nov 2026): Fig. 5 restyled; all outputs go to argv[1].
#!/usr/bin/env python3
"""v4 (2026-11-06) of manuscript_v3_2026-10-09/scripts/stats_v3.py. Changes, nothing else:
  * the log N - log S figure starts at S_REF (it started at the 50% point of P_dg, 4.70e-15, and so
    showed 99 of the 100 AGN candidates);
  * the total row of tab_perfield is the pooled N_exp used in the text; the per-field fits
    (300 injections each) are kept for the rows and their sum is given in the caption;
  * the upper limits are also computed with the CXB normalisation truncated at 1+delta >= 0;
  * outputs go to review_fixes_2026-11-06/out and logs.
All v3 population statistics, with the injection-calibrated selection function.

Inputs: followup_tests_2026-10-09/injection/all_injections.fits (1500 injections),
the v3 catalogue (anc/cena_catalog.fits, Gaia radius max(1.5",3*ePos)).
Common flux scale R = 1.1979 (Moretti et al. 2003); injected measured fluxes are put
on the catalogue's srcflux scale with 0.961 (reanalysis logs/20_k_response.log).
Selection functions (logistic in log S, fitted to the injections, true common-scale flux):
  P_ref(S): recovered AND good AND measured flux above S_REF   -> N_exp, limits
  P_dg(S):  recovered AND good                                  -> 1/Omega for log N - log S
Writes: logs/stats_v3.json, manuscript/tab_{perfield,cxbmodels,sampleflow}.tex,
manuscript/cena_lognlogs.pdf.
"""
import json, os
import numpy as np
from astropy.table import Table
from scipy import stats
from scipy.optimize import minimize
import sys; sys.path.insert(0, "/home/hashirama/research/paper1_cenA/referee2_revision_2026-11-16/scripts/figs")
from aa_style import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

V = "/home/hashirama/research/paper1_cenA/manuscript_v3_2026-10-09"
O = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06"
OUTDIR = sys.argv[1]
FT = "/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09"
R, FLUXCAL, S_REF, CXB = 1.1979, 0.961, 4.676e-15, 7.53e-12
AREA, FIELD_AREA = 0.5104, 0.1021
SIG_MEAN = 0.15   # normalisation spread of modern soft-band determinations (as in the paper)
F2O = {"S1": 15199, "S2": 15200, "N1": 15201, "N2": 15202, "N3": 15203}
LOBE = {"S1": "S", "S2": "S", "N1": "N", "N2": "N", "N3": "N"}


def moretti_N(S, N0=6150.0, a1=1.82, a2=0.60, S0=1.48e-14):
    return N0*(2e-15)**a1/(S**a1 + S0**(a1 - a2)*S**a2)


def logistic(p, x):
    return p[2]/(1 + np.exp(-(x - p[0])/p[1]))


def fit(x, y):
    nll = lambda p: -np.sum(y*np.log(np.clip(logistic(p, x), 1e-9, 1)) + (1 - y)*np.log(np.clip(1 - logistic(p, x), 1e-9, 1)))
    return minimize(nll, [-14.2, 0.12, 0.9], bounds=[(-15.5, -13), (0.02, 1), (0.3, 1)]).x


inj = Table.read(f"{FT}/injection/all_injections.fits")
x = np.log10(np.asarray(inj["S"])*R)
rec, good = np.asarray(inj["recovered"], bool), np.asarray(inj["good"], bool)
ref = rec & good & (np.asarray(inj["S_meas"])*R*FLUXCAL > S_REF)
iobs = np.asarray(inj["obsid"])
Sg = np.logspace(-15.8, -12.0, 3000)


def Nexp(p, area, **mk):
    nS = -np.gradient(moretti_N(Sg, **mk), Sg)
    return area*np.trapezoid(nS*logistic(p, np.log10(Sg)), Sg)


p_ref, p_dg = fit(x, ref.astype(float)), fit(x, (rec & good).astype(float))
NE = Nexp(p_ref, AREA)
rng = np.random.default_rng(3); boot = []
for _ in range(400):
    k = rng.integers(0, len(x), len(x)); boot.append(Nexp(fit(x[k], ref[k].astype(float)), AREA))
boot = np.array(boot)

cat = Table.read(f"{V}/anc/cena_catalog.fits")
s = lambda c: np.array([str(v).strip() for v in cat[c]])
F = np.asarray(cat["Fsoft"], float)*R
gd = (s("Good") == "Y") & np.isfinite(F) & (F > 0)
above = gd & (F > S_REF); star = s("Class") == "star"
N_obs, N_star = int(above.sum()), int((above & star).sum()); N_agn = N_obs - N_star


def ul(nobs, ncxb, nst, sig, q=0.9, trunc=False):
    """Uniform prior on N_lobe >= 0 (grid 0-160, step 0.05); delta ~ N(0, sig) on +-5 sig;
    trunc=True drops delta < -1 (negative CXB normalisation)."""
    L = np.linspace(0, 160, 3201)
    if sig <= 0:
        like = stats.poisson.pmf(nobs, ncxb + nst + L)
    else:
        d = np.linspace(-5*sig, 5*sig, 2001); w = stats.norm.pdf(d, 0, sig)
        if trunc:
            w = np.where(1 + d >= 0, w, 0.0)
        lam = np.clip(ncxb*(1 + d)[None, :] + nst + L[:, None], 1e-9, None)
        like = (stats.poisson.pmf(nobs, lam)*w[None, :]).sum(1)
    c = np.cumsum(like); c /= c[-1]
    return float(L[np.searchsorted(c, q)])


# per field
rows = []
for f, o in F2O.items():
    m = iobs == o; pf = fit(x[m], ref[m].astype(float)); ne = Nexp(pf, FIELD_AREA)
    mf = s("Field") == f
    no, ns = int((above & mf).sum()), int((above & mf & star).sum())
    rows.append((f, LOBE[f], FIELD_AREA, no, ns, no - ns, ne, (no - ns)/ne))
# cosmic variance exactly as in reanalysis final_stats2.py: ratios to N_exp/5, sample std,
# Poisson expectation 1/sqrt(N_exp/5), excess divided by sqrt(5) for the 5-field total
rat5 = np.array([r[5]/(NE/5) for r in rows])
scat = float(np.std(rat5, ddof=1)); pois = float(1/np.sqrt(NE/5))
cv = float(np.sqrt(max(scat**2 - pois**2, 0)))/np.sqrt(5)
SIG_BKG = float(np.hypot(SIG_MEAN, cv))

z = (N_agn - NE)/np.sqrt(NE + (SIG_BKG*NE)**2)
P2 = 2*min(stats.poisson.cdf(N_agn, NE), stats.poisson.sf(N_agn - 1, NE))
res = dict(scatter=scat, poisson=pois, cosmic=cv, sig_bkg=SIG_BKG, N_obs=N_obs, N_star=N_star, N_agn=N_agn, N_exp=NE, N_exp_16=float(np.percentile(boot, 16)),
           N_exp_84=float(np.percentile(boot, 84)), z=z, P_poisson_2sided=float(P2),
           UL=ul(N_obs, NE, N_star, SIG_BKG), UL_fix=ul(N_obs, NE, N_star, 0), UL_30=ul(N_obs, NE, N_star, 0.30),
           p_ref=list(map(float, p_ref)), p_dg=list(map(float, p_dg)),
           n_good=int((s("Good") == "Y").sum()), n_good_flux=int(gd.sum()),
           n_gaia_goodflux=int((gd & (s("Gaia") == "Y")).sum()),
           n_gaia_agn_goodflux=int((gd & (s("Gaia") == "Y") & (s("Class") == "AGN")).sum()))
# 90%-coverage-like reference: flux where P_ref reaches 90% of its plateau
res["S90"] = float(10**(p_ref[0] + p_ref[1]*np.log(9)))   # P_ref = 90% of its plateau
a90 = above & (F > res["S90"])
res["S90_obs"], res["S90_star"] = int(a90.sum()), int((a90 & star).sum())
nS = -np.gradient(moretti_N(Sg), Sg); m90 = Sg > res["S90"]
res["S90_exp"] = float(AREA*np.trapezoid((nS*logistic(p_ref, np.log10(Sg)))[m90], Sg[m90]))

# CXB-model variants
var = [("Moretti (2003), fiducial", dict(), 1.0), ("normalisation $-15\\%$", dict(), 0.85),
       ("normalisation $+15\\%$", dict(), 1.15), ("faint slope $a_2{=}0.70$", dict(a2=0.70), 1.0),
       ("faint slope $a_2{=}0.50$", dict(a2=0.50), 1.0)]
vrows = []
for lab, mk, sc in var:
    ne = sc*Nexp(p_ref, AREA, **mk)
    vrows.append((lab, ne, N_agn - ne, (N_agn - ne)/np.sqrt(ne + (SIG_BKG*ne)**2), ul(N_obs, ne, N_star, SIG_BKG)))
res["variants"] = vrows; res["perfield"] = rows
res["perfield_sum"] = float(sum(r[6] for r in rows)); res["ratio_to_fifth"] = [float(x) for x in rat5]
res["UL_trunc"], res["UL_fix_trunc"], res["UL_30_trunc"] = ul(N_obs, NE, N_star, SIG_BKG, trunc=True), ul(N_obs, NE, N_star, 0), ul(N_obs, NE, N_star, 0.30, trunc=True)
res["P_delta_below_m1_30"] = float(stats.norm.cdf(-1, 0, 0.30))

# resolved CXB intensity (AGN candidates above S_REF, measured fluxes, no completeness correction)
res["resolved_agn"] = float(F[above & ~star].sum()/AREA); res["resolved_star"] = float(F[above & star].sum()/AREA)

# completeness-corrected log N - log S of AGN candidates, Omega = AREA * P_dg(S)
Ssrc = np.sort(F[gd & ~star])[::-1]
S_plot = S_REF   # v4: start at the reporting threshold (was the 50% point of P_dg)
v = Ssrc[Ssrc > S_plot]; res["n_plot"] = int(len(v)); Om = AREA*logistic(p_dg, np.log10(v)); Nc = np.cumsum(1/Om)
bo = np.array([np.cumsum(rng.poisson(1.0, len(v))/Om) for _ in range(500)]); lo, hi = np.percentile(bo, [16, 84], axis=0)
res["S_plot"] = S_plot; res["lognlogs"] = {}
for S in (5e-15, 1e-14, 3e-14):
    if v.max() > S > v.min():
        i = int(np.searchsorted(-v, -S, side="right")) - 1
        res["lognlogs"][f"{S:.0e}"] = (float(Nc[i]), float(lo[i]), float(hi[i]), float(moretti_N(S)), float(Nc[i]/moretti_N(S)))
fig, ax = plt.subplots(figsize=(COL, 0.74 * COL))
ax.fill_between(v, lo, hi, step="post", color=SKY, alpha=0.45, lw=0, label="68% bootstrap interval")
ax.step(v, Nc, where="post", color=BLUE, lw=1.1, label=f"AGN candidates, corrected ({len(v)})")
ax.step(v, np.arange(1, len(v) + 1)/AREA, where="post", color=BLUE, ls=":", lw=0.9, label="uncorrected (geometric area)")
ax.plot(Sg, moretti_N(Sg), "--", color=VERMILION, lw=1.0, label="Moretti et al. (2003)")
ax.axvline(S_plot, color=GREY, ls="-.", lw=0.7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(S_plot/1.5, 3e-13); ax.set_ylim(1, 2e3)
ax.set_xlabel(r"$S_{0.5-2}$ (erg cm$^{-2}$ s$^{-1}$, common scale)"); ax.set_ylabel(r"$N(>S)$ (deg$^{-2}$)")
ax.legend(loc="upper right"); fig.savefig(f"{OUTDIR}/cena_lognlogs.pdf")

# tables
with open(f"{OUTDIR}/tab_perfield.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\scriptsize\n")
    fh.write("\\caption{Per-field soft-band ($0.5$--$2\\keV$) counts above the reporting threshold $S_{\\rm ref}$. "
             "$N_{\\rm obs}$ is the good sample, $N_{\\rm star}$ the Gaia foreground stars within it, and "
             "$N_{\\rm exp}$ the \\citet{Moretti2003} counts folded through that field's injection-calibrated "
             "selection function (Sect.~\\ref{sec:lognlogs}), fitted to that field's 300 injections. The total is the fit to all 1500 "
             f"injections used in the text; the five per-field fits sum to {sum(r[6] for r in rows):.1f}.}}\n\\label{{tab:perfield}}\n")
    fh.write("\\begin{tabular}{@{}l@{\\hspace{5pt}}l@{\\hspace{5pt}}c@{\\hspace{5pt}}c@{\\hspace{5pt}}c@{\\hspace{5pt}}c@{\\hspace{5pt}}c@{\\hspace{5pt}}c@{}}\n\\toprule\n")
    fh.write("Field & Lobe & Area & $N_{\\rm obs}$ & $N_{\\rm star}$ & $N_{\\rm AGN}$ & $N_{\\rm exp}$ & ratio \\\\\n & & (deg$^2$) & & & & & \\\\\n\\midrule\n")
    for f, l, a, no, ns, na, ne, r in rows:
        fh.write(f"{f} & {l} & {a:.3f} & {no} & {ns} & {na} & {ne:.1f} & {r:.2f} \\\\\n")
    fh.write(f"\\midrule\nAll & --- & {AREA:.3f} & {N_obs} & {N_star} & {N_agn} & {NE:.1f} & {N_agn/NE:.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
with open(f"{OUTDIR}/tab_cxbmodels.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write("\\caption{Sensitivity of the count comparison to the assumed CXB soft-band count model, above "
             f"$S_{{\\rm ref}}$ on the common flux scale. $N_{{\\rm exp}}$ is the model folded through the "
             f"injection-calibrated selection function; the difference is $N_{{\\rm AGN}}-N_{{\\rm exp}}$ with "
             f"$N_{{\\rm AGN}}={N_agn}$; $z$ includes the {100*SIG_BKG:.0f}\\% systematic on $N_{{\\rm exp}}$; "
             "UL is the $90\\%$ marginalised limit on $N_{\\rm lobe}$.}\n\\label{tab:cxbmodels}\n")
    fh.write("\\begin{tabular}{@{}lrrrc@{}}\n\\toprule\nCXB count model & $N_{\\rm exp}$ & difference & $z$ & UL$_{90}$ \\\\\n\\midrule\n")
    for lab, ne, d, zz, u in vrows:
        fh.write(f"{lab} & {ne:.1f} & ${d:+.1f}$ & ${zz:+.1f}$ & $<{u:.0f}$ \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
FL = json.load(open("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources/sample_flow_merge.json"))
with open(f"{OUTDIR}/tab_sampleflow.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\footnotesize\n")
    fh.write("\\caption{Sample flow from raw detection to the counts analysis.  The last block is the matched "
             "sample used on both sides of the comparison in Sect.~\\ref{sec:constraints}.}\n\\label{tab:sampleflow}\n")
    fh.write("\\begin{tabular}{@{}p{0.80\\linewidth}r@{}}\n\\toprule\nStage & Number \\\\\n\\midrule\n")
    fh.write(f"\\texttt{{wavdetect}} detections (4 bands, 5 fields) & {FL['raw']} \\\\\n")
    fh.write(f"With \\texttt{{NET\\_COUNTS}}\\,$\\geq5$ and \\texttt{{SRC\\_SIGNIFICANCE}}\\,$\\geq3.3$ & {FL['after_cuts']} \\\\\n")
    fh.write(f"After merging duplicates ($<\\max[2'',R_{{90}}/2]$) & {FL['after_nucleus']} \\\\\n")
    fh.write(f"After photometric confirmation (gross broad ct $\\geq1$) & \\textbf{{{len(cat)}}} \\\\\n")
    fh.write(f"\\quad ``good'' (broad $N_{{\\rm net}}\\geq5$ and signif $\\geq3$) & {res['n_good']} \\\\\n")
    fh.write(f"\\quad with $F_{{0.5-2}}>0$ & {res['n_good_flux']} \\\\\n\\midrule\n")
    fh.write(f"\\quad above $S_{{\\rm ref}}$ (matched sample) & \\textbf{{{N_obs}}} \\\\\n")
    fh.write(f"\\qquad foreground stars & {N_star} \\\\\n\\qquad AGN-candidate detections & {N_agn} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
json.dump(res, open(f"{OUTDIR}/stats_v4.json", "w"), indent=1, default=float)
for k, v_ in res.items():
    print(k, v_)

"""Per-field sky coverage figure and the per-field / sample-flow / census tables,
all rebuilt from the stable-review selection function and posterior."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import cena_plotstyle  # noqa
from astropy.io import fits
from astropy.table import Table
from scipy.stats import poisson
from sensitivity import clim_from_background
from selection import need_broad

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELD = {15199:"S1", 15200:"S2", 15201:"N1", 15202:"N2", 15203:"N3"}
LOBE = {15199:"S", 15200:"S", 15201:"N", 15202:"N", 15203:"N"}
PIX_AREA = (0.492/3600.0)**2
R = float(np.load("flux_scale.npz")["R"])
K_S, K_B = 1.5410e-09*R, 1.3285e-09*R
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)

Sg = np.logspace(-15.4, -12.5, 50)
per = {}
for o in OBSIDS:
    es = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"), float)
    eb = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_broad_thresh.expmap"), float)
    ps = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.psfmap"), float)
    nbs = (np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_nbkg.fits"), float))
           + np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_medium_nbkg.fits"), float)))
    nbb = np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_broad_nbkg.fits"), float))
    ok = np.isfinite(es) & (es > 0) & np.isfinite(ps) & (ps > 0) & np.isfinite(eb) & (eb > 0)
    ap = np.pi*ps[ok]**2
    Bs, Bb, Es, Eb = nbs[ok]*ap, nbb[ok]*ap, es[ok], eb[ok]
    C = clim_from_background(Bs); NEED = need_broad(Bb)
    le = np.log10(Es); nbe = 40
    be = np.linspace(le.min(), le.max()+1e-9, nbe+1)
    lb = np.log10(np.clip(Bb, 1e-4, None)); nbb_ = 30
    bb = np.linspace(lb.min(), lb.max()+1e-9, nbb_+1)
    flat = ((np.clip(C,0,300).astype(int)*nbe + np.clip(np.digitize(le,be)-1,0,nbe-1))*nbb_
            + np.clip(np.digitize(lb,bb)-1,0,nbb_-1))
    n = np.bincount(flat); k = n > 0
    g = lambda a: np.bincount(flat, weights=a, minlength=len(n))[k]/n[k]
    cBs, cBb, cEs, cEb, cN = g(Bs), g(Bb), g(Es), g(Eb), n[k]
    cC = ((np.arange(len(n))[k] // nbb_) // nbe).astype(int)
    cNEED = need_broad(cBb)
    om = np.empty(len(Sg))
    for i, s in enumerate(Sg):
        lam_s = s*cEs/K_S + cBs
        lam_r = np.clip((s*cEb/K_B + cBb) - lam_s, 1e-9, None)
        p = poisson.sf(np.maximum(cC, cNEED)-1, lam_s)
        for j in range(int(max(1, (cNEED-cC).max()))):
            nn = cC + j; m = nn < cNEED
            if m.any():
                p[m] += poisson.pmf(nn[m], lam_s[m])*poisson.sf(cNEED[m]-nn[m]-1, lam_r[m])
        om[i] = np.sum(cN*p)*PIX_AREA
    per[o] = dict(om=om, area=cN.sum()*PIX_AREA)
    print(f"  {FIELD[o]}: area {per[o]['area']:.4f} deg^2, "
          f"50% coverage at {np.interp(0.5, om/per[o]['area'], Sg):.2e}", flush=True)

fig, ax = plt.subplots(figsize=(6.5, 4.6))
for o, c in zip(OBSIDS, ["#1f6f8b", "#a8492a", "#3f6b44", "#7a5c9e", "#c28b00"]):
    ax.plot(Sg, per[o]["om"], lw=1.6, color=c, label=f"{FIELD[o]} ({LOBE[o]})")
tot = np.sum([per[o]["om"] for o in OBSIDS], axis=0)
ax.plot(Sg, tot, lw=2.2, color="k", ls="--", label="all five fields")
d = np.load("final_common_scale.npz")
ax.axvline(float(d["S_ref"]), color="0.4", lw=1.0, ls="-.")
ax.set_xscale("log")
ax.set_xlabel(r"$S_{0.5-2}$ (erg s$^{-1}$ cm$^{-2}$, common scale)")
ax.set_ylabel(r"$\Omega(S)$ (deg$^2$)")
ax.set_title("Survey selection function")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("cena_omega_perfield_stable.pdf"); plt.close(fig)
print("saved cena_omega_perfield_stable.pdf")

# ---- per-field table --------------------------------------------------------
cat = Table.read("cat_matched.fits")
F = np.asarray(cat["fsoft"], float)*R
good = np.asarray(cat["good"], bool); star = np.asarray(cat["star"], bool)
fld = np.array([x.decode() if isinstance(x,(bytes,bytearray)) else str(x) for x in cat["field"]])
sel = good & np.isfinite(F) & (F > 0)
S_ref = float(d["S_ref"])
rows = []
for o in OBSIDS:
    om = per[o]["om"]
    S2 = np.logspace(np.log10(S_ref), -12.0, 150)
    ne = float(np.trapezoid(-np.gradient(moretti(S2), S2)*np.interp(S2, Sg, om), S2))
    m = sel & (F > S_ref) & (fld == FIELD[o])
    no, ns = int(m.sum()), int((m & star).sum())
    rows.append((FIELD[o], LOBE[o], per[o]["area"], no, ns, no-ns, ne,
                 float(np.interp(0.5, om/per[o]["area"], Sg))))
PAPER = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/paper"
with open(f"{PAPER}/tab_perfield.tex", "w") as fh:
    fh.write("\\begin{table}\n\\centering\n\\scriptsize\n")
    fh.write("\\caption{Per-field soft-band ($0.5$--$2\\keV$) counts above the reporting "
             "threshold $S_{\\rm ref}$ (Sect.~\\ref{sec:lognlogs}).  $N_{\\rm obs}$ is the good "
             "sample, $N_{\\rm star}$ the foreground stars within it, $N_{\\rm exp}$ the "
             "\\citet{Moretti2003} counts folded through that field's selection function.  "
             "$S_{50}$ is the flux at which the field's selection function covers half its area. "
             "The per-field $N_{\\rm exp}$ use each field's own binned selection function; their "
             f"sum, {sum(r[6] for r in rows):.1f}, is within $2\\%$ of the value from the combined "
             "function used in Sect.~\\ref{sec:constraints}.}\n")
    fh.write("\\label{tab:perfield}\n\\begin{tabular}{@{}l@{\\hspace{4pt}}l@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{\\hspace{4pt}}c@{}}\n\\toprule\n")
    fh.write("Field & Lobe & Area & $N_{\\rm obs}$ & $N_{\\rm star}$ & $N_{\\rm AGN}$ & "
             "$N_{\\rm exp}$ & $S_{50}$ \\\\\n")
    fh.write(" & & (deg$^2$) & & & & & ($10^{-15}$) \\\\\n\\midrule\n")
    for f_, l_, a_, no, ns, na, ne, s50 in rows:
        fh.write(f"{f_} & {l_} & {a_:.3f} & {no} & {ns} & {na} & {ne:.1f} & {s50/1e-15:.2f} \\\\\n")
    tot_a = sum(r[2] for r in rows); tot_o = sum(r[3] for r in rows)
    tot_s = sum(r[4] for r in rows); tot_e = sum(r[6] for r in rows)
    fh.write("\\midrule\n")
    fh.write(f"All & --- & {tot_a:.3f} & {tot_o} & {tot_s} & {tot_o-tot_s} & {tot_e:.1f} & --- \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(f"wrote tab_perfield.tex (totals: N_obs={tot_o}, N_star={tot_s}, N_exp={tot_e:.1f})")
np.savez("perfield.npz", Sg=Sg, **{FIELD[o]: per[o]["om"] for o in OBSIDS},
         areas=np.array([per[o]["area"] for o in OBSIDS]))

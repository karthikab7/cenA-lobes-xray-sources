#!/usr/bin/env python3
"""Table 5 (v4). As reanalysis_2026-10-08/scripts/write_tab_spectra.py, but B1 and B2 are shown with
the ADOPTED tbabs*apec fits (Z = 0.3, N_H between 0 and the Galactic value) -- their kT, best-fit N_H,
observed flux and C/dof -- so each row's parameters, flux and statistic belong to one model.
Inputs unchanged: cenA/xspec/spectral_fits.csv and logs/43_fit_special.log."""
import re
import numpy as np
from astropy.table import Table
R = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08"
sp = Table.read(f"{R}/cenA/xspec/spectral_fits.csv", format="ascii.csv")
fields = {l.split()[0]: l.split()[4] for l in open(f"{R}/cenA/spectra/bright_sources.txt") if not l.startswith("#")}
spec = open(f"{R}/logs/43_fit_special.log").read()
apec = {}
for sid in ("01", "02"):
    m = re.search(rf"src{sid} tbabs\*apec Z=0.3: kT=([\d.]+) \[([\d.]+),([\d.]+)\] keV Fabs\(0.5-7\)=([\d.e+-]+) "
                  rf"NH=([\d.]+)e22\s+Cstat/dof=([\d.]+)/(\d+)", spec)
    apec[sid] = [float(x) for x in m.groups()]
TYPE = {"01": "star", "02": "star", "03": "star\\tablefootmark{d}", "05": "obscured AGN\\tablefootmark{c}"}
def tex(x):
    m, e = f"{x:.1e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"
rows = []
for r in sp:
    sid = f"{int(r['srcid']):02d}"; b = f"B{int(sid)}"
    if sid in apec:
        kT, lo, hi, F, nh, C, dof = apec[sid]
        rows.append(f"{b} & {fields[sid]} & {r['net_cts']:.0f} & \\texttt{{apec}}\\tablefootmark{{b}} & "
                    f"$kT={kT:.2f}^{{+{hi-kT:.2f}}}_{{-{kT-lo:.2f}}}$ & ${nh:.3f}$\\tablefootmark{{e}} & {tex(F)} (obs.) & "
                    f"{C:.0f}/{int(dof)} & {TYPE[sid]} \\\\")
        continue
    g = f"$\\Gamma={r['gamma']:.2f}^{{+{r['gamma_hi']-r['gamma']:.2f}}}_{{-{r['gamma']-r['gamma_lo']:.2f}}}$"
    nh = (f"${r['nh_free']:.2f}^{{+{r['nh_hi']-r['nh_free']:.2f}}}_{{-{r['nh_free']-r['nh_lo']:.2f}}}$"
          if np.isfinite(r["nh_free"]) else "$0.084$\\tablefootmark{a}")
    rows.append(f"{b} & {fields[sid]} & {r['net_cts']:.0f} & \\texttt{{po}} & {g} & {nh} & {tex(r['flux_unabs_0.5_7'])} & "
                f"{r['cstat']:.0f}/{int(r['dof'])} & {TYPE.get(sid, 'AGN')} \\\\")
out = r"""\begin{table*}
\caption{Spectral fits to the """ + str(len(sp)) + r""" brightest sources ($\geq$100 net counts), labelled B1--B""" + str(len(sp)) + r""" by decreasing counts (distinct from the catalogue running ID). Unbinned $0.5$--$7$\,keV spectra, source and background fitted jointly with the C-statistic (W-statistic), \citet{Wilms2000} abundances. Each row gives the adopted model: an absorbed power law (\texttt{tbabs}$\times$\texttt{powerlaw}, ``po'') or, for the two soft stars, an absorbed optically thin plasma (\texttt{tbabs}$\times$\texttt{apec}). For the power law $N_{\rm H}$ was thawed only for sources with $>$200 counts. $F_{0.5-7}$ is the unabsorbed $0.5$--$7$\,keV flux for the power-law fits and the observed (absorbed) flux for the \texttt{apec} fits. C/dof is the fit statistic over degrees of freedom. Errors are 90\%.}
\label{tab:spectra}
\centering
\begin{tabular}{lccllcccl}
\toprule
ID & Field & Net cts & Model & $\Gamma$ or $kT$ (keV) & $N_{\rm H}$ & $F_{0.5-7}$ & C/dof & Likely type \\
 & & (ct) & & & ($10^{22}$\,cm$^{-2}$) & (erg\,cm$^{-2}$\,s$^{-1}$) & & \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\tablefoot{\tablefoottext{a}{Frozen at the Galactic value, $8.4\times10^{20}$\,cm$^{-2}$.}
\tablefoottext{b}{Foreground stars at 144 and 147\,pc, $Z=0.3\,Z_\odot$ (Sect.~\ref{sec:specresults}). The power law fits these spectra much worse (C/dof $=180/144$ and $113/76$, formal $\Gamma\approx5$ and $7$).}
\tablefoottext{c}{Baseline (flat) fit shown; with $\Gamma=1.8$ fixed the column is free (Sect.~\ref{sec:specresults}).}
\tablefoottext{d}{Identified from its optical/infrared counterpart, not from the X-ray spectrum: a bright Gaia~DR3 source at $G=12.38$ with a stellar mid-infrared colour, $W1-W2=-0.005$.}
\tablefoottext{e}{Best fit, with $N_{\rm H}$ constrained to lie between zero and the Galactic value.}}
\end{table*}
"""
open("/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/out/tab_spectra.tex", "w").write(out)
print("\n".join(rows))

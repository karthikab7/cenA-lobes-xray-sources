#!/usr/bin/env python3
"""Write manuscript/tab_spectra.tex from the re-analysed fits:
cenA/xspec/spectral_fits.csv (uniform tbabs*powerlaw baseline, 90% errors) and
the special fits in logs/43_fit_special.log (stars: tbabs*apec; B5: Gamma fixed).
Types: B1-B3 Gaia foreground stars; the rest AGN candidates."""
import os, re
import numpy as np
from astropy.table import Table
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = Table.read(f"{R}/cenA/xspec/spectral_fits.csv", format="ascii.csv")
fields = {l.split()[0]: l.split()[4] for l in open(f"{R}/cenA/spectra/bright_sources.txt") if not l.startswith("#")}
spec = open(f"{R}/logs/43_fit_special.log").read()
apec = {}
for sid in ("01", "02"):
    m = re.search(rf"src{sid} tbabs\*apec Z=0.3: kT=([\d.]+) \[([\d.]+),([\d.]+)\] keV Fabs\(0.5-7\)=([\d.e+-]+)", spec)
    apec[sid] = tuple(float(x) for x in m.groups())
TYPE = {"01": "star\\tablefootmark{b}", "02": "star\\tablefootmark{b}", "03": "star\\tablefootmark{d}",
        "05": "obscured AGN\\tablefootmark{c}"}
def tex(x):
    m, e = f"{x:.1e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"
rows = []
for r in sp:
    sid = f"{int(r['srcid']):02d}"; b = f"B{int(sid)}"
    g = f"${r['gamma']:.2f}^{{+{r['gamma_hi']-r['gamma']:.2f}}}_{{-{r['gamma']-r['gamma_lo']:.2f}}}$"
    if np.isfinite(r["nh_free"]):
        nh = f"${r['nh_free']:.2f}^{{+{r['nh_hi']-r['nh_free']:.2f}}}_{{-{r['nh_free']-r['nh_lo']:.2f}}}$"
    else:
        nh = "$0.084$\\tablefootmark{a}"
    flux = tex(apec[sid][3]) + "\\tablefootmark{b}" if sid in apec else tex(r["flux_unabs_0.5_7"])
    rows.append(f"{b} & {fields[sid]} & {r['net_cts']:.0f} & {g} & {nh} & {flux} & "
                f"{r['cstat']:.0f}/{int(r['dof'])} & {TYPE.get(sid, 'AGN')} \\\\")
k1, k2 = apec["01"], apec["02"]
out = r"""\begin{table*}
\caption{Absorbed power-law (\texttt{tbabs}$\times$\texttt{powerlaw}) fits to the """ + str(len(sp)) + r""" brightest sources ($\geq$100 net counts), labelled B1--B""" + str(len(sp)) + r""" by decreasing counts (distinct from the catalogue running ID). Unbinned $0.5$--$7$\,keV spectra, source and background fitted jointly with the C-statistic (W-statistic), \citet{Wilms2000} abundances; C/dof is the fit statistic over degrees of freedom. $\Gamma$ and normalisation are free; $N_{\rm H}$ was thawed only for sources with $>$200 counts (otherwise frozen at the Galactic value). $F_{0.5-7}$ is the unabsorbed $0.5$--$7$\,keV flux of the adopted fit. Errors are 90\%.}
\label{tab:spectra}
\centering
\begin{tabular}{lccccccl}
\toprule
ID & Field & Net cts & $\Gamma$ & $N_{\rm H}$ & $F_{0.5-7}$ & C/dof & Likely type \\
 & & (ct) & & ($10^{22}$\,cm$^{-2}$) & (erg\,cm$^{-2}$\,s$^{-1}$) & & \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\tablefoot{\tablefoottext{a}{Frozen at the Galactic value, $8.4\times10^{20}$\,cm$^{-2}$.}
\tablefoottext{b}{Foreground stars at 144 and 147\,pc: the power law is not an appropriate model (formal $\Gamma>5$, and the thawed $N_{\rm H}$ absorbs the model mismatch). An optically thin plasma (\texttt{tbabs}$\times$\texttt{apec}, $Z=0.3\,Z_\odot$) fits far better, with $kT=""" + f"{k1[0]:.2f}" + r"""$ ($""" + f"{k1[1]:.2f}" + "$--$" + f"{k1[2]:.2f}" + r"""$) and $""" + f"{k2[0]:.2f}" + r"""$ ($""" + f"{k2[1]:.2f}" + "$--$" + f"{k2[2]:.2f}" + r"""$)\,keV (Sect.~\ref{sec:specresults}); the flux given is the observed (absorbed) $0.5$--$7$\,keV flux of the \texttt{apec} fit.}
\tablefoottext{c}{Baseline (flat) fit shown; with $\Gamma=1.8$ fixed the column is free (Sect.~\ref{sec:specresults}).}
\tablefoottext{d}{Identified from its optical/infrared counterpart, not from the X-ray spectrum: a bright Gaia~DR3 source at $G=12.38$ with a stellar mid-infrared colour, $W1-W2=-0.005$.}}
\end{table*}
"""
open(f"{R}/manuscript/tab_spectra.tex", "w").write(out)
print(out)

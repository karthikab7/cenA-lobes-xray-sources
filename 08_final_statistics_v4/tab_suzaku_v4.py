#!/usr/bin/env python3
"""Appendix table: the eight Suzaku XIS spots of Stawarz et al. (2013) and the Chandra sources of the
v4 catalogue within their 1.5' extraction radius (same matching as
followup_tests_2026-10-09/scripts/suzaku_crossmatch.py, re-run on the v4 catalogue).
Writes out/tab_suzaku.tex and logs to stdout."""
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
cat = Table.read("/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/anc/cena_catalog.fits")
sp = Table.read("/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/suzaku/stawarz2013_spots.csv", format="ascii.csv")
s = lambda c: np.array([str(v).strip() for v in cat[c]])
cc = SkyCoord(np.asarray(cat["RAdeg"]), np.asarray(cat["DEdeg"]), unit="deg")
F = np.asarray(cat["Fabs"], float); N = np.asarray(cat["NETb"], float)
cls, good, gm = s("Class"), s("Good"), np.asarray(cat["Gmag"], float)
NOTE = {"src1": "L1; weak; LLAGN?", "src2": "L1; weak", "src3": "L1; $>5\\sigma$; obscured AGN?",
        "src4": "L1; weak", "src5": "L2; $>5\\sigma$", "src6": "L2; $>5\\sigma$",
        "src7": "L2; $>5\\sigma$; filament, no ctpt.", "src8": "L2; $>5\\sigma$; filament, no ctpt."}
LAB = {"AGN": "WISE AGN", "star": "star", "uncl": "uncl."}
rows = []
for r in sp:
    if not r["label"].startswith("src"):
        continue
    d = cc.separation(SkyCoord(r["ra"]*u.deg, r["dec"]*u.deg)).arcmin; m = np.where(d < 1.5)[0]
    m = m[np.argsort(-np.nan_to_num(F[m]))]; share = np.nan_to_num(F[m]).max()/np.nansum(F[m])
    mem = "; ".join(f"{cat['ID'][i]} ({d[i]:.2f}$'$, {N[i]:.0f}, {LAB[cls[i]]}{', m' if good[i] != 'Y' else ''})" for i in m)
    rows.append(f"{r['label'].replace('src', '')} & {NOTE[r['label']]} & {mem} & {share:.2f} \\\\")
    print(r["label"], len(m), f"{share:.2f}", mem)
out = r"""\begin{table}
\caption{\chandra{} sources within the $1.5'$ extraction radius of the eight Suzaku XIS sources of \citet{Stawarz2013}, by decreasing $0.5$--$7$\,keV flux: ID (separation, broad-band net counts, class; m = marginal). Class: WISE AGN ($W1-W2\geq0.8$), star (Gaia~DR3 counterpart) or uncl.\ (unclassified). Notes after \citet{Stawarz2013}: pointing (L1, L2 overlap S1, S2), significance and their proposed nature; ``filament, no ctpt.'' = on a radio filament without an optical/infrared counterpart. $f_1$ is the brightest source's share of the summed flux.}
\label{tab:suzaku}
\centering
\scriptsize
\begin{tabular}{@{}l@{\hspace{3pt}}p{1.75cm}@{\hspace{3pt}}p{5.2cm}@{\hspace{3pt}}c@{}}
\toprule
Src & Note & \chandra{} sources & $f_1$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open("out/tab_suzaku.tex", "w").write(out)

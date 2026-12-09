#!/usr/bin/env python3
"""
Generate LaTeX tables for the Cen A point-source census paper from the real
rebuilt data products. Writes into cenA/paper/.

  tab_obslog.tex   — Chandra ACIS-I observation log (5 lobe pointings)
  tab_hrcensus.tex — hardness-ratio census (soft/intermediate/hard)
  tab_spectra.tex  — absorbed power-law fits of the 8 bright sources

Run after: analysis_cenA.py (cenA_catalog_paper.fits) and fit_spectra_cenA.py
(cenA/xspec/spectral_fits.csv).
"""
import os
import numpy as np
from astropy.io import fits
from astropy.table import Table

RES   = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08"
PAPER = f"{RES}/paper"; os.makedirs(PAPER, exist_ok=True)   # tracked (cenA/ is git-ignored)
CAT   = Table.read(f"{RES}/cenA/catalog/cenA_catalog_paper.fits")
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
LOBE   = {15199: "S", 15200: "S", 15201: "N", 15202: "N", 15203: "N"}

q   = np.array([x.decode().strip() if isinstance(x, bytes) else str(x).strip()
                for x in CAT["QUALITY"]])
fld = np.array([x.decode().strip() if isinstance(x, bytes) else str(x).strip()
                for x in CAT["FIELD"]])
oid = np.asarray(CAT["OBSID"])

# ── Table 1: observation log ────────────────────────────────────────────────
lines = [
 r"\begin{table*}", r"\centering",
 r"\caption{\textit{Chandra}/ACIS-I observations of the Centaurus~A giant-lobe"
 r" fields, all from 2013 (PI: Kraft). $N_{\rm src}$ is the number of vetted"
 r" point sources detected in each field.}",
 r"\label{tab:obslog}",
 r"\begin{tabular}{lccccccc}", r"\toprule",
 r"ObsID & Field & Lobe & R.A. & Dec. & Date & Exp. & $N_{\rm src}$ \\",
 r" & & & (deg) & (deg) & & (ks) & \\", r"\midrule",
]
for o in OBSIDS:
    h = fits.getheader(f"{RES}/cenA/reduced/{o}/repro/acisf{o}_repro_evt2.fits", 1)
    n = int((oid == o).sum())
    lines.append(f"{o} & {FIELDS[o]} & {LOBE[o]} & {h['RA_PNT']:.4f} & "
                 f"{h['DEC_PNT']:.4f} & {h['DATE-OBS'][:10]} & "
                 f"{h['EXPOSURE']/1e3:.1f} & {n} \\\\")
lines += [r"\midrule",
          f"\\multicolumn{{7}}{{l}}{{Total}} & {len(CAT)} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{PAPER}/tab_obslog.tex", "w").write("\n".join(lines) + "\n")

# ── Table 2: HR census ──────────────────────────────────────────────────────
hr = np.asarray(CAT["HR"], float)
def cen(mask):
    h = hr[mask]; n = len(h)
    return n, (h < 0.3).sum(), ((h >= 0.3) & (h <= 0.8)).sum(), (h > 0.8).sum()
nA, sA, iA, hA = cen(np.ones(len(CAT), bool))
def pct(x, n): return f"{x} ({100*x/n:.0f}\\%)"
lines = [
 r"\begin{table}", r"\centering", r"\footnotesize",
 r"\caption{Hardness-ratio census of the %d vetted X-ray point sources."
 r" HR $=(H-S)/(H+S)$ with $S=0.5$--$2.0$ and $H=2.0$--$7.0$\,keV.}" % nA,
 r"\label{tab:hrcensus}",
 r"\begin{tabular}{@{}l c c p{2.7cm}@{}}", r"\toprule",
 r"Class & HR & $N$ (\%) & Primary type \\", r"\midrule",
 r"Soft & $<0.3$ & %s & Unobscured AGN, foreground stars, supersoft \\" % pct(sA, nA),
 r"Interm. & $0.3$--$0.8$ & %s & Moderately obscured AGN \\" % pct(iA, nA),
 r"Hard & $>0.8$ & %s & Heavily obscured AGN \\" % pct(hA, nA),
 r"\bottomrule", r"\end{tabular}", r"\end{table}",
]
open(f"{PAPER}/tab_hrcensus.tex", "w").write("\n".join(lines) + "\n")

# ── Table 3: bright-source spectral fits ────────────────────────────────────
sp = Table.read(f"{RES}/cenA/xspec/spectral_fits.csv", format="ascii.csv")
# map srcid -> field via the bright list
bl = {}
for line in open(f"{RES}/cenA/spectra/bright_sources.txt"):
    if line.startswith("#") or not line.strip():
        continue
    p = line.split(); bl[int(p[0])] = (p[4], float(p[5]))
lines = [
 r"\begin{table*}", r"\centering",
 r"\caption{Absorbed power-law (\texttt{tbabs}$\times$\texttt{powerlaw}) fits"
 r" to the 8 brightest sources ($\geq$100 net counts), C-statistic. $N_{\rm H}$"
 r" was thawed only for sources with $>$200 counts (otherwise frozen at the"
 r" Galactic $8.4\times10^{20}$\,cm$^{-2}$). Errors are 90\%.}",
 r"\label{tab:spectra}",
 r"\begin{tabular}{lccccccl}", r"\toprule",
 r"ID & Field & Net cts & $\Gamma$ & $N_{\rm H}$ & $F_{0.5-7}^{\rm unabs}$"
 r" & C/dof & Likely type \\",
 r" & & (ct) & & ($10^{22}$\,cm$^{-2}$) & (erg\,cm$^{-2}$\,s$^{-1}$) & & \\", r"\midrule",
]
for r in sp:
    sid = int(r["srcid"]); field, net = bl[sid]
    g = r["gamma"]; glo = r["gamma_lo"]; ghi = r["gamma_hi"]
    nh = r["nh_free"]
    nhs = (f"${nh:.2f}$" if np.isfinite(nh) else r"$0.084^{\dagger}$")
    flux = r["flux_unabs_0.5_7"]
    typ = ("foreground star" if g > 3 else
           "obscured AGN" if g < 1.0 else "AGN")
    lines.append(f"{sid:02d} & {field} & {net:.0f} & "
                 f"${g:.2f}^{{+{ghi-g:.2f}}}_{{-{g-glo:.2f}}}$ & {nhs} & "
                 f"{flux:.1e} & {r['cstat']:.0f}/{r['dof']} & {typ} \\\\")
lines += [r"\bottomrule",
          r"\multicolumn{8}{l}{\footnotesize $^{\dagger}$ frozen at Galactic.}\\",
          r"\end{tabular}", r"\end{table*}"]
open(f"{PAPER}/tab_spectra.tex", "w").write("\n".join(lines) + "\n")

print(f"Wrote {PAPER}/{{tab_obslog,tab_hrcensus,tab_spectra}}.tex")
print(f"  obs log: 5 ObsIDs, total {len(CAT)} sources")
print(f"  HR census: soft {sA}, intermediate {iA}, hard {hA}")
print(f"  spectra: {len(sp)} bright sources")

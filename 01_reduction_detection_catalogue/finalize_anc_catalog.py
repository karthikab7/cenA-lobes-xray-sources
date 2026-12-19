#!/usr/bin/env python3
"""
Final pass on the released Cen A catalogue before arXiv submission.

1. Class is re-derived with the rule the paper uses (Sects. 3.4 and 4.2):
     AGN   W1-W2 >= 0.8 (Vega; Stern et al. 2012 wedge)
     star  Gaia DR3 counterpart and not a WISE AGN
     uncl  everything else
   The earlier preliminary rule (star needed HR < -0.5; HR > 0.3 gave "AGN?")
   used the old hardness edges, which the paper no longer applies per source.
2. Every column gets its real description, and the MRT gets title/authors.
3. tab_catalog_stub.tex (main-text excerpt) is regenerated from the same
   table, so the printed HR and Class match the ancillary files.

The log L_X column (luminosity at d=3.8 Mpc) is EXCLUDED from the two
publication-facing outputs -- the printed Table 3 (tab_catalog_stub.tex)
and the machine-readable table (cena_catalog.mrt) -- following the A&A
referee report on aa63485-26 (Dec 2026): quoting luminosities at the
distance of Cen A is misleading when the sources are background/foreground.
The column is RETAINED in the underlying analysis table cena_catalog.fits.

Run:  python3 -W ignore scripts/finalize_anc_catalog.py
"""
import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.io import ascii

ANC = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/paper/anc"
STUB = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/paper/tab_catalog_stub.tex"
WISE_AGN_W1W2 = 0.8

TITLE = ("X-ray point sources towards the giant radio lobes of Centaurus A")
AUTHORS = "Balasubramaniam K., Chang H.-K., Stawarz L., Marchenko V."

DESC = {
    "ID": "Running source identifier",
    "CXOU": "IAU source name (CXOU Jhhmmss.s+ddmmss, truncated)",
    "Field": "ACIS-I pointing (S1,S2,N1,N2,N3)",
    "RAdeg": "Right ascension (J2000)",
    "DEdeg": "Declination (J2000)",
    "Signif": "wavdetect detection significance",
    "NETb": "Net counts, 0.5-7 keV",
    "e_NETb": "1-sigma error on NETb",
    "NETs": "Net counts, 0.5-2 keV (soft)",
    "NETh": "Net counts, 2-7 keV (hard)",
    "HR": "Hardness ratio (H-S)/(H+S), S=0.5-2, H=2-7 keV; "
          "posterior median, background-marginalised (Appendix A)",
    "e_HR": "Half-width of the 16-84 percentile interval of HR",
    "HRlo": "Lower bound of the 68% HPD interval of HR",
    "HRhi": "Upper bound of the 68% HPD interval of HR",
    "Lam": "Posterior median aperture intensity lambda_S+lambda_H "
           "(Appendix A)",
    "Fabs": "Absorbed flux, 0.5-7 keV",
    "Funabs": "Deabsorbed flux, 0.5-7 keV",
    "logLX": "log10 L_X [erg/s], 0.5-7 keV, d=3.8 Mpc",
    "Qual": "Quality flag (good/marginal)",
    "Gaia": "Gaia DR3 counterpart within 1.5 arcsec (Y/N)",
    "Gmag": "Gaia DR3 G magnitude if matched",
    "WISE": "AllWISE counterpart within 3 arcsec (Y/N)",
    "W1W2": "AllWISE W1-W2 colour (Vega) if matched",
    "Class": "Class: AGN (W1-W2>=0.8), star (Gaia match, not AGN), "
             "uncl (unclassified)",
    "e_NETs": "1-sigma error on NETs",
    "e_NETh": "1-sigma error on NETh",
    "RATEb": "Net count rate, 0.5-7 keV",
    "RATEs": "Net count rate, 0.5-2 keV",
    "Good": "In the good sample: NETb>=5 and SRC_SIGNIFICANCE>=3 (Y/N)",
    "Fsoft": "Absorbed model flux, 0.5-2 keV (srcflux), "
             "before the x1.198 Moretti flux-scale correction",
    "e_Fsoft": "1-sigma error on Fsoft",
    "ePos": "1-sigma positional uncertainty (wavdetect)",
    "PSFsize": "PSF size at the source position (wavdetect PSF_SIZE)",
}


def s(t, c):
    return np.array([str(x).strip() for x in t[c]])


def main():
    t = Table.read(f"{ANC}/cena_catalog.fits")
    N = len(t)
    missing = set(t.colnames) ^ set(DESC)
    assert not missing, f"column/description mismatch: {missing}"

    w12 = np.asarray(t["W1W2"], float)
    agn = (s(t, "WISE") == "Y") & np.isfinite(w12) & (w12 >= WISE_AGN_W1W2)
    star = (s(t, "Gaia") == "Y") & ~agn
    old = s(t, "Class")
    new = np.where(agn, "AGN", np.where(star, "star", "uncl"))
    t.replace_column("Class", np.asarray(new, dtype="U4"))
    for c in t.colnames:
        t[c].description = DESC[c]

    # checks against numbers quoted in the paper
    good = s(t, "Good") == "Y"
    F = np.asarray(t["Fsoft"], float)
    sel = good & np.isfinite(F) & (F > 0)
    # 2026-10-08 re-analysis: report, do not assert, the numbers quoted in the paper
    print(f"N={N} Gaia={(s(t, 'Gaia') == 'Y').sum()} WISE-AGN={agn.sum()} "
          f"good+flux={sel.sum()} of which Gaia={(sel & (s(t, 'Gaia') == 'Y')).sum()} "
          f"Gaia&AGN={(sel & (s(t, 'Gaia') == 'Y') & agn).sum()}")

    t.meta = {}
    t.write(f"{ANC}/cena_catalog.fits", overwrite=True)
    r2 = t.copy()
    # Drop log L_X from the publication-facing MRT per the A&A referee (aa63485-26);
    # it is kept in cena_catalog.fits above as an analysis quantity.
    if "logLX" in r2.colnames:
        r2.remove_column("logLX")
    for c in r2.colnames:
        if np.asarray(r2[c]).dtype.kind == "f":
            r2[c] = MaskedColumn(r2[c], mask=~np.isfinite(np.asarray(r2[c])))
    ascii.write(r2, f"{ANC}/cena_catalog.mrt", format="mrt", overwrite=True)
    txt = open(f"{ANC}/cena_catalog.mrt").read()
    txt = txt.replace("Title:\n", f"Title: {TITLE}\n", 1)
    txt = txt.replace("Authors:\n", f"Authors: {AUTHORS}\n", 1)
    txt = txt.replace("Table:\n", f"Table: Point-source catalogue of the five "
                      f"Chandra/ACIS-I giant-lobe fields ({N} sources)\n", 1)
    open(f"{ANC}/cena_catalog.mrt", "w").write(txt)

    with open(STUB, "w") as f:
        f.write("% generated by scripts/finalize_anc_catalog.py -- do not edit\n")
        f.write("\\begin{table*}\n\\caption{X-ray point-source catalogue of the "
                f"Cen~A giant-lobe fields (first rows; full table of {N} sources "
                "available at the CDS).}\n")
        f.write("\\label{tab:catalog}\n\\centering\n\\footnotesize\n")
        f.write("\\begin{tabular}{rllrrrrll}\n\\toprule\n")
        f.write("ID & CXOU name & Field & RA & Dec & $N_{\\rm net}$ & HR & "
                "Qual. & Class \\\\\n")
        f.write(" & & & (deg) & (deg) & (ct) & & & "
                "\\\\\n\\midrule\n")
        for r in t[:8]:
            f.write(f"{r['ID']} & {r['CXOU']} & {r['Field']} & {r['RAdeg']:.5f} & "
                    f"{r['DEdeg']:.5f} & {r['NETb']:.0f} & {r['HR']:.2f} & "
                    f"{r['Qual']} & {r['Class']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\tablefoot{$N_{\\rm net}$ is the broad-band ($0.5$--$7$\\,keV) "
                "net count; HR$=(H-S)/(H+S)$ with $S=0.5$--$2$ and $H=2$--$7$\\,keV "
                "(posterior median, Sect.~\\ref{sec:detection} and "
                "Appendix~\\ref{app:hr}). "
                "Qual.\\ is the photometric quality flag (good/marginal; "
                "Sect.~\\ref{sec:catalogue}). Class: AGN = WISE-selected "
                "($W1-W2\\geq0.8$), star = Gaia~DR3 counterpart that is not a "
                "WISE AGN, uncl.\\ = unclassified. The full table of all sources, "
                "including fluxes and Gaia/AllWISE counterparts, is available in "
                "electronic form at the CDS (Sect.~\\ref{sec:catalogue}).}\n")
        f.write("\\end{table*}\n")

    ch = np.where(old != new)[0]
    print(f"Class changed for {len(ch)} sources:")
    from collections import Counter
    print("  ", dict(Counter(zip(old[ch], new[ch]))))
    print("  new counts:", dict(Counter(new)))


if __name__ == "__main__":
    main()

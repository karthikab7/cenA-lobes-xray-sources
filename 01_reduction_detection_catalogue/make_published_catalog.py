#!/usr/bin/env python3
"""Build the publishable Cen A giant-lobe point-source catalogue.

Reads the internal science table (cenA/catalog/cenA_catalog_paper.fits) and the
AllWISE cross-match, curates columns to A&A/CDS form, assigns IAU CXOU names and
units, recomputes log L_X at the standardised distance d = 3.8 Mpc, and writes:

  paper1_cenA/cena_catalog.fits   - curated FITS (commit this; it is the data product)
  paper1_cenA/cena_catalog.mrt    - CDS machine-readable table (+ byte-by-byte ReadMe header)
  paper1_cenA/tab_catalog_stub.tex- printed stub (first rows) for the manuscript

Run with the henv interpreter (astropy + pandas):
  ~/miniconda3/envs/henv/bin/python scripts/make_published_catalog.py
"""
import os
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.io import ascii
import astropy.units as u

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(ROOT, "cenA", "catalog", "cenA_catalog_paper.fits")
WISE = os.path.join(ROOT, "cenA", "catalog", "cenA_wise_xmatch.csv")
OUTDIR = os.path.join(ROOT, "paper")

DIST_MPC = 3.8                      # standardised Cen A distance
CM_PER_MPC = 3.0856775814913673e24
FOUR_PI_D2 = 4.0 * np.pi * (DIST_MPC * CM_PER_MPC) ** 2  # cm^2
WISE_AGN_W1W2 = 0.8                 # Stern et al. 2012 AGN colour cut


def _dec(x):
    """Decode bytes -> str (FITS string columns read back as bytes)."""
    return x.decode().strip() if isinstance(x, (bytes, bytes)) else str(x).strip()


def cxou_name(ra_deg, dec_deg):
    """IAU CXOU Jhhmmss.s+/-ddmmss, coordinates TRUNCATED (not rounded)."""
    c = SkyCoord(ra_deg * u.deg, dec_deg * u.deg)
    ra = c.ra.hms
    dec = c.dec.signed_dms
    sign = "+" if dec.sign >= 0 else "-"
    # truncate toward zero per IAU naming convention
    ra_s = int(ra.s * 10) / 10.0
    dec_s = int(dec.s)
    return (f"CXOU J{int(ra.h):02d}{int(ra.m):02d}{ra_s:04.1f}"
            f"{sign}{int(dec.d):02d}{int(dec.m):02d}{dec_s:02d}")


def classify(gaia, hr, wise, w1w2):
    """Preliminary flag-based class; final classification stays in the paper."""
    if gaia and (hr < -0.5):
        return "star"
    if wise and np.isfinite(w1w2) and (w1w2 >= WISE_AGN_W1W2):
        return "AGN"
    if hr > 0.3:
        return "AGN?"
    return "uncl"


def main():
    t = Table.read(CAT)
    df = t.to_pandas()
    for col in ("FIELD", "QUALITY"):
        if df[col].dtype == object:
            df[col] = df[col].apply(_dec)

    # join AllWISE cross-match on field + position (rounded RA key)
    w = pd.read_csv(WISE)
    df["_k"] = df["FIELD"] + "_" + df["RA"].round(5).astype(str)
    w["_k"] = w["FIELD"] + "_" + w["RA"].round(5).astype(str)
    wmap = w.set_index("_k")[["WISE_MATCH", "W1W2"]]
    df = df.join(wmap, on="_k")
    df["WISE_MATCH"] = df["WISE_MATCH"].fillna(False).astype(bool)

    df = df.sort_values(["FIELD", "RA"]).reset_index(drop=True)

    out = Table()
    out["ID"] = np.arange(1, len(df) + 1, dtype=np.int32)
    out["CXOU"] = np.asarray([cxou_name(r.RA, r.DEC) for r in df.itertuples()], dtype=str)
    out["Field"] = df["FIELD"].to_numpy(dtype=str)
    out["RAdeg"] = np.round(df["RA"].to_numpy(), 6)
    out["DEdeg"] = np.round(df["DEC"].to_numpy(), 6)
    out["Signif"] = np.round(df["SIGNIF"].to_numpy(), 2)
    out["NETb"] = np.round(df["NET_broad"].to_numpy(), 1)
    out["e_NETb"] = np.round(df["NETERR_broad"].to_numpy(), 1)
    out["NETs"] = np.round(df["NET_soft"].to_numpy(), 1)
    out["NETh"] = np.round(df["NET_hard"].to_numpy(), 1)
    out["HR"] = np.round(df["HR"].to_numpy(), 3)
    out["e_HR"] = np.round(df["HR_ERR"].to_numpy(), 3)
    out["Fabs"] = df["FLUX_ABS"].to_numpy()
    out["Funabs"] = df["FLUX_UNABS"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        loglx = np.log10(FOUR_PI_D2 * df["FLUX_UNABS"].to_numpy())
    out["logLX"] = np.round(loglx, 2)
    out["Qual"] = df["QUALITY"].to_numpy(dtype=str)
    out["Gaia"] = np.where(df["GAIA_MATCH"].to_numpy().astype(bool), "Y", "N")
    out["Gmag"] = np.round(df["GAIA_GMAG"].to_numpy(), 2)
    out["WISE"] = np.where(df["WISE_MATCH"].to_numpy(), "Y", "N")
    out["W1W2"] = np.round(df["W1W2"].to_numpy(), 3)
    out["Class"] = [classify(g, h, wi, w12) for g, h, wi, w12 in zip(
        df["GAIA_MATCH"].to_numpy().astype(bool), df["HR"].to_numpy(),
        df["WISE_MATCH"].to_numpy(), df["W1W2"].to_numpy())]

    # units + descriptions for the MRT/ReadMe
    meta = {
        "ID": ("", "Running source identifier"),
        "CXOU": ("", "IAU source name (CXOU Jhhmmss.s+ddmmss, truncated)"),
        "Field": ("", "ACIS-I pointing (S1,S2,N1,N2,N3)"),
        "RAdeg": ("deg", "Right ascension (J2000)"),
        "DEdeg": ("deg", "Declination (J2000)"),
        "Signif": ("", "wavdetect detection significance"),
        "NETb": ("ct", "Net counts, 0.5-7 keV"),
        "e_NETb": ("ct", "1-sigma error on NETb"),
        "NETs": ("ct", "Net counts, 0.5-2 keV (soft)"),
        "NETh": ("ct", "Net counts, 2-7 keV (hard)"),
        "HR": ("", "Hardness ratio (H-S)/(H+S), S=0.5-2, H=2-7 keV"),
        "e_HR": ("", "1-sigma error on HR"),
        "Fabs": ("erg / (s cm2)", "Absorbed flux, 0.5-7 keV"),
        "Funabs": ("erg / (s cm2)", "Deabsorbed flux, 0.5-7 keV"),
        "logLX": ("", "log10 L_X [erg/s], 0.5-7 keV, d=3.8 Mpc"),
        "Qual": ("", "Quality flag (good/marginal)"),
        "Gaia": ("", "Gaia DR3 counterpart within 1.5 arcsec (Y/N)"),
        "Gmag": ("mag", "Gaia DR3 G magnitude if matched"),
        "WISE": ("", "AllWISE counterpart (Y/N)"),
        "W1W2": ("mag", "AllWISE W1-W2 colour if matched"),
        "Class": ("", "Preliminary class (star/AGN/AGN?/uncl)"),
    }
    for col, (unit, desc) in meta.items():
        if unit:
            out[col].unit = unit
        out[col].description = desc

    # mask non-finite values so the MRT byte-by-byte writer can compute ranges
    from astropy.table import MaskedColumn
    for col in out.colnames:
        if np.issubdtype(out[col].dtype, np.floating):
            bad = ~np.isfinite(np.asarray(out[col], dtype=float))
            if bad.any():
                out[col] = MaskedColumn(out[col], mask=bad)

    os.makedirs(OUTDIR, exist_ok=True)
    fits_path = os.path.join(OUTDIR, "cena_catalog.fits")
    mrt_path = os.path.join(OUTDIR, "cena_catalog.mrt")
    for p in (fits_path, mrt_path):
        if os.path.exists(p):
            os.remove(p)
    out.write(fits_path, format="fits")
    ascii.write(out, mrt_path, format="mrt", overwrite=True)

    # printed stub for the manuscript (first 8 rows)
    stub = os.path.join(OUTDIR, "tab_catalog_stub.tex")
    cols = ["ID", "CXOU", "Field", "RAdeg", "DEdeg", "NETb", "HR", "logLX", "Qual", "Class"]
    with open(stub, "w") as f:
        f.write("% generated by scripts/make_published_catalog.py -- do not edit\n")
        f.write("\\begin{table*}\n\\caption{X-ray point-source catalogue of the "
                "Cen~A giant-lobe fields (first rows; full table of "
                f"{len(out)} sources available at the CDS).}}\n")
        f.write("\\label{tab:catalog}\n\\centering\n\\footnotesize\n")
        f.write("\\begin{tabular}{rllrrrrrll}\n\\toprule\n")
        f.write("ID & CXOU name & Field & RA & Dec & $N_{\\rm net}$ & HR & "
                "$\\log L_{\\rm X}$ & Qual. & Class \\\\\n")
        f.write(" & & & (deg) & (deg) & (ct) & & ($\\log$\\,erg\\,s$^{-1}$) & & "
                "\\\\\n\\midrule\n")
        for r in out[:8]:
            f.write(f"{r['ID']} & {r['CXOU']} & {r['Field']} & {r['RAdeg']:.5f} & "
                    f"{r['DEdeg']:.5f} & {r['NETb']:.0f} & {r['HR']:.2f} & "
                    f"{r['logLX']:.2f} & {r['Qual']} & {r['Class']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\tablefoot{$N_{\\rm net}$ is the broad-band ($0.5$--$7$\\,keV) "
                "net count; HR$=(H-S)/(H+S)$ with $S=0.5$--$2$ and $H=2$--$7$\\,keV "
                "(bounded Bayesian estimator, Sect.~\\ref{sec:detection}); "
                "$\\log L_{\\rm X}$ assumes $d=3.8$\\,Mpc. Qual.\\ is the photometric "
                "quality flag (good/marginal; Sect.~\\ref{sec:catalogue}). Class is "
                "the derived classification (star/AGN/uncl.\\ = unclassified; a "
                "trailing `?' denotes a tentative WISE-colour assignment). The full "
                "185-row table, including fluxes and Gaia/AllWISE counterparts, is "
                "available in electronic form at the CDS and in "
                "Appendix~\\ref{app:catalog}.}\n\\end{table*}\n")

    # report
    n = len(out)
    print(f"Wrote {n} sources -> {fits_path}")
    print(f"            -> {mrt_path}")
    print(f"            -> {stub}")
    print(f"Quality: good={np.sum(out['Qual']=='good')}  marginal={np.sum(out['Qual']=='marginal')}")
    print(f"Class:   " + "  ".join(f"{c}={np.sum(out['Class']==c)}" for c in ["star","AGN","AGN?","uncl"]))
    print(f"Gaia matches: {np.sum(out['Gaia']=='Y')}   WISE matches: {np.sum(out['WISE']=='Y')}")
    print(f"logLX range: {np.nanmin(out['logLX']):.2f} .. {np.nanmax(out['logLX']):.2f} (d={DIST_MPC} Mpc)")
    print(f"HR median: {np.nanmedian(out['HR']):.3f}")


if __name__ == "__main__":
    main()

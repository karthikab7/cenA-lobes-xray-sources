#!/usr/bin/env python3
"""
Science analysis + figures for the Cen A X-ray point-source census.

Consumes the final vetted catalogue (cenA/catalog/cenA_catalog_final.fits, from
vet_catalog.py) which already carries per-band net counts, broad-band absorbed +
unabsorbed model fluxes, HR, a CONFIRMED flag and a QUALITY flag (good/marginal).

Figure policy (agreed):
  * Sky map and HR diagram show ALL confirmed sources (185), styled by QUALITY
    (good vs marginal) so faint/marginal detections are transparent.
  * The cumulative XLF / logN-logS uses the GOOD subset (114) only, to avoid
    incompleteness bias from the marginal tail.

Also: per-field Gaia DR3 cross-match (foreground-star / optical-counterpart flag),
and 0.5-7 keV luminosities at D = 3.8 Mpc.

Run after: vet_catalog.py
Output: cenA/figures/*.pdf  and  cenA/catalog/cenA_catalog_paper.fits
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cena_plotstyle  # noqa (shared A&A style)
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

CAT_DIR  = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/catalog")
FIG_DIR  = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/figures")
GAIA_DIR = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/astrometry")
FINAL    = f"{CAT_DIR}/cenA_catalog_final.fits"
os.makedirs(FIG_DIR, exist_ok=True)

DISTANCE_MPC  = 3.8                          # Harris et al. 2010; standardised across paper/catalogue (was 3.82)
DISTANCE_CM   = DISTANCE_MPC * 3.0857e24
XMATCH_ARCSEC = 1.5
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
OID_OF = {v: k for k, v in FIELDS.items()}


def col_str(c):
    """FITS string columns read back as bytes; normalise to clean str array."""
    return np.array([x.decode().strip() if isinstance(x, (bytes, bytearray))
                     else str(x).strip() for x in c])


# ── Load vetted catalogue ───────────────────────────────────────────────────
print(f"Loading {FINAL} ...")
cat = Table.read(FINAL)
qual = col_str(cat["QUALITY"])
fld  = col_str(cat["FIELD"])
good = qual == "good"
print(f"  {len(cat)} confirmed sources ({good.sum()} good, {(~good).sum()} marginal)")

# ── Hardness ratio: background-marginalised intensity posterior ──────────────
# Appendix A of the paper.  The published values come from the posterior of
# scripts/hr_posterior.py (PK14), which marginalises the background over the
# background-aperture counts instead of fixing it at gross minus net, and keeps
# the source's leakage into the background aperture.  The product is built in
# catalogue order by paper1_cenA/kashyap_appendix_2026-09-18/work/pk14_hr.py
# (variant P1) and carries RA/Dec so the row order can be asserted.
# scripts/behr.py -- the superseded fixed-background sampler -- is the fallback
# so that this script still runs standalone; it reproduces the P1 HR only to a
# median 0.017, so the fallback must NOT be used for published numbers.
_PK14 = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/pk14_hr.fits"
hr_lam = hr_lo = hr_hi = None
try:
    from astropy.table import Table as _T
    _p = _T.read(_PK14)
    assert len(_p) == len(cat) and np.allclose(np.asarray(_p["RA"], float),
                                               np.asarray(cat["RA"], float)), \
        "posterior product is not in catalogue order"
    hr = np.asarray(_p["HR_P1"], float)
    hr_err = 0.5 * (np.asarray(_p["HI_P1"], float) - np.asarray(_p["LO_P1"], float))
    hr_lo = np.asarray(_p["HPDLO_P1"], float)
    hr_hi = np.asarray(_p["HPDHI_P1"], float)
    hr_lam = np.asarray(_p["LAM_P1"], float)
    print("  HR: background-marginalised posterior (PK14), 68% HPD intervals")
except Exception as _e:
    from behr import bayes_hr
    Sg = np.asarray(cat["GROSS_soft"], float) + np.asarray(cat["GROSS_medium"], float)
    Sn = np.asarray(cat["NET_soft"], float) + np.asarray(cat["NET_medium"], float)
    Hg = np.asarray(cat["GROSS_hard"], float)
    Hn = np.asarray(cat["NET_hard"], float)
    hr, hr_err = bayes_hr(Sg, Sg - Sn, Hg, Hg - Hn)
    print(f"  HR: PK14 product unavailable ({_e}); FELL BACK to the superseded "
          "fixed-background sampler -- do not publish these values")
cat["HR"] = hr
cat["HR_ERR"] = hr_err
print(f"  BEHR: median HR {np.median(hr):+.3f}, range [{hr.min():+.2f},{hr.max():+.2f}], "
      f"|HR|>1: {int(np.sum(np.abs(hr) > 1))}")

# ── Luminosities (prefer unabsorbed flux) ───────────────────────────────────
F = np.asarray(cat["FLUX_UNABS"], float)
F = np.where(np.isfinite(F) & (F > 0), F, np.asarray(cat["FLUX_ABS"], float))
Lx = 4*np.pi*DISTANCE_CM**2 * F
cat["LX_ERG_S"] = Lx
fin = np.isfinite(Lx) & (Lx > 0)
print(f"  Lx (0.5-7 keV): {Lx[fin].min():.2e} – {Lx[fin].max():.2e} erg/s")

# ── Per-field Gaia cross-match ──────────────────────────────────────────────
gaia_match = np.zeros(len(cat), bool); gaia_g = np.full(len(cat), np.nan)
for f in ["S1", "S2", "N1", "N2", "N3"]:
    gpath = f"{GAIA_DIR}/gaia_{OID_OF[f]}.fits"
    if not os.path.exists(gpath):
        continue
    m = fld == f
    if m.sum() == 0:
        continue
    g = Table.read(gpath)
    xc = SkyCoord(np.asarray(cat["RA"])[m]*u.deg, np.asarray(cat["DEC"])[m]*u.deg)
    gc = SkyCoord(np.asarray(g["RA"])*u.deg, np.asarray(g["DEC"])*u.deg)
    idx, sep, _ = xc.match_to_catalog_sky(gc)
    hit = sep.to(u.arcsec).value < XMATCH_ARCSEC
    sub = np.where(m)[0]
    gaia_match[sub[hit]] = True
    gaia_g[sub[hit]] = np.asarray(g["G_MAG"])[idx][hit]
cat["GAIA_MATCH"] = gaia_match
cat["GAIA_GMAG"]  = gaia_g
print(f"  Gaia optical counterparts (<{XMATCH_ARCSEC}\"): {gaia_match.sum()} "
      f"(foreground-star / AGN candidates)")

# ── Fig 1: HR diagram (all 185, colour-coded by HR) ─────────────────────────
fig, ax = plt.subplots(figsize=(7.2, 5.4))
# Abscissa: the posterior median aperture intensity lambda_S+lambda_H, which is
# strictly positive and so defined for the marginal sources, unlike the net
# counts.  Error bars are the asymmetric 68% HPD interval.
# Both come from the PK14 product loaded above; without it we fall back to the
# net counts and symmetric equal-tail bars so the script still runs.
if hr_lam is not None:
    net = hr_lam
    _yerr = np.vstack([np.clip(hr - hr_lo, 0, None), np.clip(hr_hi - hr, 0, None)])
    _xlabel = r"Aperture intensity $\lambda_S+\lambda_H$ (0.5$-$7 keV counts)"
else:
    net = np.asarray(cat["NET_broad"], float)
    _yerr = hr_err
    _xlabel = "Broad-band net counts (0.5$-$7 keV)"
ax.errorbar(net, hr, yerr=_yerr, fmt="none", ecolor="0.6", elinewidth=0.6,
            alpha=0.5, zorder=1)
sc = ax.scatter(net[good], hr[good], c=hr[good], cmap="Spectral_r", vmin=-1, vmax=1,
                s=70, edgecolors="k", linewidths=0.5, zorder=3,
                label=f"good ({good.sum()})")
ax.scatter(net[~good], hr[~good], c=hr[~good], cmap="Spectral_r", vmin=-1, vmax=1,
           s=42, marker="^", edgecolors="0.3", linewidths=0.4, alpha=0.85, zorder=2,
           label=f"marginal ({(~good).sum()})")
ax.axhline(0, color="k", lw=0.7, ls=":", alpha=0.7)
# locus of an unabsorbed Gamma=1.7 power law through the Galactic column toward
# Cen A, folded through the ACIS-I response (kashyap_review_2026-09-13/work/hr_vs_nh.py)
ax.axhline(-0.284, color="#1f6f8b", lw=0.9, ls="-.", alpha=0.9, zorder=1)
ax.text(0.995, -0.284 + 0.015, r"unabsorbed $\Gamma=1.7$",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=7, color="#1f6f8b")
# descriptive soft/intermediate/hard boundaries -- the caption of Fig. 2 refers to
# these, so they must be drawn (they were lost in the 2026-08-17 figure regeneration)
for _thr in (0.3, 0.8):
    ax.axhline(_thr, color="0.35", lw=0.8, ls="--", alpha=0.9, zorder=1)
    ax.text(0.995, _thr + 0.015, f"{_thr}", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color="0.35")
ax.set_xscale("log")
ax.set_xlabel(_xlabel)
ax.set_ylabel("HR $= (H-S)/(H+S)$")
ax.set_ylim(-1.05, 1.05)
ax.set_title("Cen A X-ray sources: hardness ratio")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("hardness ratio")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/cena_hr_diagram.pdf"); plt.close(fig)
print(f"  Saved: {FIG_DIR}/cena_hr_diagram.pdf")

# ── Fig 2: Sky map (all 185, colour by HR, marker by quality) ───────────────
fig, ax = plt.subplots(figsize=(8.4, 6.2))
ra = np.asarray(cat["RA"], float); dec = np.asarray(cat["DEC"], float)
sc = ax.scatter(ra[good], dec[good], c=hr[good], cmap="Spectral_r", vmin=-1, vmax=1,
                s=55, edgecolors="k", linewidths=0.4, label=f"good ({good.sum()})")
ax.scatter(ra[~good], dec[~good], c=hr[~good], cmap="Spectral_r", vmin=-1, vmax=1,
           s=30, marker="^", edgecolors="0.3", linewidths=0.3, alpha=0.85,
           label=f"marginal ({(~good).sum()})")
ax.scatter(ra[gaia_match], dec[gaia_match], s=120, facecolors="none",
           edgecolors="magenta", linewidths=1.4, label=f"Gaia match ({gaia_match.sum()})")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("hardness ratio")
ax.set_xlabel("R.A. (deg)"); ax.set_ylabel("Dec. (deg)"); ax.invert_xaxis()
ax.set_title(f"Cen A: {len(cat)} X-ray point sources (5 ACIS-I fields)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/cena_source_map.pdf"); plt.close(fig)
print(f"  Saved: {FIG_DIR}/cena_source_map.pdf")

# ── Fig 3: Cumulative XLF / logN-logS (GOOD subset only) ─────────────────────
Lg = Lx[good & fin]
Lg = np.sort(Lg)[::-1]
Ncum = np.arange(1, len(Lg)+1)
fig, ax = plt.subplots(figsize=(7, 5.2))
ax.step(Lg, Ncum, where="post", color="#2166ac", lw=2.4,
        label=f"This work (good, {len(Lg)})")
ax.fill_between(Lg, Ncum, step="post", color="#2166ac", alpha=0.15)
# power-law fit above the 20th percentile (avoid the incomplete faint end)
Lmin = np.percentile(Lg, 20); m = Lg > Lmin
if m.sum() > 5:
    a, b = np.polyfit(np.log10(Lg[m]), np.log10(Ncum[m]), 1)
    xx = np.linspace(np.log10(Lg[m].min()), np.log10(Lg[m].max()), 100)
    ax.plot(10**xx, 10**np.polyval([a, b], xx), "--", color="#b2182b", lw=2.2,
            label=fr"power law $\alpha={-a:.2f}$")
    print(f"  XLF cumulative slope alpha = {-a:.2f}")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$L_X$ (0.5–7 keV, erg s$^{-1}$)")
ax.set_ylabel(r"$N(>L_X)$")
ax.set_title("Cen A cumulative X-ray luminosity function")
ax.legend(loc="lower left", frameon=True)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/cena_xlf.pdf"); plt.close(fig)
print(f"  Saved: {FIG_DIR}/cena_xlf.pdf")

# ── Write enriched catalogue for the paper ──────────────────────────────────
out = f"{CAT_DIR}/cenA_catalog_paper.fits"
cat.write(out, overwrite=True)
cat.write(out.replace(".fits", ".csv"), overwrite=True, format="ascii.csv")
print(f"\nWritten: {out}  ({len(cat)} sources, +LX +Gaia +HR_ERR)")
print(f"Summary: {good.sum()} good / {(~good).sum()} marginal; "
      f"{gaia_match.sum()} Gaia matches; "
      f"HR median {np.nanmedian(hr):+.2f}; "
      f"Lx median {np.nanmedian(Lx[fin]):.2e} erg/s")
print("Done. Figures in cenA/figures/.")

#!/usr/bin/env python3
"""Analyse the injection-recovery runs.

1. Measured detection / selection probability versus true flux.
2. The analytic model of the paper (reanalysis work/selection.py) evaluated at
   each injected source's own pixel, with the aperture background as coded
   (nbkg * pi * psf^2, psf in arcsec: the units slip) and corrected
   (nbkg * pi * (psf/0.492)^2), for comparison with (1).
3. An empirical selection function P_sel(S) = P(recovered AND good AND
   measured flux above S_ref), on the common (Moretti) flux scale, and the
   expected number of CXB sources N_exp = A * int n(S) P_sel(S) dS, with a
   bootstrap over injected sources.  The measured-flux cut makes the Eddington
   scattering at S_ref part of the selection function.
"""
import glob, json
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from scipy.stats import poisson

RE = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
FT = "/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09"
R = 1.1979                      # paper's flux-scale factor (HI4PI alternative: 1.1595)
S_REF = 4.676e-15               # paper's reporting threshold, common scale
AREA = 0.5104                   # deg^2
K_S, K_B = 1.5410e-09, 1.3285e-09
N0, A1, A2, S0 = 6150.0, 1.82, 0.60, 1.48e-14


def moretti_N(S):
    return N0 * (2e-15) ** A1 / (S ** A1 + S0 ** (A1 - A2) * S ** A2)


def clim(B, thr=1e-6):
    B = np.asarray(B, float); C = np.ceil(B).astype(int) + 1
    for _ in range(400):
        bad = poisson.sf(C - 1, B) > thr
        if not bad.any(): break
        C = C + bad
    return C


def need_broad(Bb):
    N = np.ceil(Bb + 5.0).astype(int)
    for _ in range(500):
        net = N - Bb; bad = (net < 5) | (net < 3 * np.sqrt(np.clip(N + Bb, 0, None)))
        if not bad.any(): break
        N = N + bad
    return N


def p_model(S, Bs, Bb, Es, Eb, detect_only=False):
    """Analytic P(detected [and good]) for soft flux S (native scale) at one pixel each."""
    C = clim(Bs); need = need_broad(Bb)
    lam_s = S * Es / K_S + Bs
    if detect_only:
        return poisson.sf(C - 1, lam_s)
    lam_r = np.clip(S * Eb / K_B + Bb - lam_s, 1e-9, None)
    p = poisson.sf(np.maximum(C, need) - 1, lam_s)
    for j in range(int(max(1, (need - C).max()))):
        n = C + j; m = n < need
        p[m] += poisson.pmf(n[m], lam_s[m]) * poisson.sf(need[m] - n[m] - 1, lam_r[m])
    return p


obs = []
for f in sorted(glob.glob(f"{FT}/injection/15*/injections_*.fits")):
    o = int(f.split("_")[-1].split(".")[0]); obs += [o] * len(Table.read(f))
inj = vstack([Table.read(f) for f in sorted(glob.glob(f"{FT}/injection/15*/injections_*.fits"))])
inj["obsid"] = obs
print(f"{len(inj)} injected sources in {len(set(obs))} fields")

# analytic model at each injected pixel
mods = {k: np.empty(len(inj)) for k in ("det_bug", "det_fix", "sel_bug", "sel_fix")}
for o in sorted(set(obs)):
    m = np.asarray(inj["obsid"]) == o
    src = f"{RE}/sources/{o}"
    rd = lambda n: np.nan_to_num(fits.getdata(f"{src}/{o}_{n}").astype(float))
    es, eb, ps = rd("soft_thresh.expmap"), rd("broad_thresh.expmap"), rd("soft_thresh.psfmap")
    nbs = rd("soft_nbkg.fits") + rd("medium_nbkg.fits"); nbb = rd("broad_nbkg.fits")
    ix = np.round(np.asarray(inj["x"])[m]).astype(int) - 1; iy = np.round(np.asarray(inj["y"])[m]).astype(int) - 1
    S = np.asarray(inj["S"])[m]
    for tag, fac in (("bug", 1.0), ("fix", 1.0 / 0.492 ** 2)):
        ap = np.pi * ps[iy, ix] ** 2 * fac
        Bs, Bb = nbs[iy, ix] * ap, nbb[iy, ix] * ap
        mods[f"det_{tag}"][m] = p_model(S, Bs, Bb, es[iy, ix], eb[iy, ix], detect_only=True)
        mods[f"sel_{tag}"][m] = p_model(S, Bs, Bb, es[iy, ix], eb[iy, ix])
for k, v in mods.items():
    inj[k] = v

Sc = np.asarray(inj["S"]) * R
rec = np.asarray(inj["recovered"], bool); good = np.asarray(inj["good"], bool)
FLUXCAL = 0.961   # catalogue srcflux flux per count / response K (reanalysis logs/20_k_response.log)
Smeas_c = np.asarray(inj["S_meas"], float) * R * FLUXCAL
sel_det = rec & good                                  # in the good sample
sel_ref = sel_det & (Smeas_c > S_REF)                 # and above S_ref on measured flux

edges = np.logspace(np.log10(Sc.min()), np.log10(Sc.max()), 13)
print("\n  S_c bin centre   N   P(rec)  model_det(bug/fix)   P(rec&good)  model_sel(bug/fix)   P(sel>Sref)")
rowsb = []
for lo, hi in zip(edges[:-1], edges[1:]):
    b = (Sc >= lo) & (Sc < hi); n = b.sum()
    if n == 0: continue
    r = (np.sqrt(lo * hi), n, rec[b].mean(), inj["det_bug"][b].mean(), inj["det_fix"][b].mean(),
         sel_det[b].mean(), inj["sel_bug"][b].mean(), inj["sel_fix"][b].mean(), sel_ref[b].mean())
    rowsb.append(r)
    print("  %.2e  %4d   %.2f    %.2f / %.2f          %.2f         %.2f / %.2f          %.2f" % r)
Table(rows=rowsb, names=("S_c", "N", "P_rec", "det_bug", "det_fix", "P_good", "sel_bug", "sel_fix", "P_sel_ref")).write(
    f"{FT}/injection/recovery_vs_flux.csv", format="ascii.csv", overwrite=True)

# summed over all injections: observed vs predicted numbers
for k, obsv in (("det", rec), ("sel", sel_det)):
    print(f"\n{k}: observed {obsv.sum()}  predicted(bug) {inj[k+'_bug'].sum():.1f}  predicted(fix) {inj[k+'_fix'].sum():.1f}")

# empirical N_exp above S_ref: fit P_sel_ref(S) with a monotone logistic in log S
from scipy.optimize import minimize


def nll(p, x, y):
    a, b, c = p
    pr = np.clip(c / (1 + np.exp(-(x - a) / b)), 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))


x = np.log10(Sc)
fit = minimize(nll, [np.log10(6e-15), 0.15, 0.95], args=(x, sel_ref.astype(float)),
               bounds=[(-15.5, -13.0), (0.02, 1.0), (0.5, 1.0)])
a, b, c = fit.x
Sg = np.logspace(-15.8, -12.0, 2000); nS = -np.gradient(moretti_N(Sg), Sg)
P = c / (1 + np.exp(-(np.log10(Sg) - a) / b))
Nexp = AREA * np.trapezoid(nS * P, Sg)
rng = np.random.default_rng(1); boots = []
for _ in range(300):
    k = rng.integers(0, len(x), len(x))
    f2 = minimize(nll, fit.x, args=(x[k], sel_ref[k].astype(float)), bounds=[(-15.5, -13.0), (0.02, 1.0), (0.5, 1.0)])
    P2 = f2.x[2] / (1 + np.exp(-(np.log10(Sg) - f2.x[0]) / f2.x[1]))
    boots.append(AREA * np.trapezoid(nS * P2, Sg))
boots = np.array(boots)
S50 = 10 ** (a + b * np.log((c / 0.5) - 1)) if c > 0.5 else np.nan
print(f"\nempirical P_sel(>S_ref, measured): logistic centre log S={a:.3f} (S={10**a:.2e}), width {b:.3f}, plateau {c:.3f}")
print(f"empirical N_exp (above S_ref on measured flux, good sample) = {Nexp:.1f}  (bootstrap 68%: {np.percentile(boots,16):.1f}-{np.percentile(boots,84):.1f})")
json.dump({"N_exp_emp": Nexp, "boot16": float(np.percentile(boots, 16)), "boot84": float(np.percentile(boots, 84)),
           "logistic": [a, b, c], "n_inj": int(len(inj))}, open(f"{FT}/injection/empirical_Nexp.json", "w"), indent=1)
inj.write(f"{FT}/injection/all_injections.fits", overwrite=True)

# significance and 90% upper limits with the empirical expectation
from scipy import stats
def ul(nobs, ncxb, nst, sig, q=0.9):
    L = np.linspace(0, 150, 3001)
    d = np.linspace(-5*sig, 5*sig, 2001); w = stats.norm.pdf(d, 0, sig)
    lam = np.clip(ncxb*(1+d)[None, :] + nst + L[:, None], 1e-9, None)
    like = (stats.poisson.pmf(nobs, lam)*w[None, :]).sum(1); c = np.cumsum(like); c /= c[-1]
    return L[np.searchsorted(c, q)]
for lab, nobs, nst in (("catalogue as published (9 stars)", 112, 9), ("with 3 extra Gaia stars", 112, 12)):
    nagn = nobs - nst
    z = (nagn - Nexp)/np.sqrt(Nexp + (0.16*Nexp)**2)
    print(f"{lab}: N_AGN={nagn} vs N_exp_emp={Nexp:.1f} -> diff {nagn-Nexp:+.1f}, z={z:+.2f} (16% syst); "
          f"UL90 N_lobe < {ul(nobs, Nexp, nst, 0.16):.0f} (16%), < {ul(nobs, Nexp, nst, 0.0001):.0f} (fixed), < {ul(nobs, Nexp, nst, 0.30):.0f} (30%)")

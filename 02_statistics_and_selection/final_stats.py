"""Final matched observed-vs-expected test, systematics bracket, limit, logN-logS.

Observed and expected counts use identical band (0.5-2 keV), area (the 0.5104
deg^2 ACIS-I footprint), flux interval (S > S_ref), quality selection (the
"good" sample, modelled inside Omega), star exclusion, and sensitivity function.

The reference counts are Moretti et al. (2003) Eq. 2, verified against the
published paper: N(>S) = N_S (2e-15)^a1 / (S^a1 + S0^(a1-a2) S^a2), cgs, with
soft-band a1=1.82, a2=0.60, S0=1.48e-14, N_S=6150.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy.stats import poisson
import selection as SEL

PIX_AREA = (0.492/3600.0)**2
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)
CXB_SOFT = 7.53e-12
DIST_CM = 3.8*3.0857e24
SIG_MEAN = 0.15
RNG = np.random.default_rng(20260920)

om = np.load("omega_selection.npz")
Sg, om_sel, AREA = om["S"], om["om_sel"], float(om["area"])
frac = om_sel/AREA
S_REF = float(np.interp(0.50, frac, Sg))
S90 = float(np.interp(0.90, frac, Sg))

cat = Table.read("cat_matched.fits")
F = np.asarray(cat["fsoft"], float)
good = np.asarray(cat["good"], bool)
star = np.asarray(cat["star"], bool)
fld = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x)
                for x in cat["field"]])                      # FITS gives bytes
sel = good & np.isfinite(F) & (F > 0)

_cache = {}
def Om_scaled(S, scale=1.0):
    """Omega with the detection threshold scaled: scale<1 = more sensitive."""
    key = (round(scale, 4), float(np.min(S)), float(np.max(S)), len(np.atleast_1d(S)))
    if key in _cache: return _cache[key]
    C0 = SEL.cC.copy()
    SEL.cC = np.maximum(1, np.round(C0*scale)).astype(int)
    try:
        out = SEL.Omega(S)
    finally:
        SEL.cC = C0
    _cache[key] = out
    return out

def N_exp(Sref, scale=1.0, norm=1.0, Smax=1e-12, n=200):
    S = np.logspace(np.log10(Sref), np.log10(Smax), n)
    return float(np.trapezoid(-np.gradient(norm*moretti(S), S)*Om_scaled(S, scale), S))

print(f"reporting threshold S_ref = {S_REF:.3e} (50% coverage); S90 = {S90:.3e}\n")
print("=== MATCHED OBSERVED vs EXPECTED ===")
print(f"{'threshold':>12} {'cov':>5} {'N_obs':>6} {'N_star':>7} {'N_AGN':>6} {'N_exp':>7} {'ratio':>6} {'diff':>8}")
res = {}
for lab, Sref in [("S_ref (50%)", S_REF), ("S90 (90%)", S90)]:
    a = sel & (F > Sref)
    no, ns = int(a.sum()), int((a & star).sum())
    ne = N_exp(Sref)
    res[lab] = (Sref, no, ns, no-ns, ne)
    print(f"{lab:>12} {float(np.interp(Sref,Sg,frac)):5.2f} {no:6d} {ns:7d} {no-ns:6d} "
          f"{ne:7.1f} {(no-ns)/ne:6.2f} {(no-ns)-ne:+8.1f}")

S_REFv, N_obs, N_star, N_agn, N_cxb = res["S_ref (50%)"]

# ---- systematic bracket on the detection-threshold model --------------------
print("\n=== SYSTEMATIC: how much does the threshold model move N_exp? ===")
print(f"{'model':>34} {'median C_lim':>13} {'N_exp':>8} {'ratio obs/exp':>14}")
brackets = {}
for lab, sc in [("adopted Poisson, sigthresh=1e-6", 1.00),
                ("30% more sensitive", 0.70),
                ("30% less sensitive", 1.30),
                ("old Eq. 2 (n=3.3), for reference", None)]:
    if sc is None:
        d = np.load("sens_pixels.npz")
        cl_old_med = float(np.median(d["clim_old"]))
        sc_eq = cl_old_med/float(np.median(SEL.cC))
        ne = N_exp(S_REFv, scale=sc_eq)
        brackets[lab] = ne
        print(f"{lab:>34} {cl_old_med:13.1f} {ne:8.1f} {N_agn/ne:14.2f}")
    else:
        ne = N_exp(S_REFv, scale=sc)
        brackets[lab] = ne
        print(f"{lab:>34} {np.median(np.maximum(1,np.round(SEL.cC*sc))):13.1f} "
              f"{ne:8.1f} {N_agn/ne:14.2f}")

# flux-scale systematic, like for like (both with the full selection)
K0 = SEL.K_S
SEL.K_S = 1.4601e-09
ne_kemp = N_exp(S_REFv)
SEL.K_S = K0
print(f"\n  flux scale: response K={K0:.3e} -> N_exp={N_cxb:.1f}; "
      f"pipeline empirical K=1.460e-09 -> N_exp={ne_kemp:.1f} "
      f"({100*(ne_kemp/N_cxb-1):+.0f}%)")

# ---- per field --------------------------------------------------------------
print("\n=== PER FIELD (above S_ref) ===")
print(f"{'fld':>4} {'N_obs':>6} {'N_star':>7} {'N_AGN':>6} {'N_exp':>7} {'ratio':>6}")
ratios = []
for f_ in ["S1", "S2", "N1", "N2", "N3"]:
    m = sel & (F > S_REFv) & (fld == f_)
    no, ns = int(m.sum()), int((m & star).sum())
    ne = N_cxb/5.0
    ratios.append((no-ns)/ne)
    print(f"{f_:>4} {no:6d} {ns:7d} {no-ns:6d} {ne:7.1f} {(no-ns)/ne:6.2f}")
ratios = np.array(ratios)
scat = float(np.std(ratios, ddof=1))
pois = float(1/np.sqrt(N_cxb/5))
cv_extra = float(np.sqrt(max(scat**2 - pois**2, 0.0)))
sig_cv = cv_extra/np.sqrt(5)
SIG_BKG = float(np.hypot(SIG_MEAN, sig_cv))
print(f"  field-to-field ratio scatter {scat:.2f} vs Poisson {pois:.2f} "
      f"-> excess (cosmic) {cv_extra:.2f}, on the mean {sig_cv:.2f}")
print(f"  adopted sigma on N_exp = hypot(mean-norm {SIG_MEAN:.2f}, cosmic {sig_cv:.2f}) "
      f"= {SIG_BKG:.2f}")

# ---- limit on a lobe-associated population ----------------------------------
def marg_UL(nobs, ncxb, nstar, sig, CL=0.90, nmax=120):
    d = np.linspace(-0.9, 0.9, 721); wd = np.exp(-0.5*(d/sig)**2)
    nl = np.linspace(0, nmax, 6001)
    post = np.zeros_like(nl)
    for dj, wj in zip(d, wd):
        post += wj*poisson.pmf(nobs, np.clip(ncxb*(1+dj) + nstar + nl, 1e-9, None))
    post /= np.trapezoid(post, nl)
    c = np.cumsum(post); c /= c[-1]
    return float(nl[np.searchsorted(c, CL)])

sig_tot = float(np.hypot(SIG_BKG, (max(brackets.values())-min(brackets.values()))/2/N_cxb))
UL = marg_UL(N_obs, N_cxb, N_star, SIG_BKG)
UL_sys = marg_UL(N_obs, N_cxb, N_star, sig_tot)
print(f"\n=== LIMIT ON A LOBE-ASSOCIATED POPULATION (above S_ref) ===")
print(f"  90% UL on N_lobe, CXB norm + cosmic variance      : < {UL:.0f}")
print(f"  90% UL including the threshold-model bracket ({sig_tot:.0%}) : < {UL_sys:.0f}")
L_lim = 4*np.pi*DIST_CM**2*S_REFv
print(f"  equivalent luminosity at S_ref (d=3.8 Mpc): {L_lim:.2e} erg/s")

# ---- logN-logS --------------------------------------------------------------
a = sel & (F > S_REFv)
v = np.sort(F[a])[::-1]
Om_i = SEL.Omega(v)
N_corr = np.cumsum(1.0/Om_i)
boot = np.array([np.cumsum(RNG.poisson(1.0, size=len(v))/Om_i) for _ in range(500)])
lo, hi = np.percentile(boot, [16, 84], axis=0)
np.savez("lognlogs.npz", S=v, N=N_corr, lo=lo, hi=hi, S_ref=S_REFv, S90=S90,
         Om=Om_i, area=AREA, N_exp=N_cxb, N_obs=N_obs, N_star=N_star, N_agn=N_agn,
         UL=UL, UL_sys=UL_sys, sig_bkg=SIG_BKG, sig_tot=sig_tot, L_lim=L_lim,
         brackets=np.array(list(brackets.values())))
print(f"\n=== completeness-corrected logN-logS ({len(v)} sources above S_ref) ===")
for s in [5e-15, 1e-14, 3e-14]:
    if v.max() > s > v.min():
        i = int(np.searchsorted(-v, -s, side="right")) - 1
        if i >= 0:
            print(f"  S={s:.0e}: corrected {N_corr[i]:6.0f} (68% {lo[i]:.0f}-{hi[i]:.0f}) "
                  f"deg^-2   Moretti {moretti(s):6.0f}   ratio {N_corr[i]/moretti(s):.2f}")
print(f"\nresolved 0.5-2 keV flux above S_ref = {v.sum()/AREA:.2e} "
      f"= {100*v.sum()/AREA/CXB_SOFT:.0f}% of the soft CXB")

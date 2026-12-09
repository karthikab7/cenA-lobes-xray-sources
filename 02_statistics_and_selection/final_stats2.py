"""Matched observed-vs-expected test ON A COMMON FLUX SCALE.

Our catalogue fluxes are absorbed by the Galactic column toward Cen A
(N_H = 8.4e20); Moretti et al. (2003) built their counts with a conversion for
N_H = 1.6e20.  Both the source fluxes and the sensitivity are therefore
transformed to Moretti's scale by the response-derived factor R = 1.198 before
the comparison.  Everything else (band, area, quality selection, star
exclusion, sensitivity model) is matched as before.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy.stats import poisson
import selection as SEL

M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)
CXB_SOFT, DIST_CM = 7.53e-12, 3.8*3.0857e24
SIG_MEAN = 0.15
R = float(np.load("flux_scale.npz")["R"])
RNG = np.random.default_rng(20260920)

SEL.K_S = SEL.K_S*R                      # counts -> flux on Moretti's scale
print(f"flux-scale correction R = {R:.4f}; K_soft -> {SEL.K_S:.4e}\n")

Sg = np.logspace(-15.4, -12.0, 60)
om = SEL.Omega(Sg)
AREA = SEL.AREA
frac = om/AREA
S_REF = float(np.interp(0.50, frac, Sg))
S90 = float(np.interp(0.90, frac, Sg))
print(f"on the common scale: 50% coverage at {S_REF:.3e}, 90% at {S90:.3e}")

cat = Table.read("cat_matched.fits")
F = np.asarray(cat["fsoft"], float)*R
good = np.asarray(cat["good"], bool)
star = np.asarray(cat["star"], bool)
fld = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in cat["field"]])
sel = good & np.isfinite(F) & (F > 0)

def N_exp(Sref, norm=1.0, n=150):
    S = np.logspace(np.log10(Sref), -12.0, n)
    return float(np.trapezoid(-np.gradient(norm*moretti(S), S)*SEL.Omega(S), S))

print(f"\n{'threshold':>12} {'cov':>5} {'N_obs':>6} {'N_star':>7} {'N_AGN':>6} {'N_exp':>7} {'ratio':>6} {'diff':>8}")
out = {}
for lab, Sref in [("S_ref (50%)", S_REF), ("S90 (90%)", S90)]:
    a = sel & (F > Sref)
    no, ns = int(a.sum()), int((a & star).sum())
    ne = N_exp(Sref)
    out[lab] = (Sref, no, ns, no-ns, ne)
    print(f"{lab:>12} {float(np.interp(Sref,Sg,frac)):5.2f} {no:6d} {ns:7d} {no-ns:6d} "
          f"{ne:7.1f} {(no-ns)/ne:6.2f} {(no-ns)-ne:+8.1f}")

S_REFv, N_obs, N_star, N_agn, N_cxb = out["S_ref (50%)"]

print("\n=== per field (above S_ref, common scale) ===")
ratios = []
for f_ in ["S1", "S2", "N1", "N2", "N3"]:
    m = sel & (F > S_REFv) & (fld == f_)
    no, ns = int(m.sum()), int((m & star).sum())
    ratios.append((no-ns)/(N_cxb/5))
    print(f"  {f_}: N_obs={no:3d} N_star={ns:2d} N_AGN={no-ns:3d} "
          f"N_exp={N_cxb/5:5.1f} ratio={(no-ns)/(N_cxb/5):.2f}")
ratios = np.array(ratios)
scat = float(np.std(ratios, ddof=1)); pois = float(1/np.sqrt(N_cxb/5))
cv = float(np.sqrt(max(scat**2 - pois**2, 0)))/np.sqrt(5)
SIG = float(np.hypot(SIG_MEAN, cv))
print(f"  scatter {scat:.2f} vs Poisson {pois:.2f} -> cosmic {cv:.2f}; sigma_bkg={SIG:.2f}")

p_lo = poisson.cdf(N_agn, N_cxb); p_hi = poisson.sf(N_agn-1, N_cxb)
print(f"\n  Poisson-only two-sided P = {min(1.0, 2*min(p_lo, p_hi)):.3f}")
# with the systematic folded in
z = (N_agn - N_cxb)/np.sqrt(N_cxb + (SIG*N_cxb)**2)
print(f"  including the {SIG:.0%} systematic on N_exp: {z:+.1f} sigma")

def marg_UL(nobs, ncxb, nstar, sig, CL=0.90, nmax=120):
    d = np.linspace(-0.9, 0.9, 721); wd = np.exp(-0.5*(d/sig)**2)
    nl = np.linspace(0, nmax, 6001); post = np.zeros_like(nl)
    for dj, wj in zip(d, wd):
        post += wj*poisson.pmf(nobs, np.clip(ncxb*(1+dj) + nstar + nl, 1e-9, None))
    post /= np.trapezoid(post, nl); c = np.cumsum(post); c /= c[-1]
    return float(nl[np.searchsorted(c, CL)])

UL = marg_UL(N_obs, N_cxb, N_star, SIG)
UL_fix = marg_UL(N_obs, N_cxb, N_star, 1e-3)
UL_30 = marg_UL(N_obs, N_cxb, N_star, 0.30)
L_lim = 4*np.pi*DIST_CM**2*S_REFv/R      # luminosity uses the OBSERVED flux
print(f"\n=== 90% UPPER LIMIT ON A LOBE-ASSOCIATED POPULATION ===")
print(f"  marginalised (sigma={SIG:.0%})  : N_lobe < {UL:.0f}")
print(f"  CXB normalisation fixed       : N_lobe < {UL_fix:.0f}")
print(f"  conservative (sigma=30%)      : N_lobe < {UL_30:.0f}")
print(f"  equivalent luminosity at S_ref (observed flux, d=3.8 Mpc): {L_lim:.2e} erg/s")

a = sel & (F > S_REFv)
v = np.sort(F[a])[::-1]
Om_i = SEL.Omega(v)
N_corr = np.cumsum(1.0/Om_i)
boot = np.array([np.cumsum(RNG.poisson(1.0, size=len(v))/Om_i) for _ in range(500)])
lo, hi = np.percentile(boot, [16, 84], axis=0)
print(f"\n=== completeness-corrected logN-logS on the common scale ({len(v)} sources) ===")
for s in [5e-15, 1e-14, 3e-14]:
    if v.max() > s > v.min():
        i = int(np.searchsorted(-v, -s, side="right")) - 1
        if i >= 0:
            print(f"  S={s:.0e}: {N_corr[i]:6.0f} (68% {lo[i]:.0f}-{hi[i]:.0f}) deg^-2   "
                  f"Moretti {moretti(s):6.0f}   ratio {N_corr[i]/moretti(s):.2f}")
res_flux = v.sum()/AREA
print(f"\nresolved 0.5-2 keV flux above S_ref = {res_flux:.2e} "
      f"= {100*res_flux/CXB_SOFT:.0f}% of the soft CXB")
np.savez("final_common_scale.npz", S=v, N=N_corr, lo=lo, hi=hi, S_ref=S_REFv,
         S90=S90, Om=Om_i, area=AREA, N_exp=N_cxb, N_obs=N_obs, N_star=N_star,
         N_agn=N_agn, UL=UL, UL_fix=UL_fix, UL_30=UL_30, sig=SIG, L_lim=L_lim,
         R=R, z=z, Sg=Sg, om=om, res_flux=res_flux)
print("\nwrote final_common_scale.npz")

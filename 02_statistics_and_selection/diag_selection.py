"""Diagnose the deficit: which selection does Omega(S) actually describe?

Omega(S) as built models the SOFT-BAND DETECTION probability only.  The science
sample additionally requires the broad-band quality cut (NET_broad >= 5 and
SRC_SIGNIFICANCE >= 3), which Omega does not model.  If that cut is what removes
the "missing" sources, the deficit is a selection artefact, not a shortfall of
background AGN.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy.stats import poisson

PIX_AREA = (0.492/3600.0)**2
K_RESP = 1.5719e-09
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)

d = np.load("sens_pixels.npz")
B, EXP, CLIM = d["B"], d["exp"], d["clim"]
AREA = float(d["area_geom"])
cl_max = int(min(CLIM.max(), 200)); nbe = 80
le = np.log10(EXP); be = np.linspace(le.min(), le.max()+1e-9, nbe+1)
flat = np.clip(CLIM,0,cl_max).astype(int)*nbe + np.clip(np.digitize(le, be)-1, 0, nbe-1)
npix = np.bincount(flat, minlength=(cl_max+1)*nbe)
sumB = np.bincount(flat, weights=B, minlength=(cl_max+1)*nbe)
sumE = np.bincount(flat, weights=EXP, minlength=(cl_max+1)*nbe)
k = npix > 0
cn, cB, cE = npix[k], sumB[k]/npix[k], sumE[k]/npix[k]
cC = (np.arange(len(npix))[k] // nbe).astype(int)
def Omega(S):
    return np.array([np.sum(cn*poisson.sf(cC-1, cB+s*cE/K_RESP))*PIX_AREA
                     for s in np.atleast_1d(S)])

cat = Table.read("cat_matched.fits")
F = np.asarray(cat["fsoft"], float)
good = np.asarray(cat["good"], bool)
star = np.asarray(cat["star"], bool)
fin = np.isfinite(F) & (F > 0)

print("sample sizes (soft flux > 0):")
print(f"  all photometrically confirmed : {int(fin.sum())}")
print(f"  'good' (broad NET>=5, signif>=3): {int((fin & good).sum())}")
print(f"  marginal (confirmed, not good) : {int((fin & ~good).sum())}")

om = np.load("omega_curves_new.npz")
S50, S90 = float(om["S50"]), float(om["S90"])

def nexp_above(Sref):
    Sg = np.logspace(np.log10(Sref), -12.0, 400)
    return float(np.trapezoid(-np.gradient(moretti(Sg), Sg)*Omega(Sg), Sg))

print(f"\n=== observed vs expected above S50 = {S50:.2e} and S90 = {S90:.2e} ===")
for lab, Sref in [("S50", S50), ("S90", S90)]:
    ne = nexp_above(Sref)
    for sname, smask in [("good only", fin & good), ("all confirmed", fin)]:
        a = smask & (F > Sref)
        n = int(a.sum()); ns = int((a & star).sum())
        print(f"  {lab} {sname:14s}: N_obs={n:4d}  N_star={ns:3d}  N_AGN={n-ns:4d}  "
              f"N_exp={ne:6.1f}  ratio={((n-ns)/ne):.2f}")

print("\n=== differential: detected vs expected per flux octave (all confirmed) ===")
edges = np.logspace(np.log10(S90*0.25), -12.8, 10)
print(f"{'flux bin':>26} {'cov':>5} {'obs_good':>9} {'obs_all':>8} {'expected':>9} {'all/exp':>8}")
for i in range(len(edges)-1):
    lo, hi = edges[i], edges[i+1]
    Sg = np.logspace(np.log10(lo), np.log10(hi), 60)
    exp_n = float(np.trapezoid(-np.gradient(moretti(Sg), Sg)*Omega(Sg), Sg))
    og = int(((F > lo) & (F <= hi) & fin & good & ~star).sum())
    oa = int(((F > lo) & (F <= hi) & fin & ~star).sum())
    cov = float(Omega(np.sqrt(lo*hi))[0]/AREA)
    print(f"  {lo:.2e} - {hi:.2e} {cov:5.2f} {og:9d} {oa:8d} {exp_n:9.1f} "
          f"{(oa/exp_n if exp_n>0 else np.nan):8.2f}")

"""Validation for Appendix A.2 (v4): exact Jeffreys mixture (scripts/hr_mixture.py) and the old production
quadrature (reanalysis scripts/hr_posterior.quad) against an independent adaptive integration of Eq. (A.2)
(b = v^2 substitution removes the b^-1/2 singularity; scipy quad), on 30 real band-source combinations
chosen as in validate_eq16.py (the 4 brightest + 26 at random, seed 7) from the 194-source ingredients."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy import integrate
from scipy.special import logsumexp
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts"); sys.path.insert(0, "scripts")
import hr_posterior as P, hr_mixture as M
t = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/pk14_ingredients.fits")
rows = []
for i in range(len(t)):
    cs, cm = float(t["C_soft"][i]), float(t["C_medium"][i])
    w = np.array([cs, cm]) if (cs + cm) > 0 else np.array([.5, .5]); w /= w.sum()
    fS = w[0]*float(t["f_soft"][i]) + w[1]*float(t["f_medium"][i]); gS = w[0]*float(t["g_soft"][i]) + w[1]*float(t["g_medium"][i])
    rows.append((cs+cm, float(t["B_soft"][i])+float(t["B_medium"][i]), float(t["Om_s_soft"][i]), float(t["Om_b_soft"][i]), gS/max(fS, 1e-6), f"{i}S"))
    rows.append((float(t["C_hard"][i]), float(t["B_hard"][i]), float(t["Om_s_hard"][i]), float(t["Om_b_hard"][i]),
                 float(t["g_hard"][i])/max(float(t["f_hard"][i]), 1e-6), f"{i}H"))
rng = np.random.default_rng(7); order = np.argsort([-r[0] for r in rows])
pick = list(order[:4]) + list(rng.choice(order[4:], 26, replace=False))
em, eq, dl = [], [], []
for k in pick:
    C, B, Os, Ob, gam, tag = rows[k]
    lam = np.linspace(0, C + 10*np.sqrt(C + 1) + 12, 1500)[1:]
    ref = C*np.log(C + 1) - (C + 1) + B*np.log(B + 1) - (B + 1)
    vmax = np.sqrt((B + 12*np.sqrt(B + 1) + 12)/Ob)
    f = lambda v, l: 2*np.exp(C*np.log(l + Os*v*v) - (l + Os*v*v) + B*np.log(gam*l + Ob*v*v) - (gam*l + Ob*v*v) - ref)
    pi = np.array([integrate.quad(f, 0, vmax, args=(l,), limit=200, epsabs=0, epsrel=1e-10)[0] for l in lam])/np.sqrt(lam)
    lw, sh = M.log_weights(C, B, Os, Ob, 1.0, gam, 0.5)
    from scipy.stats import gamma as G
    lp = logsumexp(lw[:, None] + G.logpdf(lam[None, :], sh[:, None], scale=1/(1 + gam)), axis=0)
    pm = np.exp(lp - lp.max()); pi = pi/pi.max()
    med = lambda p: np.interp(0.5, *(lambda c: (c/c[-1], lam))(integrate.cumulative_trapezoid(p, lam, initial=0)))
    mi, mm = med(pi), med(pm)
    u, pq = P.quad(C, B, Os, Ob, 1.0, gam, prior="jeffreys"); cq = np.cumsum(pq); cq /= cq[-1]; mq = np.interp(0.5, cq, u**2)
    m = pi > 1e-4
    dl.append(np.max(np.abs(np.log(pm[m]) - np.log(pi[m]))))
    em.append(abs(mm - mi)/mi); eq.append(abs(mq - mi)/mi)
    print(f"{tag:>5s} C={C:5.0f} B={B:4.0f}  median: independent {mi:9.4f} mixture {mm:9.4f} old-quad {mq:9.4f}  max|dlnp| {dl[-1]:.1e}")
em, eq = np.array(em), np.array(eq)
print(f"\nC range {min(rows[k][0] for k in pick):.0f}-{max(rows[k][0] for k in pick):.0f}; mixture vs independent: median rel. error "
      f"median {np.median(em):.1e} worst {em.max():.1e}; max|dlnp| (p>1e-4 peak) worst {max(dl):.1e}")
print(f"old production quadrature vs independent: median rel. error median {np.median(eq):.1e} worst {eq.max():.1e}; "
      f">1% off for {(eq > 0.01).sum()} of {len(eq)}")

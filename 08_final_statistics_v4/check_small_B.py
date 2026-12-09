"""Independent check of one small-B case: integrate over b with b = v^2 (removes the
b^-1/2 singularity) using scipy quad, and compare with the mixture and the production quadrature."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy import integrate
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
sys.path.insert(0, "scripts")
import hr_posterior as P
from validate_jeffreys_mixture import jeffreys_mixture, rows
import validate_jeffreys_mixture as V
for tag in sys.argv[1:]:
    C, B, Os, Ob, gam, _ = [r for r in rows if r[5] == tag][0]
    lam = np.linspace(1e-4, C + 8*np.sqrt(C+1) + 10, 600)
    def integrand(v, l):
        b = v*v; ms, mb = l + Os*b, gam*l + Ob*b
        return 2*np.exp(C*np.log(ms) - ms + B*np.log(mb) - mb - ref)   # b^-1/2 db = 2 dv
    ref = C*np.log(C+1) - (C+1) + B*np.log(B+1) - (B+1)
    pl = np.array([integrate.quad(integrand, 0, np.sqrt((B+10*np.sqrt(B+1)+10)/Ob), args=(l,), limit=200)[0] for l in lam]) / np.sqrt(lam)
    cdf = integrate.cumulative_trapezoid(pl, lam, initial=0); cdf /= cdf[-1]
    m_ind = np.interp(0.5, cdf, lam)
    pa = np.exp(jeffreys_mixture(lam, C, B, Os, Ob, gam)); ca = integrate.cumulative_trapezoid(pa, lam, initial=0); ca /= ca[-1]
    u, p = P.quad(C, B, Os, Ob, 1.0, gam, prior="jeffreys"); cq = np.cumsum(p); cq /= cq[-1]
    print(f"{tag}: C={C:.0f} B={B:.0f}  median lam: independent {m_ind:.4f}  mixture {np.interp(0.5, ca, lam):.4f}  production quad {np.interp(0.5, cq, u**2):.4f}")

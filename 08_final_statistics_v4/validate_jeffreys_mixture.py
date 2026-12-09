#!/usr/bin/env python3
"""Validate the adopted Jeffreys-prior posterior (quadrature) against its exact
finite-mixture form, on the same 30 real band-source combinations as
kashyap_appendix_2026-09-18/work/validate_eq16.py (the flat-prior check).

With p(lam) ~ lam^-1/2 and p(b) ~ b^-1/2, expanding mu_s^C and mu_b^B and
integrating over b gives, in the aperture frame (f=1, g=gamma),
  p(lam|C,B) ~ e^{-(1+gamma) lam} sum_{k=0}^{C} sum_{j=0}^{B} w'_kj lam^{k+j-1/2}
  w'_kj = gamma^j Om_s^{C-k} Om_b^{B-j} / [k! j! (C-k)! (B-j)!]
          * Gamma(C-k+B-j+1/2) / (Om_s+Om_b)^{C-k+B-j+1/2}
i.e. a finite mixture of gamma densities of shape k+j+1/2 (integer sums).
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
from scipy.special import gammaln, logsumexp
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import hr_posterior as P

t = Table.read("/home/hashirama/research/paper1_cenA/kashyap_appendix_2026-09-18/work/pk14_ingredients.fits")


def jeffreys_mixture(s, C, B, Os, Ob, gam):
    C, B = int(round(C)), int(round(B))
    s = np.atleast_1d(np.asarray(s, float))
    k = np.arange(C + 1)[:, None, None]; j = np.arange(B + 1)[None, :, None]; ss = s[None, None, :]
    with np.errstate(divide="ignore"):
        lt = ((k + j - 0.5) * np.log(ss + 1e-300) + j * np.log(gam + 1e-300)
              - gammaln(k + 1) - gammaln(C - k + 1) + (C - k) * np.log(Os)
              - gammaln(j + 1) - gammaln(B - j + 1) + (B - j) * np.log(Ob)
              + gammaln(C - k + B - j + 0.5) - (C - k + B - j + 0.5) * np.log(Os + Ob))
    out = logsumexp(lt, axis=(0, 1)) - (1 + gam) * s
    return out - out.max()


rows = []
for i in range(len(t)):
    cs, cm = float(t["C_soft"][i]), float(t["C_medium"][i])
    w = np.array([cs, cm]) if (cs + cm) > 0 else np.array([.5, .5]); w /= w.sum()
    fS = w[0]*float(t["f_soft"][i]) + w[1]*float(t["f_medium"][i])
    gS = w[0]*float(t["g_soft"][i]) + w[1]*float(t["g_medium"][i])
    rows.append((cs+cm, float(t["B_soft"][i])+float(t["B_medium"][i]),
                 float(t["Om_s_soft"][i]), float(t["Om_b_soft"][i]), gS/max(fS, 1e-6), f"{i}S"))
    rows.append((float(t["C_hard"][i]), float(t["B_hard"][i]), float(t["Om_s_hard"][i]),
                 float(t["Om_b_hard"][i]), float(t["g_hard"][i])/max(float(t["f_hard"][i]), 1e-6), f"{i}H"))

if __name__ == "__main__":
    rng = np.random.default_rng(7)                      # same selection as validate_eq16.py
    order = np.argsort([-r[0] for r in rows])
    pick = list(order[:4]) + list(rng.choice(order[4:], 26, replace=False))
    dl, rel = [], []
    for k in pick:
        C, B, Os, Ob, gam, tag = rows[k]
        u, p = P.quad(C, B, Os, Ob, 1.0, gam, prior="jeffreys")     # density in u = sqrt(s)
        s = u**2
        pa = np.exp(jeffreys_mixture(s, C, B, Os, Ob, gam)) * 2*u   # mixture, transformed to u
        pa[0] = pa[1] if not np.isfinite(pa[0]) else pa[0]
        pa = pa/np.trapezoid(pa, u)
        m = (p > p.max()*1e-6) & (u > 0)
        d = np.abs(np.log(p[m]) - np.log(pa[m])); d -= 0                # both normalised
        dlp = float(np.max(np.abs(np.log(p[m]/pa[m]) - np.median(np.log(p[m]/pa[m])))))
        cq = np.cumsum(p); cq /= cq[-1]; ca = np.cumsum(pa); ca /= ca[-1]
        mq, ma = np.interp(0.5, cq, s), np.interp(0.5, ca, s)
        r = abs(mq - ma)/max(ma, 1e-9)
        dl.append(dlp); rel.append(r)
        print(f"  {tag:>6s} C={C:5.0f} B={B:5.0f} g/f={gam:6.3f}  max|dlogp|={dlp:.2e}  "
              f"median lam: {mq:10.4f} vs {ma:10.4f}  rel {r:.2e}")
    dl, rel = np.array(dl), np.array(rel)
    print(f"\nJeffreys priors, {len(pick)} combinations: max|dlogp| median {np.median(dl):.1e}, "
          f"worst {dl.max():.1e} (at {pick and rows[pick[int(dl.argmax())]][5]}, C={rows[pick[int(dl.argmax())]][0]:.0f}); "
          f"relative posterior-median error median {np.median(rel):.1e}, worst {rel.max():.1e}")

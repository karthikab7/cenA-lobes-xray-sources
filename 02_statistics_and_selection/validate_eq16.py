"""Validate the quadrature against PK14 Eq. 16 across the real catalogue.

Runs both routes with matching (flat) priors on a spread of real (C,B,areas,
gamma=g/f) combinations spanning the catalogue, including the brightest source.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
import sys
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import hr_posterior as P

t = Table.read("pk14_ingredients.fits")
rows = []
for i in range(len(t)):
    cs, cm = float(t["C_soft"][i]), float(t["C_medium"][i])
    w = np.array([cs, cm]) if (cs + cm) > 0 else np.array([.5, .5]); w /= w.sum()
    fS = w[0]*float(t["f_soft"][i]) + w[1]*float(t["f_medium"][i])
    gS = w[0]*float(t["g_soft"][i]) + w[1]*float(t["g_medium"][i])
    rows.append((cs+cm, float(t["B_soft"][i])+float(t["B_medium"][i]),
                 float(t["Om_s_soft"][i]), float(t["Om_b_soft"][i]), gS/max(fS,1e-6), f"{i}S"))
    rows.append((float(t["C_hard"][i]), float(t["B_hard"][i]), float(t["Om_s_hard"][i]),
                 float(t["Om_b_hard"][i]), float(t["g_hard"][i])/max(float(t["f_hard"][i]),1e-6), f"{i}H"))

rng = np.random.default_rng(7)
order = np.argsort([-r[0] for r in rows])
pick = list(order[:4]) + list(rng.choice(order[4:], 26, replace=False))
worst_lp, worst_med, worst_id = 0.0, 0.0, ""
for k in pick:
    C, B, Os, Ob, gam, tag = rows[k]
    u, p = P.quad(C, B, Os, Ob, 1.0, gam, prior="flat")
    s = u**2
    lq = np.log(p/(2*u + 1e-300) + 1e-300)
    la = P.pk14_eq16(s, C, B, Os, Ob, 1.0, gam)
    m = p > p.max()*1e-6
    dlp = np.abs((lq - lq[m].max()) - (la - la[m].max()))[m].max()
    cdf = np.cumsum(p); cdf /= cdf[-1]; mq = np.interp(0.5, cdf, s)
    pa = np.exp(la)*2*u; ca = np.cumsum(pa); ca /= ca[-1]; ma = np.interp(0.5, ca, s)
    rel = abs(mq-ma)/max(ma, 1e-9)
    if dlp > worst_lp: worst_lp, worst_id = dlp, tag
    worst_med = max(worst_med, rel)
    print(f"  {tag:>6s} C={C:5.0f} B={B:5.0f} g/f={gam:6.3f}  max|dlogp|={dlp:.2e}  "
          f"median s: {mq:10.4f} vs {ma:10.4f}  rel {rel:.2e}")
print(f"\nWORST over {len(pick)} real band-source combinations: "
      f"max|dlogp| = {worst_lp:.1e} (at {worst_id}), max relative median error = {worst_med:.1e}")

"""Robustness of the 12-star subtraction (11-07 check).
For each Gaia 'star' above S_ref: chance probability of an unrelated Gaia source at least as
bright as the matched one within the adopted radius max(1.5", 3 ePos), using the field's
0.4-deg Gaia cone (as in followup_tests gaia_radius_check.py). Then N_AGN, excess and the
90% upper limit (stats_v4.ul, same sigma) if the k least secure stars are reclassified as AGN."""
import json, sys
import numpy as np
from astropy.table import Table
from scipy import stats
V6 = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06"
AST = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/astrometry"
F2O = {"S1": 15199, "S2": 15200, "N1": 15201, "N2": 15202, "N3": 15203}
R, S_REF = 1.1979, 4.676e-15
J = json.load(open(f"{V6}/out/stats_v4.json"))
c = Table.read(f"{V6}/anc/cena_catalog.fits"); s = lambda k: np.array([str(x).strip() for x in c[k]])
F = np.asarray(c["Fsoft"], float) * R
gd = (s("Good") == "Y") & np.isfinite(F) & (F > 0)
above = gd & (F > S_REF); star = s("Class") == "star"
idx = np.where(above & star)[0]
gaia = {f: Table.read(f"{AST}/gaia_{o}.fits") for f, o in F2O.items()}
rows = []
for i in idx:
    g = gaia[s("Field")[i]]; gm = np.asarray(g["G_MAG"], float)
    area = np.pi * 0.4**2
    rad = max(1.5, 3 * float(c["ePos"][i])) / 3600
    Gi = float(c["Gmag"][i])
    rho = np.sum(np.isfinite(gm) & (gm <= Gi)) / area
    p = 1 - np.exp(-rho * np.pi * rad**2)
    rows.append((int(c["ID"][i]), s("Field")[i], Gi, rad * 3600, float(c["HR"][i]), p))
rows.sort(key=lambda r: -r[5])
print(" ID field     G   r(\")    HR   P_chance")
for r in rows: print(f"{r[0]:3d} {r[1]:>5} {r[2]:6.2f} {r[3]:5.2f} {r[4]:6.2f}  {r[5]:.2e}")
pc = np.array([r[5] for r in rows]); print(f"expected chance matches among the {len(rows)} stars: {pc.sum():.3f}")
print(f"P(>=1 chance) = {1 - np.prod(1 - pc):.3f}")

sys.path.insert(0, f"{V6}/scripts")
def ul(nobs, ncxb, nst, sig, q=0.9):
    L = np.linspace(0, 160, 3201); d = np.linspace(-5*sig, 5*sig, 2001); w = stats.norm.pdf(d, 0, sig)
    lam = np.clip(ncxb*(1 + d)[None, :] + nst + L[:, None], 1e-9, None)
    cc = np.cumsum((stats.poisson.pmf(nobs, lam)*w[None, :]).sum(1)); cc /= cc[-1]
    return float(L[np.searchsorted(cc, q)])
NO, NS, NE, SIG = J["N_obs"], J["N_star"], J["N_exp"], J["sig_bkg"]
print(f"\nN_obs={NO} N_star={NS} N_exp={NE:.2f} sigma={SIG:.3f}")
for k in range(0, 5):
    na = NO - (NS - k); ex = na - NE
    print(f"k={k}: N_AGN={na} excess={ex:+.1f} ({ex/np.sqrt(NE + (SIG*NE)**2):+.2f} sigma)  UL90={ul(NO, NE, NS - k, SIG):.1f}")

# X-ray-to-optical flux ratio, log(fX/fopt) = log fX + G/2.5 + 5.37 (Maccacaro et al. 1988 form,
# G used for V); AGN typically -1 to +1, coronal stars below about -1.
print("\n ID     G   F(0.5-2, common scale)  log fX/fopt")
for i in idx:
    print(f"{int(c['ID'][i]):3d} {float(c['Gmag'][i]):6.2f}  {F[i]:.2e}   {np.log10(F[i]) + float(c['Gmag'][i])/2.5 + 5.37:+.2f}")

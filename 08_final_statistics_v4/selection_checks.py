"""Selection-function checks asked for on 11-07:
(1) share of N_exp from true fluxes outside the injected range (logistic extrapolation);
(2) N_exp from a non-parametric (binned) P_ref inside the injected range, plateau held at the
    top-bin value above it and zero below it;
(3) bound from the 7% of the footprint not sampled by injections (>25" exclusion): N_exp and
    the 90% limit if completeness there were zero instead of equal to the rest.
Reuses stats_v4.py definitions verbatim by importing them (run from this folder)."""
import sys, io, contextlib
import numpy as np
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/scripts")
with contextlib.redirect_stdout(io.StringIO()):
    import stats_v4 as S
x, ref, Sg, p = S.x, S.ref, S.Sg, S.p_ref
nS = -np.gradient(S.moretti_N(Sg), Sg)
lo, hi = 10**x.min(), 10**x.max()
P = S.logistic(p, np.log10(Sg))
tot = S.AREA*np.trapezoid(nS*P, Sg)
below = S.AREA*np.trapezoid(np.where(Sg < lo, nS*P, 0), Sg)
above = S.AREA*np.trapezoid(np.where(Sg > hi, nS*P, 0), Sg)
print(f"injected true-flux range (common scale): {lo:.2e} - {hi:.2e}")
print(f"N_exp = {tot:.2f}; from S < min injected: {below:.3f}; from S > max injected: {above:.2f} ({100*above/tot:.1f}%)")
edges = np.linspace(x.min(), x.max(), 21); k = np.clip(np.digitize(x, edges) - 1, 0, 19)
pb = np.array([ref[k == i].mean() for i in range(20)]); nb = np.bincount(k, minlength=20)
xc = 0.5*(edges[1:] + edges[:-1])
Pnp = np.interp(np.log10(Sg), xc, pb, left=0.0, right=pb[-1])
Pnp = np.where(np.log10(Sg) > x.max(), pb[-3:].mean(), Pnp)
nnp = S.AREA*np.trapezoid(nS*Pnp, Sg)
print(f"binned P_ref (20 bins, {nb.min()}-{nb.max()} injections each): N_exp = {nnp:.2f} ({100*(nnp/tot-1):+.1f}% vs logistic)")
print(f"plateau: logistic {p[2]:.3f}; top three bins {pb[-3:].round(3)}")
for f in (1.0, 1 - 0.072):
    ne = tot*f
    print(f"completeness scale {f:.3f}: N_exp={ne:.1f}, excess={S.N_agn - ne:+.1f}, UL90={S.ul(S.N_obs, ne, S.N_star, S.SIG_BKG):.1f}")

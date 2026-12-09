"""Full selection function: soft-band detection AND the broad-band quality cut.

The science sample is the "good" sample: photometrically confirmed, broad-band
NET >= 5 AND SRC_SIGNIFICANCE >= 3.  Omega(S) must describe that same selection,
otherwise observed and expected counts are not comparable -- the pipeline
compared a quality-cut sample against a detection-only expectation.

Which cut binds is settled from the data, not assumed: the good fraction is 0%
for NET_broad < 8, 57% over 8-15 and 100% above 15, so the SIGNIFICANCE cut is
the binding one and it corresponds to NET_broad ~ 9-11, not to NET >= 5.
Modelled as:  NET >= 5  AND  NET >= 3*sqrt(N_b + B_b)   (srcflux's signif ~ NET/err).

Poisson model, same aperture in both bands, soft band contained in broad:
    N_s ~ Poisson(c_s + B_s),          detected if N_s >= C_lim(B_s)
    N_b  = N_s + M,  M ~ Poisson(L),   good     if N_b >= need(B_b)
    L = (c_b + B_b) - (c_s + B_s)
Evaluated exactly, with no truncation, as
    P = P(N_s >= max(C_lim, need)) + SUM_{n=C_lim}^{need-1} P(N_s=n) P(M >= need-n)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.stats import poisson
from sensitivity import clim_from_background

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
PIX_AREA = (0.492/3600.0)**2
K_S, K_B = 1.5410e-09, 1.3285e-09
NET_MIN, SIGNIF_MIN = 5.0, 3.0


def need_broad(Bb):
    """Smallest integer N_b passing both NET>=5 and NET>=3*sqrt(N_b+B_b)."""
    Bb = np.asarray(Bb, float)
    N = np.ceil(Bb + NET_MIN).astype(int)
    for _ in range(500):
        net = N - Bb
        bad = (net < NET_MIN) | (net < SIGNIF_MIN*np.sqrt(np.clip(N + Bb, 0, None)))
        if not bad.any():
            break
        N = N + bad
    return N


def _build():
    acc = {k: [] for k in ("Bs", "Bb", "Es", "Eb", "C", "N")}
    for o in OBSIDS:
        es = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"), float)
        eb = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_broad_thresh.expmap"), float)
        ps = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.psfmap"), float)
        nbs = (np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_nbkg.fits"), float))
               + np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_medium_nbkg.fits"), float)))
        nbb = np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_broad_nbkg.fits"), float))
        ok = (np.isfinite(es) & (es > 0) & np.isfinite(ps) & (ps > 0)
              & np.isfinite(eb) & (eb > 0))
        ap = np.pi*ps[ok]**2
        Bs, Bb, Es, Eb = nbs[ok]*ap, nbb[ok]*ap, es[ok], eb[ok]
        C = clim_from_background(Bs)
        nbe = 40
        le = np.log10(Es); be = np.linspace(le.min(), le.max()+1e-9, nbe+1)
        lb = np.log10(np.clip(Bb, 1e-4, None))
        nbb_ = 30
        bb = np.linspace(lb.min(), lb.max()+1e-9, nbb_+1)
        flat = ((np.clip(C, 0, 300).astype(int)*nbe
                 + np.clip(np.digitize(le, be)-1, 0, nbe-1))*nbb_
                + np.clip(np.digitize(lb, bb)-1, 0, nbb_-1))
        n = np.bincount(flat)
        sel = n > 0
        for key, arr in (("Bs", Bs), ("Bb", Bb), ("Es", Es), ("Eb", Eb)):
            acc[key].append(np.bincount(flat, weights=arr, minlength=len(n))[sel]/n[sel])
        acc["C"].append(((np.arange(len(n))[sel] // nbb_) // nbe).astype(int))
        acc["N"].append(n[sel])
        print(f"  {o}: {int(ok.sum()):,} px -> {int(sel.sum()):,} cells", flush=True)
    return {k: np.concatenate(v) for k, v in acc.items()}


_C = _build()
cB_s, cB_b, cE_s, cE_b, cC, cN = _C["Bs"], _C["Bb"], _C["Es"], _C["Eb"], _C["C"], _C["N"]
cNEED = need_broad(cB_b)
AREA = cN.sum()*PIX_AREA
print(f"\ntotal {len(cC):,} cells, area {AREA:.4f} deg^2; "
      f"median C_lim(soft)={np.median(cC):.0f}, median need(broad)={np.median(cNEED):.0f}")


def Omega(S, detect_only=False):
    """Sky coverage in deg^2 for soft-band flux S."""
    out = np.empty(len(np.atleast_1d(S)))
    for i, s in enumerate(np.atleast_1d(S)):
        lam_s = s*cE_s/K_S + cB_s
        if detect_only:
            out[i] = np.sum(cN*poisson.sf(cC-1, lam_s))*PIX_AREA
            continue
        lam_rest = np.clip((s*cE_b/K_B + cB_b) - lam_s, 1e-9, None)
        hi = np.maximum(cC, cNEED)
        p = poisson.sf(hi-1, lam_s)                       # both satisfied outright
        gap = int(max(1, (cNEED - cC).max()))
        for j in range(gap):                              # C_lim <= n < need
            n = cC + j
            m = n < cNEED
            if not m.any():
                continue
            p[m] += poisson.pmf(n[m], lam_s[m])*poisson.sf(cNEED[m]-n[m]-1, lam_rest[m])
        out[i] = np.sum(cN*p)*PIX_AREA
    return out


if __name__ == "__main__":
    Sg = np.logspace(-15.6, -12.0, 80)
    om_det = Omega(Sg, detect_only=True)
    om_sel = Omega(Sg)
    assert np.all(np.diff(om_sel) >= -1e-12), "Omega(S) must be monotonic"
    np.savez("omega_selection.npz", S=Sg, om_det=om_det, om_sel=om_sel, area=AREA)
    f, fd = om_sel/AREA, om_det/AREA
    print("\ncoverage fraction of the 0.5104 deg^2 footprint:")
    print(f"{'level':>8} {'full selection':>16} {'detection only':>16}")
    for lev in (0.20, 0.50, 0.90):
        print(f"{lev:8.0%} {float(np.interp(lev, f, Sg)):16.2e} "
              f"{float(np.interp(lev, fd, Sg)):16.2e}")
    print(f"\nmax coverage reached: full {f.max():.3f}, detection {fd.max():.3f}")

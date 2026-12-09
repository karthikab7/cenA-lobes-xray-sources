"""Sky coverage Omega(S), the observed-vs-expected test, and logN-logS.

Everything is evaluated over MATCHED selections: the same band (0.5-2 keV), the
same area, the same flux interval, the same quality cut, the same star
exclusion and the same sensitivity function on both sides of the comparison.

Omega is computed two ways:
  step   -- the pipeline's:  area with S_lim < S     (detectable with prob 0 or 1)
  smooth -- completeness-weighted:  SUM_pix P_det(S|pix) * pixel area
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.stats import poisson

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELD = {15199:"S1", 15200:"S2", 15201:"N1", 15202:"N2", 15203:"N3"}
PIX_AREA = (0.492/3600.0)**2
K_RESP, K_EMP = 1.5410e-09, 1.4601e-09
NSIG_OLD = 3.3
W1W2_AGN = 0.8
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)

d = np.load("sens_pixels.npz")
B, EXP, CLIM, CLIM_OLD = d["B"], d["exp"], d["clim"], d["clim_old"]
AREA_GEOM = float(d["area_geom"])
FIELDPIX = d["field"]

# ---- bin pixels so P_det can be evaluated on a grid -------------------------
cl_max = int(min(CLIM.max(), 200))
cl_idx = np.clip(CLIM, 0, cl_max).astype(int)
le = np.log10(EXP)
nbe = 80
be = np.linspace(le.min(), le.max()+1e-9, nbe+1)
be_idx = np.clip(np.digitize(le, be)-1, 0, nbe-1)
flat = cl_idx*nbe + be_idx
npix = np.bincount(flat, minlength=(cl_max+1)*nbe)
sumB = np.bincount(flat, weights=B, minlength=(cl_max+1)*nbe)
sumE = np.bincount(flat, weights=EXP, minlength=(cl_max+1)*nbe)
keep = npix > 0
cell_n = npix[keep]
cell_B = sumB[keep]/cell_n
cell_E = sumE[keep]/cell_n
cell_C = (np.arange(len(npix))[keep] // nbe).astype(int)
print(f"{len(B):,} pixels -> {len(cell_n):,} (C_lim, exposure) cells; "
      f"area {AREA_GEOM:.4f} deg^2")

def Omega_smooth(S, K=K_RESP):
    S = np.atleast_1d(S)
    out = np.empty(len(S))
    for i, s in enumerate(S):
        csrc = s*cell_E/K
        out[i] = np.sum(cell_n*poisson.sf(cell_C-1, cell_B+csrc))*PIX_AREA
    return out

Slim_step = np.sort(K_EMP*CLIM_OLD/EXP)            # exactly the pipeline's
def Omega_step(S):
    return np.searchsorted(Slim_step, np.atleast_1d(S))*PIX_AREA

# ---- catalogue: matched selection -------------------------------------------
pap = Table.read(f"{RES}/catalog/cenA_catalog_paper.fits")
wx = Table.read(f"{RES}/catalog/cenA_wise_xmatch.csv")
assert len(wx) == len(pap) and np.allclose(np.asarray(wx["RA"], float), np.asarray(pap["RA"], float))
pgaia = np.asarray(pap["GAIA_MATCH"]).astype(bool)
pw12 = np.asarray(wx["W1W2"], float)
pwm = np.array([str(x) == "True" for x in wx["WISE_MATCH"]])
pwagn = pwm & np.isfinite(pw12) & (pw12 >= W1W2_AGN)

rows = []
for o in OBSIDS:
    b = Table.read(f"{RES}/photometry/{o}/{o}__broad.flux", hdu=1)
    s = Table.read(f"{RES}/photometry/{o}/{o}__soft.flux", hdu=1)
    m = Table.read(f"{RES}/photometry/{o}/{o}__medium.flux", hdu=1)
    exp = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"), float)
    psf = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.psfmap"), float)
    nb = (np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_nbkg.fits"), float))
          + np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_medium_nbkg.fits"), float)))
    w = WCS(fits.getheader(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"))
    F = np.asarray(s["NET_MFLUX_APER"], float) + np.asarray(m["NET_MFLUX_APER"], float)
    conf = np.asarray(b["COUNTS"], float) >= 1
    isg = conf & (np.asarray(b["NET_COUNTS"], float) >= 5) & (np.asarray(b["SRC_SIGNIFICANCE"], float) >= 3)
    for i in np.where(conf)[0]:
        ra_, de_ = float(b["RA"][i]), float(b["Dec"][i])
        px, py = w.world_to_pixel_values(ra_, de_)
        ix, iy = int(round(float(py))), int(round(float(px)))
        e = bb = np.nan
        if 0 <= ix < exp.shape[0] and 0 <= iy < exp.shape[1]:
            e = exp[ix, iy]
            bb = nb[ix, iy]*np.pi*psf[ix, iy]**2 if np.isfinite(psf[ix, iy]) else np.nan
        rows.append((FIELD[o], o, ra_, de_, F[i], bool(isg[i]), e, bb))
cat = Table(rows=rows, names=("field","obsid","ra","dec","fsoft","good","exp","Baper"))
cc = SkyCoord(cat["ra"]*u.deg, cat["dec"]*u.deg)
pc = SkyCoord(pap["RA"]*u.deg, pap["DEC"]*u.deg)
idx, sep, _ = cc.match_to_catalog_sky(pc)
cat["star"] = (pgaia[idx] & ~pwagn[idx]) & (sep.arcsec < 0.6)

sel = np.asarray(cat["good"]) & np.isfinite(np.asarray(cat["fsoft"], float)) & (np.asarray(cat["fsoft"], float) > 0)
print(f"\nsoft-band analysis sample: {int(sel.sum())} good sources with F>0, "
      f"of which {int((sel & cat['star']).sum())} are foreground stars")

# ---- validation: are detected sources above their own local threshold? ------
Fv = np.asarray(cat["fsoft"], float)
ev = np.asarray(cat["exp"], float); bv = np.asarray(cat["Baper"], float)
ok = sel & np.isfinite(ev) & (ev > 0) & np.isfinite(bv)
cl_src = np.array([int(np.clip(np.searchsorted(np.arange(0, 1), 0), 0, 0)) for _ in range(0)])  # placeholder
from sensitivity import clim_from_background
cl_at_src = clim_from_background(bv[ok])
csrc_at_src = Fv[ok]*ev[ok]/K_RESP
pdet_at_src = poisson.sf(cl_at_src-1, bv[ok]+csrc_at_src)
slim_old_at_src = K_EMP*np.maximum(5.0, NSIG_OLD**2/2 + NSIG_OLD*np.sqrt(np.clip(bv[ok],0,None)+(NSIG_OLD/2)**2))/ev[ok]
print(f"\nVALIDATION on the {int(ok.sum())} detected sources:")
print(f"  old Eq. 2 : {100*np.mean(Fv[ok] >= slim_old_at_src):.0f}% lie above their own local S_lim")
print(f"  new model : median local completeness P_det = {np.median(pdet_at_src):.2f}; "
      f"{100*np.mean(pdet_at_src > 0.5):.0f}% have P_det > 0.5, "
      f"{100*np.mean(pdet_at_src > 0.1):.0f}% have P_det > 0.1")

# ---- Omega curves and a defensible reporting threshold ----------------------
Sg = np.logspace(-15.6, -12.5, 90)
Om_s = Omega_smooth(Sg)
Om_p = Omega_step(Sg)
frac = Om_s/AREA_GEOM
def S_at(f):
    return float(np.interp(f, frac, Sg))
S50, S90, S20 = S_at(0.50), S_at(0.90), S_at(0.20)
print(f"\nSky coverage (smooth, response K):")
print(f"  20% of area sensitive at S = {S20:.2e}")
print(f"  50% of area sensitive at S = {S50:.2e}   <- adopted reporting threshold")
print(f"  90% of area sensitive at S = {S90:.2e}")
print(f"  step-function Omega reached 50% of area at S = "
      f"{float(np.interp(0.5, Om_p/AREA_GEOM, Sg)):.2e} (pipeline value)")

np.savez("omega_curves_new.npz", S=Sg, Om_smooth=Om_s, Om_step=Om_p,
         area=AREA_GEOM, S50=S50, S90=S90, S20=S20)

# ---- the matched observed-vs-expected test ----------------------------------
def N_exp_above(Sref, Omfun, K=K_RESP, model=moretti):
    Sg2 = np.logspace(np.log10(Sref), -12.0, 400)
    ndiff = -np.gradient(model(Sg2), Sg2)
    Om = Omfun(Sg2) if Omfun is Omega_step else Omega_smooth(Sg2, K=K)
    return float(np.trapezoid(ndiff*Om, Sg2))

print("\n=== OBSERVED vs EXPECTED, matched flux ranges ===")
print(f"{'S_ref':>10} {'cov':>5} {'N_obs':>6} {'N_star':>6} {'N_AGN':>6} {'N_exp':>7} {'excess':>8} {'P':>7}")
results = {}
for lab, Sref in [("S50", S50), ("S90", S90), ("S20", S20)]:
    above = sel & (Fv > Sref)
    nobs = int(above.sum()); nstar = int((above & cat["star"]).sum())
    nexp = N_exp_above(Sref, Omega_smooth)
    nagn = nobs - nstar
    p = poisson.sf(nagn-1, nexp) if nagn > nexp else poisson.cdf(nagn, nexp)
    cov = float(np.interp(Sref, Sg, frac))
    results[lab] = dict(Sref=Sref, nobs=nobs, nstar=nstar, nagn=nagn, nexp=nexp, p=p, cov=cov)
    print(f"{Sref:10.2e} {cov:5.2f} {nobs:6d} {nstar:6d} {nagn:6d} {nexp:7.1f} "
          f"{nagn-nexp:+8.1f} {p:7.3f}")

# the pipeline's unmatched comparison, for reference
nobs_all = int(sel.sum()); nstar_all = int((sel & cat["star"]).sum())
nexp_old = N_exp_above(Slim_step.min(), Omega_step)
print(f"\n  pipeline (unmatched, step Omega, empirical K): "
      f"N_obs={nobs_all} N_star={nstar_all} N_exp={nexp_old:.1f} "
      f"excess={nobs_all-nstar_all-nexp_old:+.1f}")

np.savez("test_results.npz", **{f"{k}_{kk}": vv for k, v in results.items() for kk, vv in v.items()})
cat.write("cat_matched.fits", overwrite=True)
print("\nwrote omega_curves_new.npz, test_results.npz, cat_matched.fits")

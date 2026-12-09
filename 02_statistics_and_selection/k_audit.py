"""Audit the count->flux conversion K used for the limiting flux.

K = median over detected sources of  F_{0.5-2} * expmap / net_counts_{0.5-2}.

Two questions:
  (a) Is K noisy (i.e. Eddington-biased, because net_counts is a Poisson draw)
      or deterministic (because srcflux derives F from the same counts through
      the response, so F/C is fixed by the ARF)?
  (b) Does K depend on off-axis angle, i.e. is a single global K adequate?
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
rows = []
for o in OBSIDS:
    s = Table.read(f"{RES}/photometry/{o}/{o}__soft.flux", hdu=1)
    m = Table.read(f"{RES}/photometry/{o}/{o}__medium.flux", hdu=1)
    b = Table.read(f"{RES}/photometry/{o}/{o}__broad.flux", hdu=1)
    exp = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"), float)
    w = WCS(fits.getheader(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"))
    F = np.asarray(s["NET_MFLUX_APER"], float) + np.asarray(m["NET_MFLUX_APER"], float)
    Cn = np.asarray(s["NET_COUNTS"], float) + np.asarray(m["NET_COUNTS"], float)
    Cg = np.asarray(s["COUNTS"], float) + np.asarray(m["COUNTS"], float)
    th = np.asarray(s["THETA"], float)
    conf = np.asarray(b["COUNTS"], float) >= 1
    for i in np.where(conf)[0]:
        try:
            px, py = w.world_to_pixel_values(float(b["RA"][i]), float(b["Dec"][i]))
            ix, iy = int(round(float(py))), int(round(float(px)))
            if not (0 <= ix < exp.shape[0] and 0 <= iy < exp.shape[1]): continue
            e = exp[ix, iy]
            if not (e > 0 and F[i] > 0 and Cn[i] > 0 and Cg[i] > 0): continue
            rows.append((o, float(th[i]), e, F[i], Cn[i], Cg[i],
                         F[i]*e/Cn[i], F[i]*e/Cg[i]))
        except Exception:
            pass

T = Table(rows=rows, names=("obsid","theta","exp","F","Cnet","Cgross","K_net","K_gross"))
print(f"N = {len(T)} sources with a usable expmap value\n")

kn = np.asarray(T["K_net"], float)
print(f"K_net   : median {np.median(kn):.4e}   mean {kn.mean():.4e}   "
      f"std/median {np.std(kn)/np.median(kn)*100:.1f}%")
print(f"          16th-84th pct: {np.percentile(kn,16):.4e} - {np.percentile(kn,84):.4e}")
print(f"          min-max      : {kn.min():.4e} - {kn.max():.4e}")

# (a) noisy or deterministic?  If srcflux derives F from C through the response,
# F/C is fixed by the ARF and the scatter must NOT correlate with counts.
print("\n(a) does K depend on source brightness?  (Eddington bias would show here)")
for lo, hi, lab in [(0,10,"  1-10 ct"), (10,30," 10-30 ct"), (30,100," 30-100 ct"),
                    (100,1e9,"  >100 ct")]:
    m = (T["Cnet"] >= lo) & (T["Cnet"] < hi)
    if m.sum() >= 3:
        print(f"   {lab}: N={int(m.sum()):3d}  median K_net = {np.median(kn[m]):.4e}  "
              f"({100*(np.median(kn[m])/np.median(kn)-1):+.1f}% vs global)")
r = np.corrcoef(np.log10(np.asarray(T['Cnet'],float)), np.log10(kn))[0,1]
print(f"   corr(log Cnet, log K_net) = {r:+.3f}")

# (b) off-axis dependence
print("\n(b) does K depend on off-axis angle?  (a single global K assumes not)")
th = np.asarray(T["theta"], float)
for lo, hi in [(0,2),(2,4),(4,6),(6,8),(8,20)]:
    m = (th >= lo) & (th < hi)
    if m.sum() >= 3:
        print(f"   theta {lo:2.0f}-{hi:2.0f}': N={int(m.sum()):3d}  "
              f"median K_net = {np.median(kn[m]):.4e}  "
              f"({100*(np.median(kn[m])/np.median(kn)-1):+.1f}%)")
print(f"   corr(theta, log K_net) = {np.corrcoef(th, np.log10(kn))[0,1]:+.3f}")

print("\n(c) per-ObsID medians")
for o in OBSIDS:
    m = T["obsid"] == o
    print(f"   {o}: N={int(m.sum()):3d}  median K_net = {np.median(kn[m]):.4e}  "
          f"({100*(np.median(kn[m])/np.median(kn)-1):+.1f}%)")
T.write("k_audit.fits", overwrite=True)

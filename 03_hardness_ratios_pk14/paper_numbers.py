"""Every HR number the manuscript quotes, recomputed under the adopted
PK14 background-marginalised posterior (P1), alongside the published values."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, sys, io, contextlib
from astropy.table import Table

t = Table.read("pk14_hr.fits")
q = np.array([str(x).strip().strip("b'") for x in t["QUALITY"]])
good = q == "good"
pub = np.asarray(t["HR"], float)
V = ["P0", "P1", "P2", "P3", "P4"]
NAME = {"P0": "published sampler", "P1": "PK14 aperture (ADOPTED)",
        "P2": "PK14, g=0", "P3": "PK14, flat priors", "P4": "PK14 PSF-corr frame"}

print("== acceptance test: P0 must reproduce the published HR/HR_ERR columns ==")
d = np.abs(np.asarray(t["HR_P0"]) - pub)
w0 = 0.5 * (np.asarray(t["HI_P0"]) - np.asarray(t["LO_P0"]))
print(f"   |dHR|: median {np.median(d):.4f}  max {d.max():.4f}")
print(f"   |d half-width vs HR_ERR|: median "
      f"{np.median(np.abs(w0 - np.asarray(t['HR_ERR']))):.4f}")

print("\n== census (descriptive bins 0.3/0.8; unabsorbed locus -0.284) ==")
def census(hr, lab):
    n = len(hr)
    s = int((hr < 0.3).sum()); i = int(((hr >= 0.3) & (hr < 0.8)).sum())
    h = int((hr >= 0.8).sum())
    print(f"  {lab:26s} soft {s:3d} ({100*s/n:4.1f}%)  int {i:3d} ({100*i/n:4.1f}%)  "
          f"hard {h:3d} ({100*h/n:4.1f}%)  median {np.median(hr):+.3f}  "
          f"<-0.284 {int((hr<-0.284).sum()):3d} ({100*np.mean(hr<-0.284):4.1f}%)  "
          f"<0 {int((hr<0).sum()):3d} ({100*np.mean(hr<0):4.1f}%)")
census(pub, "published column")
for v in V:
    census(np.asarray(t[f"HR_{v}"], float), NAME[v])

print("\n== shifts relative to the published sampler (P0) ==")
for v in V[1:]:
    sh = np.asarray(t[f"HR_{v}"], float) - np.asarray(t["HR_P0"], float)
    print(f"  {NAME[v]:26s} median {np.median(sh):+.4f}  "
          f"median|.| {np.median(np.abs(sh)):.4f}  max|.| {np.abs(sh).max():.3f}  "
          f"(good: median {np.median(sh[good]):+.4f}, marginal {np.median(sh[~good]):+.4f})")

print("\n== interval half-widths (adopted P1) ==")
for lab, m in [("good", good), ("marginal", ~good)]:
    hw = 0.5 * (np.asarray(t["HPDHI_P1"])[m] - np.asarray(t["HPDLO_P1"])[m])
    et = 0.5 * (np.asarray(t["HI_P1"])[m] - np.asarray(t["LO_P1"])[m])
    hw0 = 0.5 * (np.asarray(t["HPDHI_P0"])[m] - np.asarray(t["HPDLO_P0"])[m])
    print(f"  {lab:9s} P1: HPD {np.median(hw):.3f}  equal-tail {np.median(et):.3f}  "
          f"(HPD narrower for {100*np.mean(hw<et):.0f}%)   [P0 HPD was {np.median(hw0):.3f}]")

print("\n== 68% HPD crossing a descriptive boundary (0.3 or 0.8) ==")
for v in ["P0", "P1"]:
    lo = np.asarray(t[f"HPDLO_{v}"], float); hi = np.asarray(t[f"HPDHI_{v}"], float)
    cross = np.zeros(len(t), bool)
    for b in (0.3, 0.8):
        cross |= (lo < b) & (hi > b)
    print(f"  {v}: {100*cross.mean():4.1f}% ({int(cross.sum())}/185)")

print("\n== mode vs median (|mode - median| > 0.1) ==")
for v in ["P0", "P1"]:
    dm = np.abs(np.asarray(t[f"MODE_{v}"], float) - np.asarray(t[f"HR_{v}"], float))
    print(f"  {v}: good {100*np.mean(dm[good]>0.1):.0f}%   marginal {100*np.mean(dm[~good]>0.1):.0f}%")

print("\n== lambda_S + lambda_H (aperture frame, P1) for the Fig. 2 abscissa ==")
lam = np.asarray(t["LAM_P1"], float); net = np.asarray(t["NET_broad"], float)
print(f"  range {lam.min():.2f} - {lam.max():.1f};  median lambda/net = "
      f"{np.median(lam/net):.3f};  sources with net<=0: {int((net<=0).sum())}")

print("\n== aperture-correction geometry ==")
fr = np.asarray(t["FRATIO"], float); gf = np.asarray(t["GOVERF_H"], float)
m = fr > 1.0
print(f"  f_S/f_H: median {np.median(fr[m]):.3f} (range {fr[m].min():.3f}-{fr[m].max():.3f}) "
      f"over the {int(m.sum())} sources with a sane aperture;")
print(f"  {int((~m).sum())} marginal sources have f_S<f_H (apertures enclosing "
      f"{100*np.asarray(t['FRATIO'],float)[~m].size and 0 or 0:.0f}% ...) -- see small-f note")
print(f"  g/f (hard band): median {np.median(gf):.4f}, max {gf.max():.4f}")

print("\n== bright labelled sources B1-B8 (decreasing net broad counts) ==")
o = np.argsort(-net)[:8]
for k, i in enumerate(o, start=1):
    print(f"  B{k}: net {net[i]:7.1f}  {str(t['FIELD'][i]):>4s}  published {pub[i]:+.3f}"
          f"  ->  P1 {t['HR_P1'][i]:+.3f}  [HPD {t['HPDLO_P1'][i]:+.3f},{t['HPDHI_P1'][i]:+.3f}]")

print("\n== median HR -> intrinsic N_H (Gamma=1.7, aperture-corrected ACIS-I response) ==")
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/kashyap_review_2026-09-13/work")
with contextlib.redirect_stdout(io.StringIO()):
    import hr_vs_nh as HRNH
from scipy.optimize import brentq
for target, lab in [(np.median(pub), "published median"),
                    (np.median(np.asarray(t["HR_P1"], float)), "P1 median")]:
    x = brentq(lambda z: HRNH.HR(0.084 + 10**z / 1e22, 1.7) - target, 18.0, 24.5)
    print(f"  HR = {target:+.3f} ({lab}) -> N_H,int = {10**x:.2e} cm^-2")

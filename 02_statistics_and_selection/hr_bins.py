"""Physically defined hardness-ratio bins, from the response-folded HR(N_H).

The manuscript's 0.3 / 0.8 boundaries were inherited from three-band colour
schemes in the literature and are not anchored to anything in this dataset.
They are replaced by two boundaries that the project's own response folding
defines:

    HR_unabs  = HR(N_H,int = 0)      the unabsorbed Gamma=1.7 locus
    HR_22     = HR(N_H,int = 1e22)   one decade of intrinsic absorption

giving bins: consistent with no intrinsic absorption | mildly absorbed
(up to 1e22) | absorbed (> 1e22).  Every edge is a column density, not a
convention.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, sys, io, contextlib
from astropy.table import Table
from scipy.optimize import brentq
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
with contextlib.redirect_stdout(io.StringIO()):
    import hr_vs_nh as H

NH_GAL = 0.084          # 1e22 units, Galactic toward Cen A
print("HR folded through the aperture-corrected ACIS-I response, Gamma=1.7:")
HR_unabs = H.HR(NH_GAL, 1.7)
HR_22 = H.HR(NH_GAL + 1.0, 1.7)
HR_23 = H.HR(NH_GAL + 10.0, 1.7)
print(f"  N_H,int = 0     -> HR = {HR_unabs:+.3f}   (unabsorbed locus)")
print(f"  N_H,int = 1e22  -> HR = {HR_22:+.3f}")
print(f"  N_H,int = 1e23  -> HR = {HR_23:+.3f}   (saturates near +1: not a useful edge)")
print(f"\n  photon-index sensitivity of the unabsorbed locus:")
for g in (1.4, 1.7, 2.0):
    print(f"    Gamma={g}: HR = {H.HR(NH_GAL, g):+.3f}")
print(f"\n  inverse mapping of the OLD boundaries (for the record):")
for t in (0.0, 0.3, 0.8):
    nh = brentq(lambda z: H.HR(NH_GAL + 10**z/1e22, 1.7) - t, 18.0, 24.5)
    print(f"    HR = {t:+.1f} -> N_H,int = {10**nh:.2e} cm^-2")

# ---- census under the adopted posterior HR ---------------------------------
P = Table.read("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work/pk14_hr.fits")
hr = np.asarray(P["HR_P1"], float)
q = np.array([str(x).strip().strip("b'") for x in P["QUALITY"]])
n = len(hr)
print(f"\n=== census of the {n} vetted sources under the new bins ===")
bins = [("consistent with no intrinsic absorption", -1.1, HR_unabs),
        (f"mildly absorbed (up to 1e22 cm^-2)", HR_unabs, HR_22),
        (f"absorbed (> 1e22 cm^-2)", HR_22, 1.1)]
for lab, lo, hi in bins:
    m = (hr >= lo) & (hr < hi)
    print(f"  {lab:42s} HR [{lo:+.3f},{hi:+.3f}): {int(m.sum()):3d} ({100*m.mean():4.1f}%)")
print(f"  median HR = {np.median(hr):+.3f}")
nh_med = brentq(lambda z: H.HR(NH_GAL + 10**z/1e22, 1.7) - np.median(hr), 18.0, 24.5)
print(f"  median HR -> N_H,int = {10**nh_med:.2e} cm^-2")

print(f"\n  for comparison, the OLD bins on the same HR values:")
for lab, lo, hi in [("soft (<0.3)", -1.1, 0.3), ("intermediate (0.3-0.8)", 0.3, 0.8),
                    ("hard (>0.8)", 0.8, 1.1)]:
    m = (hr >= lo) & (hr < hi)
    print(f"    {lab:24s}: {int(m.sum()):3d} ({100*m.mean():4.1f}%)")

# interval-crossing fraction under the new edges
lo_, hi_ = np.asarray(P["HPDLO_P1"], float), np.asarray(P["HPDHI_P1"], float)
cross = np.zeros(n, bool)
for b in (HR_unabs, HR_22):
    cross |= (lo_ < b) & (hi_ > b)
print(f"\n  68% HPD interval crosses a new bin edge for {int(cross.sum())}/{n} "
      f"({100*cross.mean():.0f}%) sources")
np.savez("hr_bins.npz", HR_unabs=HR_unabs, HR_22=HR_22, median=np.median(hr),
         nh_median=10**nh_med)

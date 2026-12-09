"""Hardness ratios from background-marginalised intensity posteriors (PK14).

FRAME.  srcflux was run with specextract correctpsf=no and arfcorr applied
afterwards, so the per-source ARF that scripts/hr_vs_nh.py folds the model
through ALREADY carries the energy-dependent PSF fraction (verified: ARF /
*_nopsf.arf = 0.903 at 0.6 keV falling to 0.756 at 7 keV, matching srcflux
PSFFRAC).  A model folded through it therefore predicts the counts IN THE
APERTURE, which is the frame the measured HR lives in.  We keep both sides
there: lambda is the APERTURE band intensity (lambda = f*s in PK14's
notation), so the source's leakage into the background aperture enters as
g/f, not g.

Estimators, all on the same 185 catalogue rows, in catalogue order:

  P0  published sampler (scripts/behr.py): lambda_tot = s+b ~ Gamma(n+1/2,1)
      truncated at b, with b = gross-net held FIXED.  Acceptance test.
  P1  PK14, aperture frame: background density marginalised over the
      background-aperture counts, source leakage into the background aperture
      kept (g_eff = g/f), Jeffreys priors on lambda and b.      <-- ADOPTED
  P2  as P1 but g_eff = 0 (background aperture assumed source-free).
  P3  as P1 but flat priors instead of Jeffreys (PK14 Eq. 16 case).
  P4  PK14 in the PSF-CORRECTED frame (f, g as measured): the frame that would
      be right if the loci had been folded through a *_nopsf ARF.  Included to
      show the size of the inconsistency that mixing frames would introduce.

Bands follow the published definition: S = 0.5-2.0 keV (the soft and medium
srcflux bands COMBINED into a single band before any posterior is formed, as
scripts/behr.py does -- drawing the two sub-bands separately and adding them
adds half a prior count to S and shifts the sample median HR by -0.03) and
H = 2.0-7.0 keV.  The combined-band PSF fractions f_S, g_S are the
gross-count-weighted means of the two sub-bands (plain means if C=0 in both).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
import sys
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
import hr_posterior as P
from hr_posterior import combine, draw_band, hpd, RNG, NS, VARIANTS



t = Table.read("pk14_ingredients.fits")
out = Table()
for k in ["ROW", "FIELD", "OBSID", "RA", "DEC", "HR", "HR_ERR", "QUALITY",
          "GROSS_broad", "NET_broad"]:
    out[k] = t[k]
out["FRATIO"] = np.asarray(t["f_soft"], float) / np.asarray(t["f_hard"], float)
out["GOVERF_H"] = np.asarray(t["g_hard"], float) / np.asarray(t["f_hard"], float)

for variant in VARIANTS:
    cols = {k: np.empty(len(t)) for k in
            ["HR", "LO", "HI", "HPDLO", "HPDHI", "MODE", "LAM", "LAMLO", "LAMHI"]}
    for i in range(len(t)):
        par = combine(t, i)
        lS = draw_band(par["S"], variant)
        lH = draw_band(par["H"], variant)
        den = lS + lH
        den = np.where(den > 0, den, 1e-12)
        hr = (lH - lS) / den
        cols["HR"][i] = np.median(hr)
        cols["LO"][i], cols["HI"][i] = np.percentile(hr, [16, 84])
        cols["HPDLO"][i], cols["HPDHI"][i] = hpd(hr)
        h, e = np.histogram(hr, bins=120, range=(-1, 1))
        h = np.convolve(h, np.ones(5) / 5, mode="same")
        cols["MODE"][i] = 0.5 * (e[int(np.argmax(h))] + e[int(np.argmax(h)) + 1])
        cols["LAM"][i] = np.median(den)
        cols["LAMLO"][i], cols["LAMHI"][i] = np.percentile(den, [16, 84])
    for k, v in cols.items():
        out[f"{k}_{variant}"] = v
    print(f"{variant} done", flush=True)

out.write("pk14_hr.fits", overwrite=True)
print("wrote pk14_hr.fits")

#!/usr/bin/env python3
"""
Quantitative test of whether the lobe-field X-ray sources preferentially occupy
high radio-brightness regions of the giant lobes (referee major comment #1).

For each source we sample the 1.4 GHz total-intensity at its position, and build
a null distribution from random positions drawn within the ACIS field footprints,
weighted by the soft-band exposure map (so the randoms follow the survey's
spatially varying detection probability).  We then test, with a two-sample
Mann-Whitney U / KS test, whether the source positions are drawn from
brighter-radio pixels than the sensitivity-weighted random positions, and compare
completeness-uncorrected source densities in radio-bright vs radio-faint halves.
"""
import os
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from scipy.stats import mannwhitneyu, ks_2samp, spearmanr

DRV = "/media/hashirama/Seagate Backup Plus Drive/backup/CENTAURUS/contours"
RADIO = f"{DRV}/CenA_1400_totalintensity.fits"
RES = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA")
SRCDIR = f"{RES}/sources"
CAT = Table.read(f"{RES}/catalog/cenA_catalog_paper.fits")
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}
rng = np.random.default_rng(20260715)

def col(c):
    return np.array([x.decode().strip() if isinstance(x, (bytes, bytearray))
                     else str(x).strip() for x in c])
qual = col(CAT["QUALITY"]); fld = col(CAT["FIELD"])
ra = np.asarray(CAT["RA"], float); dec = np.asarray(CAT["DEC"], float)
good = qual == "good"

# clean 2-D WCS for the radio map
h = fits.getheader(RADIO); radio = np.squeeze(fits.getdata(RADIO)).astype(float)
wr = WCS(naxis=2)
wr.wcs.ctype = [h["CTYPE1"], h["CTYPE2"]]
wr.wcs.crval = [h["CRVAL1"], h["CRVAL2"]]
wr.wcs.crpix = [h["CRPIX1"], h["CRPIX2"]]
wr.wcs.cdelt = [h["CDELT1"], h["CDELT2"]]
ny, nx = radio.shape

def radio_at(rr, dd):
    px, py = wr.world_to_pixel_values(rr, dd)
    ix = np.round(py).astype(int); iy = np.round(px).astype(int)
    ok = (ix >= 0) & (ix < ny) & (iy >= 0) & (iy < nx)
    out = np.full(len(rr), np.nan)
    out[ok] = radio[ix[ok], iy[ok]]
    return out

# radio brightness at source positions (good sample)
r_src = radio_at(ra[good], dec[good])
r_src = r_src[np.isfinite(r_src)]

# sensitivity-weighted random positions: per field, sample pixels with prob ~ exposure
r_rand = []
NR = 20000
for o in OBSIDS:
    exp = fits.getdata(f"{SRCDIR}/{o}/{o}_broad_flux.img").astype(float)
    iw = WCS(fits.getheader(f"{SRCDIR}/{o}/{o}_broad_flux.img"))
    yy, xx = np.where(np.isfinite(exp) & (exp > 0))
    wgt = exp[yy, xx]; wgt = wgt / wgt.sum()
    pick = rng.choice(len(yy), size=NR // 5, p=wgt)
    world = iw.pixel_to_world_values(xx[pick], yy[pick])
    r_rand.append(radio_at(np.asarray(world[0]), np.asarray(world[1])))
r_rand = np.concatenate(r_rand); r_rand = r_rand[np.isfinite(r_rand)]

print(f"N source positions (good) = {len(r_src)};  N sensitivity-weighted randoms = {len(r_rand)}")
print(f"median 1.4 GHz intensity  sources = {np.median(r_src):.4g} Jy/beam")
print(f"                          randoms = {np.median(r_rand):.4g} Jy/beam")
print(f"ratio (source/random medians) = {np.median(r_src)/np.median(r_rand):.3f}")

U, pU = mannwhitneyu(r_src, r_rand, alternative="greater")
D, pKS = ks_2samp(r_src, r_rand)
print(f"\nMann-Whitney U (H1: sources on brighter radio): p = {pU:.3f}")
print(f"KS two-sample: D = {D:.3f}, p = {pKS:.3f}")

# radio-bright vs radio-faint split (median of the sensitivity-weighted random field)
thr = np.median(r_rand)
n_bright = np.sum(r_src > thr); n_faint = np.sum(r_src <= thr)
# expected 50/50 under the sensitivity-weighted null by construction of thr on randoms
print(f"\nSplit at random-field median ({thr:.4g} Jy/beam):")
print(f"  sources on radio-bright half = {n_bright}, radio-faint half = {n_faint}")
exp_bright = len(r_src) * np.mean(r_rand > thr)
print(f"  expected on bright half (sensitivity null) = {exp_bright:.1f}")
from scipy.stats import binomtest
p_bin = binomtest(n_bright, len(r_src), np.mean(r_rand > thr)).pvalue
print(f"  binomial p (excess on bright half) = {p_bin:.3f}")

# Spearman: source-position radio brightness vs a uniform rank (sanity)
print(f"\n=> {'NO' if pU>0.05 else 'SIGNIFICANT'} preferential association with "
      f"radio-bright regions at p=0.05 (Mann-Whitney p={pU:.3f}).")

# 2026-10-08: the histogram figure (paper Fig. 7) is now made here, from the
# same arrays as the statistics (the July figure had no generator in the repo).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import cena_plotstyle  # noqa: F401  (house style, if importable)
except Exception:
    pass
bins = np.linspace(0, max(np.percentile(r_rand, 99.5), r_src.max()) * 1.02, 30)
fig, ax = plt.subplots(figsize=(4.2, 3.3))
ax.hist(r_rand, bins=bins, density=True, color="0.75", label="sensitivity-weighted random")
ax.hist(r_src, bins=bins, density=True, histtype="step", lw=1.6, color="#04064C",
        label=f"X-ray sources ({len(r_src)})")
ax.axvline(np.median(r_src), color="#04064C", ls="--", lw=1)
ax.axvline(np.median(r_rand), color="0.4", ls=":", lw=1)
ax.text(0.97, 0.62, f"Mann-Whitney $p$={pU:.2f}\nmedian ratio = {np.median(r_src)/np.median(r_rand):.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(fc="white", ec="0.6", lw=0.5))
ax.set_xlabel("1.4 GHz surface brightness (Jy beam$^{-1}$)")
ax.set_ylabel("normalised density")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
_out = f"{RES}/figures/cena_radio_hist.pdf"
fig.savefig(_out); plt.close(fig)
print(f"saved {_out}")

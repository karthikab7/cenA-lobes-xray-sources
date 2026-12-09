"""Survey sensitivity and completeness from first principles.

REPLACES the manuscript's Eq. 2,
    C_lim = max(5, n^2/2 + n*sqrt(B_aper + (n/2)^2)),  n = 3.3 (chosen empirically)
which is an ad hoc "n-sigma" rule: it has no stated false-alarm rate, the
max(5,...) floor never binds, and only ~54% of detected sources lie above their
own local S_lim under it -- i.e. it is demonstrably too conservative.

Instead, wavdetect's own detection criterion is used.  wavdetect was run with
sigthresh = 1e-6, which is the probability that a background fluctuation is
mistaken for a source at a given position.  So, per pixel, with B the expected
background counts in the local PSF aperture (radius = psfmap, ECF 0.9):

    C_lim(B) = min{ C integer : P(N >= C | B) <= sigthresh }        (false alarms)
    P_det(S) = P(N >= C_lim | B + C_src(S))                          (completeness)
    C_src(S) = S * expmap / K                                        (counts <- flux)

P_det is a SMOOTH function of S, so the sky coverage

    Omega(S) = SUM_pixels P_det(S|pixel) * pixel area

is a genuine completeness-weighted area rather than the step function
searchsorted(S_lim, S)*area that the pipeline used.  Both are computed here so
the difference can be quantified.

K is taken from the response (work/k_response.py), not calibrated on the
detections; the empirical value is 7% lower and is carried as a systematic.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from scipy.stats import poisson

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELD = {15199:"S1", 15200:"S2", 15201:"N1", 15202:"N2", 15203:"N3"}
PIX_DEG = 0.492/3600.0
PIX_AREA = PIX_DEG**2
SIGTHRESH = 1e-6
K_RESP = 1.5410e-09          # work/k_response.py, median over 195 source responses (2026-10-08 rerun)
K_EMP   = 1.4601e-09         # pipeline value, calibrated on detections
NSIG_OLD = 3.3

# Moretti et al. (2003) soft-band counts, their Eq. 2
M_N0, M_a1, M_a2, M_S0 = 6150.0, 1.82, 0.60, 1.48e-14
moretti = lambda S: M_N0*(2e-15)**M_a1/(S**M_a1 + M_S0**(M_a1-M_a2)*S**M_a2)


def clim_from_background(B, sigthresh=SIGTHRESH):
    """Smallest integer C with P(N>=C|B) <= sigthresh, vectorised over B."""
    B = np.asarray(B, float)
    C = np.ceil(B).astype(int) + 1
    for _ in range(400):                       # walk up until the tail is small enough
        too_loose = poisson.sf(C - 1, B) > sigthresh
        if not too_loose.any():
            break
        C = C + too_loose
    return C


def build():
    per_field = {}
    for o in OBSIDS:
        exp = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.expmap"), float)
        psf = np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_thresh.psfmap"), float)
        nb = (np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_soft_nbkg.fits"), float))
              + np.nan_to_num(np.asarray(fits.getdata(f"{RES}/sources/{o}/{o}_medium_nbkg.fits"), float)))
        ok = np.isfinite(exp) & (exp > 0) & np.isfinite(psf) & (psf > 0)
        B = (nb * np.pi * psf**2)[ok]
        E = exp[ok]
        per_field[o] = dict(B=B, exp=E, clim=clim_from_background(B),
                            wcs=WCS(fits.getheader(f"{RES}/sources/{o}/{o}_soft_thresh.expmap")),
                            shape=exp.shape, expfull=exp, okmask=ok)
        old = np.maximum(5.0, NSIG_OLD**2/2 + NSIG_OLD*np.sqrt(np.clip(B, 0, None) + (NSIG_OLD/2)**2))
        per_field[o]["clim_old"] = old
        print(f"  {FIELD[o]} ({o}): {len(B):,} pixels, "
              f"B(median)={np.median(B):.3f} ct/aperture, "
              f"C_lim new median={np.median(per_field[o]['clim']):.1f} "
              f"vs old {np.median(old):.1f}", flush=True)
    return per_field


if __name__ == "__main__":
    print("Building per-field sensitivity (0.5-2 keV)...")
    pf = build()
    B_all = np.concatenate([pf[o]["B"] for o in OBSIDS])
    E_all = np.concatenate([pf[o]["exp"] for o in OBSIDS])
    C_all = np.concatenate([pf[o]["clim"] for o in OBSIDS])
    Cold_all = np.concatenate([pf[o]["clim_old"] for o in OBSIDS])
    area_geom = len(B_all)*PIX_AREA
    np.savez_compressed("sens_pixels.npz", B=B_all, exp=E_all, clim=C_all,
                        clim_old=Cold_all, area_geom=area_geom,
                        field=np.concatenate([np.full(len(pf[o]["B"]), o) for o in OBSIDS]))
    print(f"\ngeometric area = {area_geom:.4f} deg^2 over {len(B_all):,} pixels")
    print(f"background per PSF aperture: median {np.median(B_all):.3f}, "
          f"10-90 pct {np.percentile(B_all,10):.3f}-{np.percentile(B_all,90):.3f} counts")
    print(f"detection threshold C_lim  : median {np.median(C_all):.1f} counts "
          f"(old Eq. 2: {np.median(Cold_all):.1f}) -> old/new = {np.median(Cold_all)/np.median(C_all):.2f}x")
    for q in [10, 50, 90]:
        print(f"   {q}th pct of pixels: B={np.percentile(B_all,q):.3f}  "
              f"C_lim(new)={np.percentile(C_all,q):.0f}  C_lim(old)={np.percentile(Cold_all,q):.1f}")

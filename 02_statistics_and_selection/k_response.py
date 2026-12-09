"""Derive the count->flux conversion K from the instrument response, per source.

K is defined by the pipeline as  K = F_{0.5-2} * expmap / C_net_{0.5-2}.

fluximage was run with default bands, so the soft expmap is MONOCHROMATIC at the
soft band's effective energy (0.92 keV) and carries no PSF term:
    expmap = t * A_nopsf(0.92 keV)
while the aperture net counts follow the aperture-corrected ARF:
    C_net  = t * INT_{0.5}^{2} f(E) A_arfcorr(E) dE
so, with t cancelling,
    K_resp = [INT E f(E) dE] * A_nopsf(0.92) / [INT f(E) A_arfcorr(E) dE]
for the assumed absorbed power law (Gamma = 1.7, N_H = 8.4e20, MM83 sections).

This is independent of the detections, so comparing it with the empirical K
tests both the calibration and my model of what the expmap contains.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, glob, os, sys
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
from hr_vs_nh import mm83_sigma

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OBSIDS = [15199, 15200, 15201, 15202, 15203]
GAMMA, NH_GAL = 1.7, 8.4e20
KEV2ERG = 1.602176634e-9
E_EFF_SOFT = 0.92                      # CIAO default soft band 0.5:1.2:0.92

aud = Table.read("k_audit.fits")
out = []
for o in OBSIDS:
    for arf_f in sorted(glob.glob(f"{RES}/photometry/{o}/{o}__[0-9][0-9][0-9][0-9].arf")):
        nop_f = arf_f.replace(".arf", "_nopsf.arf")
        if not os.path.exists(nop_f):
            continue
        with fits.open(arf_f) as h:
            d = h["SPECRESP"].data
            elo, ehi = d["ENERG_LO"].astype(float), d["ENERG_HI"].astype(float)
            A_corr = d["SPECRESP"].astype(float)
        with fits.open(nop_f) as h:
            A_nop = h["SPECRESP"].data["SPECRESP"].astype(float)
        E, dE = 0.5*(elo+ehi), ehi-elo
        f = E**(-GAMMA) * np.exp(-NH_GAL*mm83_sigma(E))        # photons/cm2/s/keV
        band = (E >= 0.5) & (E < 2.0)
        F_abs = np.sum(E[band]*f[band]*dE[band]) * KEV2ERG      # erg/cm2/s
        C_over_t = np.sum(f[band]*A_corr[band]*dE[band])        # counts/s
        A092 = float(np.interp(E_EFF_SOFT, E, A_nop))
        if C_over_t <= 0 or A092 <= 0:
            continue
        out.append((o, int(os.path.basename(arf_f).split("__")[1][:4]),
                    A092, float(np.interp(E_EFF_SOFT, E, A_corr)),
                    F_abs*A092/C_over_t))

R = Table(rows=out, names=("obsid","src","A_nopsf_092","A_corr_092","K_resp"))
kr = np.asarray(R["K_resp"], float)
print(f"response-derived K over {len(R)} source responses:")
print(f"  median {np.median(kr):.4e}   16-84 pct {np.percentile(kr,16):.4e} - "
      f"{np.percentile(kr,84):.4e}   full range {kr.min():.4e} - {kr.max():.4e}")
print(f"  scatter (std/median) = {100*np.std(kr)/np.median(kr):.1f}%")
print(f"\n  EMPIRICAL K used by the pipeline = 1.4601e-09")
print(f"  response-derived median K_resp   = {np.median(kr):.4e}  "
      f"({100*(np.median(kr)/1.4601e-09-1):+.1f}%)")
print(f"  mean photon energy implied       = {np.median(kr)/KEV2ERG:.3f} keV "
      f"(x A_nopsf/A_corr)")

# per-ObsID, as the review asked
print("\nper-ObsID response-derived K:")
for o in OBSIDS:
    m = R["obsid"] == o
    print(f"  {o}: N={int(m.sum()):3d}  median {np.median(kr[m]):.4e}  "
          f"({100*(np.median(kr[m])/np.median(kr)-1):+.1f}%)")

# join to the empirical values source-by-source where possible
print("\nsource-by-source agreement (same ObsID, matched by srcflux row order):")
good = []
for o in OBSIDS:
    ra_ = aud[aud["obsid"] == o]
    rr = R[R["obsid"] == o]
    n = min(len(ra_), len(rr))
    if n:
        good.append(np.asarray(ra_["K_net"], float)[:n] / np.asarray(rr["K_resp"], float)[:n])
g = np.concatenate(good)
g = g[np.isfinite(g) & (g > 0)]
print(f"  K_empirical / K_response: median {np.median(g):.3f}, "
      f"16-84 pct {np.percentile(g,16):.3f} - {np.percentile(g,84):.3f}")
R.write("k_response.fits", overwrite=True)

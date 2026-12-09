"""Conversion from soft-band (0.5-2 keV) flux to expected BROAD-band (0.5-7 keV)
aperture counts, for the assumed absorbed Gamma=1.7 spectrum, derived from the
per-source responses exactly as work/k_response.py does for the soft band.

    K_b = F_{0.5-2} * A_nopsf(2.3 keV) / INT_{0.5}^{7} f(E) A_arfcorr(E) dE

so that  C_broad = S_{0.5-2} * expmap_broad / K_b.  The broad expmap from
fluximage is monochromatic at the broad band's effective energy, 2.3 keV.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, glob, os, sys
from astropy.io import fits
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from hr_vs_nh import mm83_sigma

RES = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
GAMMA, NH_GAL, KEV2ERG = 1.7, 8.4e20, 1.602176634e-9
vals, ratio = [], []
for o in [15199, 15200, 15201, 15202, 15203]:
    for arf_f in sorted(glob.glob(f"{RES}/photometry/{o}/{o}__[0-9][0-9][0-9][0-9].arf")):
        nop_f = arf_f.replace(".arf", "_nopsf.arf")
        if not os.path.exists(nop_f): continue
        with fits.open(arf_f) as h:
            dd = h["SPECRESP"].data
            elo, ehi = dd["ENERG_LO"].astype(float), dd["ENERG_HI"].astype(float)
            Ac = dd["SPECRESP"].astype(float)
        An = fits.open(nop_f)["SPECRESP"].data["SPECRESP"].astype(float)
        E, dE = 0.5*(elo+ehi), ehi-elo
        f = E**(-GAMMA)*np.exp(-NH_GAL*mm83_sigma(E))
        soft = (E >= 0.5) & (E < 2.0); broad = (E >= 0.5) & (E < 7.0)
        F = np.sum(E[soft]*f[soft]*dE[soft])*KEV2ERG
        Cb = np.sum(f[broad]*Ac[broad]*dE[broad])
        Cs = np.sum(f[soft]*Ac[soft]*dE[soft])
        A23 = float(np.interp(2.3, E, An))
        if Cb > 0 and A23 > 0:
            vals.append(F*A23/Cb)
            ratio.append(Cb/Cs)
v = np.array(vals); r = np.array(ratio)
print(f"N responses = {len(v)}")
print(f"K_broad (soft flux -> broad counts via broad expmap):")
print(f"  median {np.median(v):.4e}   16-84 pct {np.percentile(v,16):.4e} - {np.percentile(v,84):.4e}")
print(f"broad/soft aperture count ratio for Gamma=1.7: median {np.median(r):.3f} "
      f"(16-84 pct {np.percentile(r,16):.3f} - {np.percentile(r,84):.3f})")

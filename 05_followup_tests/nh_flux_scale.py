#!/usr/bin/env python3
"""Flux-scale factor R (our absorbed 0.5-2 keV fluxes -> Moretti et al. scale) if the
Galactic column toward the fields is the HI4PI value rather than the 8.4e20 assumed.

Our quoted flux for a source of photon normalisation N0:  F_q = counts * ECF(8.4e20),
counts = N0 * CR(NH_true),  ECF(8.4) = Fband(8.4)/CR(8.4)   (CR: ARF-folded 0.5-2 keV
count rate per unit normalisation).  Moretti flux: F_M = N0 * Fband(1.6e20).
So R = F_M/F_q = Fband(1.6)/Fband(8.4) * CR(8.4)/CR(NH_true); for NH_true = 8.4e20 this is
the paper's 1.198.  Gamma = 1.7; ARF of a representative S1 source; MM83 cross-sections
(as in the paper's flux_scale.py)."""
import io, contextlib, sys
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
with contextlib.redirect_stdout(io.StringIO()):
    from hr_vs_nh import mm83_sigma
ARF = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/photometry/15199/15199__0001.arf"
a = fits.getdata(ARF, 1); Ea = 0.5*(a["ENERG_LO"]+a["ENERG_HI"]); A = a["SPECRESP"]
E = np.arange(0.5, 2.0, 0.001) + 0.0005; dE = 0.001; Aint = np.interp(E, Ea, A)
def Fband(nh, g=1.7): return np.sum(E*E**-g*np.exp(-nh*mm83_sigma(E))*dE)
def CR(nh, g=1.7):    return np.sum(Aint*E**-g*np.exp(-nh*mm83_sigma(E))*dE)
R = lambda nht: Fband(1.6e20)/Fband(8.4e20)*CR(8.4e20)/CR(nht)
print(f"check, NH_true=8.4e20: R = {R(8.4e20):.4f} (paper: 1.198)")
t = Table.read("nh/hi4pi_per_field.csv", format="ascii.csv")
for r in t:
    print(f"{r['field']}: HI4PI {r['NH_med']:.3g} -> R = {R(r['NH_med']):.4f}")
m = float(np.mean(t["NH_med"]))
print(f"mean field HI4PI {m:.3g} -> R = {R(m):.4f}  (vs 1.198: {100*(R(m)/R(8.4e20)-1):+.1f}%)")
np.savez("nh/R_hi4pi.npz", R_mean=R(m), NH_mean=m, R_84=R(8.4e20))

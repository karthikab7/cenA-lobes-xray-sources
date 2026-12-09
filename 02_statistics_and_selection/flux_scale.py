"""Put our fluxes and Moretti et al. (2003) on a common flux scale.

Moretti et al. state (their Sect. 2) a count-rate-to-flux conversion computed
for Galactic N_H = 1.6e20 cm^-2 and a power law of Gamma = 1.4, and their
integrated source spectrum is consistent with Gamma = 1.4.  Our catalogue
fluxes are the 0.5-2 keV model fluxes ABSORBED by the Galactic column toward
Cen A, N_H = 8.4e20 cm^-2, for Gamma = 1.7.

The same extragalactic population therefore appears systematically FAINTER in
our fields than in Moretti's, purely because of the 5x higher Galactic column.
Comparing the two without correcting for this understates our counts.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, sys, io, contextlib, glob
from astropy.io import fits
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
with contextlib.redirect_stdout(io.StringIO()):
    from hr_vs_nh import mm83_sigma

KEV2ERG = 1.602176634e-9
NH_CENA, NH_MOR = 8.4e20, 1.6e20

E = np.arange(0.5, 2.0, 0.001) + 0.0005
dE = 0.001
def band_flux(nh, gamma):
    f = E**(-gamma)*np.exp(-nh*mm83_sigma(E))
    return np.sum(E*f*dE)*KEV2ERG, np.sum(f*dE)

print("0.5-2 keV energy flux per unit photon normalisation:")
for g in (1.4, 1.7, 2.0):
    Fc, _ = band_flux(NH_CENA, g)
    Fm, _ = band_flux(NH_MOR, g)
    F0, _ = band_flux(0.0, g)
    print(f"  Gamma={g}:  N_H=8.4e20 -> {Fc:.4e};  N_H=1.6e20 -> {Fm:.4e};  "
          f"ratio(1.6/8.4) = {Fm/Fc:.4f};  unabsorbed/8.4e20 = {F0/Fc:.4f}")

g = 1.7
Fc, _ = band_flux(NH_CENA, g)
Fm, _ = band_flux(NH_MOR, g)
R = Fm/Fc
print(f"\nADOPTED correction to Moretti's flux scale (Gamma=1.7): x{R:.4f}")
print(f"  i.e. our quoted fluxes must be multiplied by {R:.3f} before comparison")
print(f"  effect on cumulative counts at the bright-end slope 1.82: x{R**1.82:.2f}")
print(f"  effect at the faint-end slope 0.60:                       x{R**0.60:.2f}")

# spectral-shape systematic: Moretti's integrated spectrum is Gamma=1.4
F14c, _ = band_flux(NH_CENA, 1.4)
F14m, _ = band_flux(NH_MOR, 1.4)
print(f"\n  if the population is really Gamma=1.4 rather than 1.7, the same "
      f"correction is x{F14m/F14c:.4f} -> a {100*abs(F14m/F14c - R)/R:.1f}% systematic")
np.savez("flux_scale.npz", R=R, R_g14=F14m/F14c)

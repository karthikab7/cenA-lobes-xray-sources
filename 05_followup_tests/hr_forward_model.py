#!/usr/bin/env python3
"""Forward-modelled hardness-ratio distribution of the good, non-stellar sources.

Population model (observed-frame, z=0 columns):
  Gamma ~ Normal(mu, 0.25)
  N_H,int: Galactic only with prob. f0; log-uniform 1e21-1e22 with prob. f1;
           log-uniform 1e22-1e23 with prob. f2  (f0 = 1 - f1 - f2)
  Galactic column 6.4e20 (HI4PI field mean; follow-up nh/ test).
Each model source is assigned the measured total aperture intensity (Lam) of a
real good source; soft (0.5-2) and hard (2-7 keV) counts are Poisson with the
response-folded fractions (reanalysis work/hr_vs_nh.py: ACIS-I ARF+RMF), and
HR = (H-S)/(H+S).  Background is neglected (good sources), and HR is the raw
count ratio rather than the posterior median (small difference at these counts).
Fit: grid over (mu, f1, f2) minimising the KS distance to the observed HR
(posterior medians) of the same sources; 30 Monte-Carlo realisations per point.
"""
import io, contextlib, sys
import numpy as np
from astropy.table import Table
from scipy.stats import ks_2samp
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work")
with contextlib.redirect_stdout(io.StringIO()):
    import hr_vs_nh as H

NH_GAL = 0.064  # 1e22 units
cat = Table.read("/home/hashirama/research/paper1_cenA/submission_2026-10-09/arxiv/source/anc/cena_catalog.fits")
s = lambda k: np.array([str(x).strip() for x in cat[k]])
sel = (s("Good") == "Y") & (s("Class") != "star")
hr_obs = np.asarray(cat["HR"], float)[sel]
lam = np.asarray(cat["Lam"], float)[sel]
print(f"{sel.sum()} good non-stellar sources; observed median HR {np.median(hr_obs):+.3f}")

# soft-count fraction on a (Gamma, logNH) grid
G = np.arange(1.0, 2.81, 0.05); L = np.arange(19.0, 23.51, 0.05)
FS = np.empty((len(G), len(L)))
for i, g in enumerate(G):
    for j, l in enumerate(L):
        hr = H.HR(NH_GAL + (10**l if l > 19.0 else 0.0)/1e22, g)
        FS[i, j] = (1 - hr)/2


def fs_of(g, l):
    i = np.clip(np.round((g - G[0])/0.05).astype(int), 0, len(G)-1)
    j = np.clip(np.round((l - L[0])/0.05).astype(int), 0, len(L)-1)
    return FS[i, j]


def simulate(mu, f1, f2, rng, nrep=30):
    n = len(lam)*nrep
    g = rng.normal(mu, 0.25, n)
    u = rng.random(n)
    l = np.where(u < f2, rng.uniform(22, 23, n), np.where(u < f2+f1, rng.uniform(21, 22, n), 19.0))
    lt = np.tile(lam, nrep)
    S = rng.poisson(lt*fs_of(g, l)); Hh = rng.poisson(lt*(1-fs_of(g, l)))
    ok = (S+Hh) > 0
    return ((Hh-S)/np.maximum(S+Hh, 1))[ok]


rng = np.random.default_rng(42)
best = None; grid = []
for mu in np.arange(1.4, 2.21, 0.05):
    for f2 in np.arange(0.0, 0.41, 0.025):
        for f1 in np.arange(0.0, 0.91-f2, 0.05):
            sim = simulate(mu, f1, f2, rng)
            D, p = ks_2samp(hr_obs, sim)
            grid.append((mu, f1, f2, D, p))
            if best is None or D < best[3]:
                best = (mu, f1, f2, D, p)
grid = np.array(grid)
print(f"best fit: mu_Gamma={best[0]:.2f}, f_mild={best[1]:.2f}, f_abs(>1e22)={best[2]:.3f}, KS D={best[3]:.3f}, p={best[4]:.2f}")
acc = grid[grid[:, 4] > 0.05]
print(f"models with KS p>0.05: {len(acc)} of {len(grid)}; f_abs range {acc[:,2].min():.3f}-{acc[:,2].max():.3f}; "
      f"mu range {acc[:,0].min():.2f}-{acc[:,0].max():.2f}; f_mild range {acc[:,1].min():.2f}-{acc[:,1].max():.2f}")
for label, (mu, f1, f2) in {"pure unabsorbed, Gamma=1.7": (1.7, 0, 0), "pure unabsorbed, Gamma=1.9": (1.9, 0, 0),
                            "pure unabsorbed, Gamma=1.4": (1.4, 0, 0)}.items():
    D, p = ks_2samp(hr_obs, simulate(mu, f1, f2, rng))
    print(f"{label}: KS D={D:.3f}, p={p:.3g}")
Table(grid, names=("mu_gamma", "f_mild", "f_abs", "KS_D", "KS_p")).write(
    "/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/hr_forward/hr_model_grid.fits", overwrite=True)

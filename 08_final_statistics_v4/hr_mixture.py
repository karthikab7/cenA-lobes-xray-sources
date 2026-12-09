"""Exact finite-mixture posterior sampler for the band intensity (replaces the
quadrature in reanalysis_2026-10-08/scripts/hr_posterior.py, whose linear b grid does
not integrate the b^-1/2 Jeffreys singularity at b = 0 and so is biased when the
background-aperture count B is small; logs/check_small_B.log).

mu_s = f*lam + Om_s*b, mu_b = g*lam + Om_b*b. Priors lam^-a, b^-a with a = 1/2
(Jeffreys) or a = 0 (flat). Expanding the Poisson factors and integrating b:
  p(lam|C,B) ~ sum_{k<=C} sum_{j<=B} W_kj Gamma(lam; shape k+j+1-a, rate f+g)
  W_kj = f^k g^j Om_s^{C-k} Om_b^{B-j} / [k! j! (C-k)! (B-j)!]
         * Gamma(C-k+B-j+1-a) / (Om_s+Om_b)^{C-k+B-j+1-a}
         * Gamma(k+j+1-a) / (f+g)^{k+j+1-a}
"""
import numpy as np
from scipy.special import gammaln, logsumexp


def log_weights(C, B, Om_s, Om_b, f, g, a):
    C, B = int(round(C)), int(round(B))
    k = np.arange(C + 1)[:, None]; j = np.arange(B + 1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(g) if g > 0 else -np.inf
        jl = np.where(j == 0, 0.0, j * lg)                 # g^0 = 1 even when g = 0
        lw = (k * np.log(f) + jl - gammaln(k + 1) - gammaln(C - k + 1) + (C - k) * np.log(Om_s)
              - gammaln(j + 1) - gammaln(B - j + 1) + (B - j) * np.log(Om_b)
              + gammaln(C - k + B - j + 1 - a) - (C - k + B - j + 1 - a) * np.log(Om_s + Om_b)
              + gammaln(k + j + 1 - a) - (k + j + 1 - a) * np.log(f + g))
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    shape = (k + j + 1 - a) * np.ones_like(lw)
    return lw.ravel(), shape.ravel()


def draw(C, B, Om_s, Om_b, f, g, prior, n, rng):
    a = 0.5 if prior == "jeffreys" else 0.0
    lw, shape = log_weights(C, B, Om_s, Om_b, f, g, a)
    p = np.exp(lw - logsumexp(lw)); p /= p.sum()
    comp = rng.choice(len(p), size=n, p=p)
    return rng.gamma(shape[comp], 1.0 / (f + g))

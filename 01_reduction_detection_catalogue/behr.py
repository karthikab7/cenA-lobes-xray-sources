#!/usr/bin/env python3
"""SUPERSEDED bounded hardness-ratio sampler.  Use scripts/hr_posterior.py.

Retained only to reproduce the pre-2026-09-18 version of the catalogue.  It
holds the background FIXED at gross minus net, so the posterior it samples is a
truncated gamma density; with background present the correct posterior for the
band intensity is a mixture of gamma densities (Primini & Kashyap 2014, ApJ
796, 24), which is what scripts/hr_posterior.py evaluates.  The published HR
values now come from that module; re-run in catalogue order this sampler
reproduces them only to a median 0.017 (maximum 0.51).

Bounded Bayesian hardness ratio (BEHR-style; Park et al. 2006).

The naive net-count ratio HR = (H - S)/(H + S) becomes unbounded once
background subtraction drives a band's net counts negative, so the lowest-count
Cen A sources acquired unphysical |HR| > 1.  Here the source-aperture GROSS
counts in each band are modelled as n ~ Poisson(s + b), with the background
expectation b = gross - net treated as known (the background region is far
larger than the source aperture), and a prior proportional to
(s+b)^-1/2 -- NOT the Jeffreys s^-1/2 on the source intensity -- is implied by
drawing s+b from Gamma(n+1/2, 1).  HR is bounded to [-1, 1] by construction.
We report the posterior median and the 68% equal-tail half-width.

Bands: S = 0.5-2.0 keV (soft + medium), H = 2.0-7.0 keV (hard).
"""
import numpy as np


def bayes_hr(gross_s, bkg_s, gross_h, bkg_h, nmc=20000, prior=0.5, seed=20260715):
    """Return (HR_median, HR_68pct_halfwidth) arrays for the given sources.

    Parameters use per-source GROSS counts and known background expectations
    (b = gross - net) in the combined soft (0.5-2 keV) and hard (2-7 keV) bands.
    """
    rng = np.random.default_rng(seed)

    def draw(g, b):
        g = int(round(float(g)))
        b = max(float(b), 0.0)
        # lambda = s + b ~ Gamma(g + prior, 1) truncated to lambda >= b; s >= 0
        buf, need = [], nmc
        while need > 0:
            lam = rng.gamma(g + prior, 1.0, size=max(need * 2, 2000))
            lam = lam[lam >= b]
            buf.append(lam)
            need -= lam.size
        return np.concatenate(buf)[:nmc] - b

    gross_s = np.asarray(gross_s, float)
    bkg_s = np.asarray(bkg_s, float)
    gross_h = np.asarray(gross_h, float)
    bkg_h = np.asarray(bkg_h, float)
    n = len(gross_s)
    med = np.empty(n)
    err = np.empty(n)
    for i in range(n):
        s = draw(gross_s[i], bkg_s[i])
        h = draw(gross_h[i], bkg_h[i])
        den = s + h
        r = np.where(den > 0, (h - s) / den, 0.0)
        med[i] = np.median(r)
        err[i] = 0.5 * (np.percentile(r, 84) - np.percentile(r, 16))
    return med, err

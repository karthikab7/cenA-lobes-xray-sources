#!/usr/bin/env python3
"""Background-marginalised posteriors for band intensities and hardness ratios.

This is the estimator described in Appendix A of the Cen A giant-lobe paper and
it supersedes scripts/behr.py, which held the background fixed at gross minus
net.  Aperture counts C (source aperture, area Om_s) and B (background
aperture, area Om_b) are independent Poisson variables with means

    mu_s = lambda + Om_s*b          mu_b = gamma*lambda + Om_b*b

(Primini & Kashyap 2014, ApJ 796, 24; hereafter PK14), where lambda is the
expected SOURCE counts inside the source aperture, b the background surface
density and gamma = g/f the ratio of the PSF fractions enclosed by the
background and source apertures -- i.e. the source's own leakage into the
background region.  Working in this aperture frame is deliberate: the
per-source ARFs were produced with specextract correctpsf=no followed by
arfcorr, so they already carry the energy-dependent enclosed-PSF fraction, and
a model folded through them predicts the counts collected in the aperture.
Measuring HR from PSF-corrected intensities while comparing it with loci folded
through those ARFs would mix the two frames.

With background present the posterior for lambda is NOT a gamma density: it is
a finite mixture of gamma densities, one per way of attributing the aperture
counts to source or background (PK14 Eq. 16, reproduced here as pk14_eq16 for
the flat-prior case).  quad() evaluates it numerically for the Jeffreys priors
actually adopted, on a sqrt(lambda) grid that absorbs the lambda^-1/2
singularity at the origin exactly.  With matching priors the two agree to
<4e-4 in log density and 1e-6 in the posterior median over the whole catalogue
(paper1_cenA/kashyap_appendix_2026-09-18/work/validate_eq16.py).
"""

import numpy as np
from scipy.special import gammaln, logsumexp


def pk14_eq16(s, C, B, Om_s, Om_b, f, g):
    """PK14 Eq. 16 (non-informative priors alpha=1, beta=0), evaluated at s.

    P(s|C,B) = (Om_b f - Om_s g) e^-(f+g)s
               sum_k sum_j (f s)^k Om_s^(C-k) / [k! (C-k)!]
                         * (g s)^j Om_b^(B-j) / [j! (B-j)!]
                         * Gamma(C-k+B-j+1) / (Om_s+Om_b)^(C-k+B-j+1)
    Returned unnormalised (the leading constant is dropped).
    """
    C, B = int(round(C)), int(round(B))
    s = np.atleast_1d(np.asarray(s, float))
    k = np.arange(C + 1)[:, None, None]
    j = np.arange(B + 1)[None, :, None]
    ss = s[None, None, :]
    with np.errstate(divide='ignore'):
        lt = (k * np.log(f * ss + 1e-300) - gammaln(k + 1) - gammaln(C - k + 1)
              + (C - k) * np.log(Om_s)
              + j * np.log(g * ss + 1e-300) - gammaln(j + 1) - gammaln(B - j + 1)
              + (B - j) * np.log(Om_b)
              + gammaln(C - k + B - j + 1)
              - (C - k + B - j + 1) * np.log(Om_s + Om_b))
    out = logsumexp(lt, axis=(0, 1)) - (f + g) * s
    return out - out.max()          # log density, peak-normalised


def quad(C, B, Om_s, Om_b, f, g, prior='jeffreys', ns=1400, nb=400, smax=None):
    """log p(s|C,B) on a sqrt(s) grid, marginalising b by trapezoid.

    prior='jeffreys' : p(s,b) ~ s^-1/2 b^-1/2   (BEHR's choice, on s and b)
    prior='flat'     : p(mu_s,mu_b) ~ const     (PK14 Eq. 16); the (s,b)
                       Jacobian is constant, so this is flat in s,b too.
    The sqrt(s) grid absorbs the integrable s^-1/2 singularity at s=0 exactly.
    """
    if smax is None:
        smax = max((C + 6 * np.sqrt(C + 1) + 12) / max(f, 1e-3), 30.0)
    u = np.linspace(0.0, np.sqrt(smax), ns)
    s = u ** 2
    bhat = max(B, 1.0) / Om_b
    bmax = bhat + 8 * np.sqrt(B + 1) / Om_b
    b = np.linspace(1e-12, bmax, nb)
    mu_s = f * s[:, None] + Om_s * b[None, :]
    mu_b = g * s[:, None] + Om_b * b[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        lg = C * np.log(mu_s) - mu_s + B * np.log(mu_b) - mu_b
        if prior == 'jeffreys':
            lg = lg - 0.5 * np.log(b[None, :] + 1e-300)   # s^-1/2 handled by du
        lg = np.where(np.isfinite(lg), lg, -np.inf)
        lg -= np.nanmax(lg)
        p_s = np.trapezoid(np.exp(lg), b, axis=1)
    if prior == 'flat':
        p_s = p_s * (2 * u)          # ds = 2u du, no s^-1/2 to absorb
    p_s = np.where(np.isfinite(p_s), p_s, 0.0)
    norm = np.trapezoid(p_s, u)
    return u, p_s / (norm if norm > 0 else 1.0)


# ---- per-source machinery (bands, sampling, intervals) -------------------

from astropy.table import Table  # noqa: E402

RNG = np.random.default_rng(20260918)
NS = 60000
VARIANTS = ["P0", "P1", "P2", "P3", "P4"]

def combine(t, i):
    """Per-source (C, B, Om_s, Om_b, f, g) for the combined S band and H band."""
    cs, cm = float(t["C_soft"][i]), float(t["C_medium"][i])
    w = np.array([cs, cm]) if (cs + cm) > 0 else np.array([0.5, 0.5])
    w = w / w.sum()
    return {
        "S": dict(C=cs + cm,
                  B=float(t["B_soft"][i]) + float(t["B_medium"][i]),
                  Om_s=float(t["Om_s_soft"][i]), Om_b=float(t["Om_b_soft"][i]),
                  f=w[0] * float(t["f_soft"][i]) + w[1] * float(t["f_medium"][i]),
                  g=w[0] * float(t["g_soft"][i]) + w[1] * float(t["g_medium"][i])),
        "H": dict(C=float(t["C_hard"][i]), B=float(t["B_hard"][i]),
                  Om_s=float(t["Om_s_hard"][i]), Om_b=float(t["Om_b_hard"][i]),
                  f=float(t["f_hard"][i]), g=float(t["g_hard"][i])),
    }


def draw_band(par, variant, n=NS):
    C, B = par["C"], par["B"]
    Om_s, Om_b, f, g = par["Om_s"], par["Om_b"], par["f"], par["g"]
    if variant == "P0":                       # published sampler, b fixed at gross-net
        b = B * Om_s / Om_b
        buf, need = [], n
        while need > 0:
            lam = RNG.gamma(int(round(C)) + 0.5, 1.0, size=max(2 * need, 2000))
            lam = lam[lam >= b]
            buf.append(lam); need -= lam.size
        return np.concatenate(buf)[:n] - b
    if variant == "P4":                       # PSF-corrected frame
        ff, gg = f, g
    elif variant == "P2":                     # aperture frame, no source leakage
        ff, gg = 1.0, 0.0
    else:                                     # P1, P3: aperture frame with leakage
        ff, gg = 1.0, g / max(f, 1e-6)
    prior = "flat" if variant == "P3" else "jeffreys"
    u, p = quad(C, B, Om_s, Om_b, ff, gg, prior=prior)
    cdf = np.cumsum(p); cdf /= cdf[-1]
    return np.interp(RNG.random(n), cdf, u) ** 2


def hpd(x, frac=0.68):
    xs = np.sort(x); k = int(frac * len(xs))
    i = int(np.argmin(xs[k:] - xs[:len(xs) - k]))
    return xs[i], xs[i + k]



"""Re-run reanalysis_2026-10-08/work/pk14_hr.py with the exact mixture sampler for
P1-P4 (P0 unchanged), same ingredients, same band combination, same seed and draws."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from astropy.table import Table
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/scripts")
sys.path.insert(0, "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-06/scripts")
import hr_posterior as P
from hr_posterior import combine, hpd, NS, VARIANTS
import hr_mixture as M
RNG = np.random.default_rng(20260918)
W = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/work"
t = Table.read(f"{W}/pk14_ingredients.fits")


def draw_band(par, variant, n=NS):
    if variant == "P0":
        P.RNG = RNG
        return P.draw_band(par, "P0", n)
    C, B, Om_s, Om_b, f, g = par["C"], par["B"], par["Om_s"], par["Om_b"], par["f"], par["g"]
    if variant == "P4":
        ff, gg = f, g
    elif variant == "P2":
        ff, gg = 1.0, 0.0
    else:
        ff, gg = 1.0, g / max(f, 1e-6)
    return M.draw(C, B, Om_s, Om_b, ff, gg, "flat" if variant == "P3" else "jeffreys", n, RNG)


out = Table()
for k in ["ROW", "FIELD", "OBSID", "RA", "DEC", "QUALITY", "GROSS_broad", "NET_broad"]:
    out[k] = t[k]
for variant in VARIANTS:
    cols = {k: np.empty(len(t)) for k in ["HR", "LO", "HI", "HPDLO", "HPDHI", "MODE", "LAM", "LAMLO", "LAMHI"]}
    for i in range(len(t)):
        par = combine(t, i)
        lS, lH = draw_band(par["S"], variant), draw_band(par["H"], variant)
        den = np.where(lS + lH > 0, lS + lH, 1e-12); hr = (lH - lS) / den
        cols["HR"][i] = np.median(hr); cols["LO"][i], cols["HI"][i] = np.percentile(hr, [16, 84])
        cols["HPDLO"][i], cols["HPDHI"][i] = hpd(hr)
        h, e = np.histogram(hr, bins=120, range=(-1, 1)); h = np.convolve(h, np.ones(5) / 5, mode="same")
        cols["MODE"][i] = 0.5 * (e[int(np.argmax(h))] + e[int(np.argmax(h)) + 1])
        cols["LAM"][i] = np.median(den); cols["LAMLO"][i], cols["LAMHI"][i] = np.percentile(den, [16, 84])
    for k, v in cols.items():
        out[f"{k}_{variant}"] = v
    print(variant, "done", flush=True)
out.write("out/pk14_hr_mixture.fits", overwrite=True)

#!/usr/bin/env python3
"""Spatial comparison of the lobe-field X-ray sources with a radio map
(referee comment 5, aa63485-26, revision of 2026-10-29).

Works on any total-intensity map (Parkes 1.4 GHz of O'Sullivan et al. 2013,
or the MWA 185 MHz image of McKinley et al. 2022 once it can be downloaded
from CDS, J/other/NatAs/6.109).  Catalogue = the as-reviewed 185-source
catalogue (manuscript/anc/cena_catalog.fits), good sample only, as in the
paper.

Tests (sources vs randoms drawn inside the ACIS footprints):
  1. radio surface brightness at each position (Mann-Whitney, KS, bright/faint
     split at the random median)            -> association with the bright lobe
  2. the same on a high-pass ("unsharp") map = map minus the map smoothed with
     a Gaussian of FWHM = HP_FACTOR x beam   -> association with structure on
     scales of a few beams (filaments), independent of the large-scale lobe
     brightness gradient
  3. (high-resolution map only) test 1 repeated after convolving the map to the
     Parkes beam: separates resolution from observing frequency.
  4. (--median-arcmin, high-resolution map only) "diffuse" map = map median-
     filtered over a window of that size, which removes compact (unresolved)
     radio sources, many of them the radio counterparts of background AGN, and
     keeps the extended lobe emission; tests 1 and 2 are repeated on it
     ("diffuse", "diffuse_highpass").
  5. (--compact-snr) compact radio counterparts: local maxima of (map - diffuse)
     above SNR x local rms; count X-ray sources with such a peak within
     --match-arcsec, against the same count at the random positions.

Random positions:
  --weight expmap  : soft/broad exposure map (*_thresh.expmap), as the paper
                     text describes                               [default]
  --weight fluximg : *_broad_flux.img, which is what the original script
                     (reanalysis_2026-10-08/scripts/radio_correlation.py)
                     actually used; kept only to reproduce the published
                     numbers
Sampling: --interp nearest (original) or bilinear.

Usage:
  python radio_compare.py MAP.fits --label parkes1400 --beam-arcmin 14.4
  python radio_compare.py cena_mwa.fits --label mwa185 --beam-arcmin <from header> \
         --match-beam-arcmin 14.4
"""
import argparse, json, os
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import mannwhitneyu, ks_2samp, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
CAT_DEFAULT = "/home/hashirama/research/paper1_cenA/manuscript_v3_2026-10-09/anc/cena_catalog.fits"   # v3, 194 sources
SRC_DEFAULT = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/sources"            # fresh chandra_repro maps
OBSIDS = [15199, 15200, 15201, 15202, 15203]
FIELDS = {15199: "S1", 15200: "S2", 15201: "N1", 15202: "N2", 15203: "N3"}

ap = argparse.ArgumentParser()
ap.add_argument("map")
ap.add_argument("--label", required=True)
ap.add_argument("--beam-arcmin", type=float, default=None,
                help="FWHM of the restoring beam (circularised); default sqrt(BMAJ*BMIN) from the header")
ap.add_argument("--match-beam-arcmin", type=float, default=None,
                help="also convolve to this FWHM (e.g. the Parkes beam)")
ap.add_argument("--hp-factor", type=float, default=5.0)
ap.add_argument("--median-arcmin", type=float, default=None,
                help="median-filter window for the diffuse (compact-source-free) map")
ap.add_argument("--compact-snr", type=float, default=None,
                help="detection threshold for compact radio peaks (needs --median-arcmin)")
ap.add_argument("--match-arcsec", type=float, default=20.0)
ap.add_argument("--rms-box-arcmin", type=float, default=15.0)
ap.add_argument("--weight", choices=["expmap", "fluximg", "rotate"], default="expmap",
                help="rotate = each source re-placed at its own off-axis angle about "
                     "its field's aimpoint at a random position angle (keeps the "
                     "off-axis selection exactly; must land on exposure > 0)")
ap.add_argument("--interp", choices=["nearest", "bilinear"], default="bilinear")
ap.add_argument("--nrand", type=int, default=20000)
ap.add_argument("--seed", type=int, default=20260715)
ap.add_argument("--outdir", default=f"{HERE}/out")
ap.add_argument("--cat", default=CAT_DEFAULT)
ap.add_argument("--srcdir", default=SRC_DEFAULT)
ap.add_argument("--ngood", type=int, default=152, help="sanity check on the good-sample size")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
rng = np.random.default_rng(a.seed)

# ---- catalogue (as reviewed) ------------------------------------------------
CAT, SRCDIR = a.cat, a.srcdir
t = Table.read(CAT)
good = np.array([(x.decode() if isinstance(x, bytes) else str(x)).strip() == "Y"
                 for x in t["Good"]])                     # 114 of 185
assert good.sum() == a.ngood, good.sum()
ra = np.asarray(t["RAdeg"], float)[good]
dec = np.asarray(t["DEdeg"], float)[good]

# ---- radio map, clean 2-D celestial WCS --------------------------------------
h = fits.getheader(a.map)
img = np.squeeze(fits.getdata(a.map)).astype(float)
try:
    w = WCS(h).celestial
except Exception:   # Parkes map: degenerate 3rd axis -> rebuild from celestial keywords
    w = WCS(naxis=2)
    for k in ("ctype", "crval", "crpix", "cdelt"):
        setattr(w.wcs, k, [h[f"{k.upper()}1"], h[f"{k.upper()}2"]])
pixdeg = abs(w.proj_plane_pixel_scales()[0].to_value("deg"))
if a.beam_arcmin is None:
    a.beam_arcmin = 60.0 * np.sqrt(h["BMAJ"] * h["BMIN"])   # BMAJ/BMIN in deg (FITS convention)
    print(f"beam from header: BMAJ={h['BMAJ']*3600:.1f}\" BMIN={h['BMIN']*3600:.1f}\" -> {a.beam_arcmin:.2f}'")
beam_pix = a.beam_arcmin / 60.0 / pixdeg
sig = lambda fwhm_pix: fwhm_pix / 2.3548


def smooth(m, fwhm_pix):
    ok = np.isfinite(m)
    num = gaussian_filter(np.where(ok, m, 0.0), sig(fwhm_pix))
    den = gaussian_filter(ok.astype(float), sig(fwhm_pix))
    out = num / np.where(den > 0, den, np.nan)
    out[~ok] = np.nan
    return out


maps = {"total": img}
maps["highpass"] = img - smooth(img, a.hp_factor * beam_pix)
if a.median_arcmin:
    from scipy.ndimage import median_filter
    wpix = int(round(a.median_arcmin / 60.0 / pixdeg)) | 1          # odd window
    diffuse = median_filter(np.where(np.isfinite(img), img, np.nanmedian(img)), size=wpix)
    diffuse[~np.isfinite(img)] = np.nan
    maps["diffuse"] = diffuse
    maps["diffuse_highpass"] = diffuse - smooth(diffuse, a.hp_factor * beam_pix)
if a.match_beam_arcmin and a.match_beam_arcmin > a.beam_arcmin:
    k = np.sqrt(a.match_beam_arcmin**2 - a.beam_arcmin**2) / 60.0 / pixdeg
    maps["beam_matched"] = smooth(img, k)


def sample(m, rr, dd):
    x, y = w.world_to_pixel_values(rr, dd)
    if a.interp == "nearest":
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        ok = (iy >= 0) & (iy < m.shape[0]) & (ix >= 0) & (ix < m.shape[1])
        out = np.full(len(rr), np.nan)
        out[ok] = m[iy[ok], ix[ok]]
        return out
    return map_coordinates(m, [y, x], order=1, mode="constant", cval=np.nan)


# ---- random positions inside the ACIS footprints -----------------------------
rr_all, dd_all = [], []
if a.weight == "rotate":
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    fld = np.array([(x.decode() if isinstance(x, bytes) else str(x)).strip()
                    for x in t["Field"]])[good]
    per_src = max(1, a.nrand // len(ra))
    for o in OBSIDS:
        fn = f"{SRCDIR}/{o}/{o}_broad_thresh.expmap"
        hh = fits.getheader(fn); e = fits.getdata(fn).astype(float)
        iw = WCS(hh).celestial
        aim = SkyCoord(hh["RA_PNT"] * u.deg, hh["DEC_PNT"] * u.deg)
        m = fld == FIELDS[o]
        src = SkyCoord(ra[m] * u.deg, dec[m] * u.deg)
        sep = aim.separation(src)
        for s_ in sep:
            got = 0
            while got < per_src:
                pa = rng.uniform(0, 360, 4 * per_src) * u.deg
                c = aim.directional_offset_by(pa, s_)
                x, y = iw.world_to_pixel_values(c.ra.deg, c.dec.deg)
                ix, iy = np.round(x).astype(int), np.round(y).astype(int)
                ok = (iy >= 0) & (iy < e.shape[0]) & (ix >= 0) & (ix < e.shape[1])
                ok[ok] &= e[iy[ok], ix[ok]] > 0
                k = np.where(ok)[0][: per_src - got]
                rr_all.append(c.ra.deg[k]); dd_all.append(c.dec.deg[k]); got += len(k)
for o in (OBSIDS if a.weight != "rotate" else []):
    fn = (f"{SRCDIR}/{o}/{o}_broad_thresh.expmap" if a.weight == "expmap"
          else f"{SRCDIR}/{o}/{o}_broad_flux.img")
    e = fits.getdata(fn).astype(float)
    iw = WCS(fits.getheader(fn)).celestial
    yy, xx = np.where(np.isfinite(e) & (e > 0))
    p = e[yy, xx] / e[yy, xx].sum()
    pick = rng.choice(len(yy), size=a.nrand // len(OBSIDS), p=p)
    if a.interp == "nearest":       # original scheme: pixel centres, no jitter
        wr = iw.pixel_to_world_values(xx[pick], yy[pick])
    else:
        wr = iw.pixel_to_world_values(xx[pick] + rng.random(len(pick)) - 0.5,
                                      yy[pick] + rng.random(len(pick)) - 0.5)
    rr_all.append(np.asarray(wr[0])); dd_all.append(np.asarray(wr[1]))
rr_all = np.concatenate(rr_all); dd_all = np.concatenate(dd_all)

res = {"map": os.path.abspath(a.map), "label": a.label, "pix_arcmin": pixdeg * 60,
       "beam_arcmin": a.beam_arcmin, "beam_pix": beam_pix, "hp_fwhm_arcmin":
       a.hp_factor * a.beam_arcmin, "weight": a.weight, "interp": a.interp,
       "n_good": int(good.sum()), "catalogue": CAT, "tests": {}}
for name, m in maps.items():
    s = sample(m, ra, dec); r = sample(m, rr_all, dd_all)
    s = s[np.isfinite(s)]; r = r[np.isfinite(r)]
    thr = np.median(r)
    nb = int(np.sum(s > thr)); pb = float(np.mean(r > thr))
    d = {"n_src": int(len(s)), "n_rand": int(len(r)),
         "median_src": float(np.median(s)), "median_rand": float(thr),
         "p_mannwhitney_greater": float(mannwhitneyu(s, r, alternative="greater").pvalue),
         "p_mannwhitney_two_sided": float(mannwhitneyu(s, r).pvalue),
         "p_ks": float(ks_2samp(s, r).pvalue),
         "n_bright": nb, "n_faint": int(len(s) - nb),
         "exp_bright": float(len(s) * pb),
         "p_binom": float(binomtest(nb, len(s), pb).pvalue)}
    if name == "total":
        d["median_ratio"] = float(np.median(s) / thr)
    res["tests"][name] = d
    np.savez(f"{a.outdir}/{a.label}_{a.weight}_{a.interp}_{name}.npz", src=s, rand=r)

if a.compact_snr:
    # compact radio peaks: local maxima of the residual (map - diffuse) above
    # SNR x local rms (MAD of the residual in boxes of rms-box-arcmin)
    from scipy.ndimage import maximum_filter, zoom
    resid = img - maps["diffuse"]
    bpix = int(round(a.rms_box_arcmin / 60.0 / pixdeg))
    ny, nx = resid.shape; gy, gx = ny // bpix, nx // bpix
    blk = resid[: gy * bpix, : gx * bpix].reshape(gy, bpix, gx, bpix).transpose(0, 2, 1, 3).reshape(gy, gx, -1)
    rmsg = 1.4826 * np.nanmedian(np.abs(blk - np.nanmedian(blk, axis=2)[..., None]), axis=2)
    rms = zoom(rmsg, (ny / gy, nx / gx), order=1)[:ny, :nx]
    peak = (resid == maximum_filter(np.nan_to_num(resid, nan=-np.inf), size=max(3, int(beam_pix) | 1))) \
        & (resid > a.compact_snr * rms)
    py, px = np.where(peak)
    pr, pd = w.pixel_to_world_values(px, py)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    pk = SkyCoord(np.asarray(pr) * u.deg, np.asarray(pd) * u.deg)

    def near(rr, dd):
        _, sep, _ = SkyCoord(rr * u.deg, dd * u.deg).match_to_catalog_sky(pk)
        return sep.arcsec

    ds, dr = near(ra, dec), near(rr_all, dd_all)
    n_m = int(np.sum(ds < a.match_arcsec)); p_r = float(np.mean(dr < a.match_arcsec))
    from scipy.stats import binom
    res["compact"] = {"snr": a.compact_snr, "match_arcsec": a.match_arcsec,
                      "median_window_arcmin": a.median_arcmin, "n_peaks_in_map": int(len(px)),
                      "median_rms_at_sources_Jy": float(np.nanmedian(sample(rms, ra, dec))),
                      "n_src": int(len(ra)), "n_matched": n_m, "frac_rand_matched": p_r,
                      "n_expected_chance": float(len(ra) * p_r),
                      "p_binom_ge": float(binom.sf(n_m - 1, len(ra), p_r)),
                      "sep_arcsec_matched": sorted(float(x) for x in ds[ds < a.match_arcsec])}
    np.savez(f"{a.outdir}/{a.label}_{a.weight}_{a.interp}_compact.npz", sep_src=ds, sep_rand=dr,
             peak_ra=np.asarray(pr), peak_dec=np.asarray(pd), peak_jy=img[py, px],
             peak_snr=(resid / rms)[py, px])

tag = f"{a.label}_{a.weight}_{a.interp}"
with open(f"{a.outdir}/{tag}.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))

#!/usr/bin/env python3
"""
Injection-recovery completeness test for the Cen A giant-lobe catalogue
(re-analysis of 2026-10-08).  Usage:  inject_recover.py OBSID NRUNS NPERRUN SEED

For one field, each run adds NPERRUN simulated point sources to the four
band images that wavdetect was run on (cenA/sources/<obsid>/<obsid>_<band>_thresh.img),
re-runs wavdetect with the catalogue's exact parameters and the same exposure
and PSF maps, applies the catalogue's merge cuts, and records for every injected
source: true flux, position, whether it is recovered, and aperture photometry
(for the 'good' quality cut and a measured flux).

Simulated source (soft-band flux S, native scale, absorbed 0.5-2 keV):
  expected counts follow the selection-function conversion exactly:
    c_S(0.5-2 keV) = S * E_soft / K_S,   c_B(0.5-7 keV) = S * E_broad / K_B,
    c_H = c_B - c_S,  with E the band exposure map at the position;
  c_S is split between the CIAO soft (0.5-1.2) and medium (1.2-2) bands in the
  ratio measured from the good non-stellar sources of the catalogue.
  Counts are Poisson; photon positions are drawn from a circular Gaussian whose
  90%-encircled-energy radius equals the band psfmap value at the position
  (R90 = 2.146 sigma).  This approximates the off-axis Chandra PSF (which is
  elongated); stated as a limitation.
Positions: uniform over the field's exposed area, at least 25" from every
  original detection and from each other, so that recovery is not confused.
Fluxes: log-uniform between 10^-15.6 and 10^-13.2 erg cm^-2 s^-1 (native scale).

Recovered = matched, within max(2", 0.5*PSF_SIZE), by a detection in any band
with NET_COUNTS >= 5 and SRC_SIGNIFICANCE >= 3.3 (the catalogue's merge cuts).
Aperture photometry (python, mimicking srcflux): source circle of radius equal
to the broad R90 at the position, background annulus 2-5 x R90 on the injected
image; 'good' if broad NET >= 5 and NET >= 3*sqrt(C + B) (the selection-function
form of the srcflux significance cut); measured soft flux
S_meas = NET_S * K_S / (E_soft * 0.9).
"""
import json
import os
import subprocess
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

OBS = int(sys.argv[1]); NRUN = int(sys.argv[2]); NPER = int(sys.argv[3]); SEED = int(sys.argv[4])
RE = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
OUT = f"/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/injection/{OBS}"
os.makedirs(OUT, exist_ok=True)
SRC = f"{RE}/sources/{OBS}"
BANDS = ["soft", "medium", "hard", "broad"]
K_S, K_B = 1.5410e-09, 1.3285e-09          # as in reanalysis work/selection.py
PIX = 0.492
rng = np.random.default_rng(SEED)

img = {b: fits.getdata(f"{SRC}/{OBS}_{b}_thresh.img").astype(np.int32) for b in BANDS}
hdr = {b: fits.getheader(f"{SRC}/{OBS}_{b}_thresh.img") for b in BANDS}
exp = {b: np.nan_to_num(fits.getdata(f"{SRC}/{OBS}_{b}_thresh.expmap").astype(float)) for b in BANDS}
psf = {b: np.nan_to_num(fits.getdata(f"{SRC}/{OBS}_{b}_thresh.psfmap").astype(float)) for b in BANDS}   # arcsec
ny, nx = img["broad"].shape
ltv1, ltv2 = hdr["broad"]["LTV1"], hdr["broad"]["LTV2"]      # sky = image_pixel(1-based) - LTV

# soft:medium split of the 0.5-2 keV counts, from the catalogue's good non-stellar sources
cat = Table.read(f"{RE}/catalog/cenA_catalog_paper.fits")
q = np.array([str(x).strip() for x in cat["QUALITY"]]); g = (q == "good") & ~np.asarray(cat["GAIA_MATCH"], bool)
ns, nm = np.asarray(cat["NET_soft"], float)[g], np.asarray(cat["NET_medium"], float)[g]
F_SOFT = float(np.clip(ns, 0, None).sum() / (np.clip(ns, 0, None).sum() + np.clip(nm, 0, None).sum()))

# exclusion: every original detection (any band), in image pixel coords
excl = []
for b in BANDS:
    t = Table.read(f"{SRC}/{OBS}_{b}_src.fits")
    excl += list(zip(np.asarray(t["X"]) + ltv1, np.asarray(t["Y"]) + ltv2))
excl = np.array(excl)
yy, xx = np.where(exp["broad"] > 0)


def draw_positions(n):
    pts = []
    while len(pts) < n:
        k = rng.integers(len(xx)); x, y = xx[k] + 1.0 + rng.random() - 0.5, yy[k] + 1.0 + rng.random() - 0.5
        d_ex = np.hypot(excl[:, 0] - x, excl[:, 1] - y).min() * PIX
        d_pt = min([np.hypot(px - x, py - y) * PIX for px, py in pts], default=1e9)
        if d_ex > 25 and d_pt > 25:
            pts.append((x, y))
    return np.array(pts)


PF = f"{OUT}/pfiles"; os.makedirs(PF, exist_ok=True)
TMPD = f"{OUT}/tmp"; os.makedirs(TMPD, exist_ok=True)   # wavdetect temp files are named after the input


def ciao(cmd):
    # private PFILES: parallel CIAO runs must not share parameter files
    full = ("source ~/miniconda3/etc/profile.d/conda.sh && conda activate ciao-4.18 && "
            "source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null 2>&1 && "
            f'export PFILES="{PF};$ASCDS_INSTALL/param" && export ASCDS_WORK_PATH="{TMPD}" && ' + cmd)
    import time
    for attempt in range(4):          # retry: concurrent CIAO start-up can race
        r = subprocess.run(["bash", "-c", full], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode == 0:
            return
        time.sleep(20 + 10*attempt)
    raise RuntimeError(f"CIAO command failed 4 times: {cmd[:120]} :: {r.stderr.decode()[-500:]}")


rows = []
for run in range(NRUN):
    pos = draw_positions(NPER)
    S = 10 ** rng.uniform(-15.6, -13.2, NPER)
    new = {b: img[b].copy() for b in BANDS}
    inj = []
    for (x, y), s in zip(pos, S):
        ix, iy = int(round(x)) - 1, int(round(y)) - 1
        cS = s * exp["soft"][iy, ix] / K_S
        cB = s * exp["broad"][iy, ix] / K_B
        lam = {"soft": F_SOFT * cS, "medium": (1 - F_SOFT) * cS, "hard": max(cB - cS, 0.0)}
        nph = {}
        for b in ("soft", "medium", "hard"):
            n = rng.poisson(lam[b]); nph[b] = n
            sig = max(psf[b][iy, ix], 0.5) / 2.146 / PIX            # px
            px = x + rng.normal(0, sig, n); py = y + rng.normal(0, sig, n)
            jx = np.round(px).astype(int) - 1; jy = np.round(py).astype(int) - 1
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            jx, jy = jx[ok], jy[ok]
            ok2 = exp[b][jy, jx] > 0                                  # thresh images are masked where unexposed
            np.add.at(new[b], (jy[ok2], jx[ok2]), 1)
            ok3 = exp["broad"][jy, jx] > 0
            np.add.at(new["broad"], (jy[ok3], jx[ok3]), 1)
        inj.append(dict(run=run, x=x, y=y, S=s, cS=cS, cB=cB, n_soft=nph["soft"], n_med=nph["medium"],
                        n_hard=nph["hard"]))
    det = []
    for b in BANDS:
        fi = f"{OUT}/{OBS}_r{run}_{b}.img"
        fits.writeto(fi, new[b], hdr[b], overwrite=True)
        o = f"{OUT}/{OBS}_r{run}_{b}"
        ciao(f"punlearn wavdetect; wavdetect infile={fi} expfile={SRC}/{OBS}_{b}_thresh.expmap "
             f"psffile={SRC}/{OBS}_{b}_thresh.psfmap outfile={o}_src.fits scellfile={o}_scell.fits "
             f"imagefile={o}_recon.fits defnbkgfile={o}_nbkg.fits regfile={o}.reg "
             f'scales="1.0 2.0 4.0 8.0 16.0" sigthresh=1e-6 clobber=yes')
        t = Table.read(f"{o}_src.fits")
        for r in t:
            det.append((r["X"] + ltv1, r["Y"] + ltv2, r["NET_COUNTS"], r["SRC_SIGNIFICANCE"], r["PSF_SIZE"], b))
        for suf in ("_scell.fits", "_recon.fits", ".reg"):
            if os.path.exists(o + suf):
                os.remove(o + suf)
        if b != "broad" and b != "soft":
            os.remove(fi)
    D = np.array([(d[0], d[1], d[2], d[3], d[4]) for d in det]) if det else np.zeros((0, 5))
    # aperture photometry on the injected images
    bimg, simg = new["broad"].astype(float), (new["soft"] + new["medium"]).astype(float)
    nbkg_b = fits.getdata(f"{OUT}/{OBS}_r{run}_broad_nbkg.fits").astype(float)
    for d in inj:
        x, y = d["x"], d["y"]; ix, iy = int(round(x)) - 1, int(round(y)) - 1
        dd = np.hypot(D[:, 0] - x, D[:, 1] - y) * PIX if len(D) else np.array([])
        win = np.maximum(2.0, 0.5 * D[:, 4] * PIX) if len(D) else np.array([])
        hit = (dd < win) & (D[:, 2] >= 5) & (D[:, 3] >= 3.3) if len(D) else np.array([], bool)
        d["recovered"] = bool(hit.any())
        d["n_det_any"] = int((dd < win).sum()) if len(D) else 0
        r90 = max(psf["broad"][iy, ix], 1.0) / PIX
        y0, y1 = max(0, iy - int(5 * r90) - 2), min(ny, iy + int(5 * r90) + 3)
        x0, x1 = max(0, ix - int(5 * r90) - 2), min(nx, ix + int(5 * r90) + 3)
        YY, XX = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(XX + 1 - x, YY + 1 - y)
        eb = exp["broad"][y0:y1, x0:x1] > 0
        ap = (rr <= r90) & eb; an = (rr > 2 * r90) & (rr <= 5 * r90) & eb
        Cb = bimg[y0:y1, x0:x1][ap].sum(); Cs = simg[y0:y1, x0:x1][ap].sum()
        Bb = bimg[y0:y1, x0:x1][an].mean() * ap.sum() if an.sum() else 0.0
        Bs = simg[y0:y1, x0:x1][an].mean() * ap.sum() if an.sum() else 0.0
        netb, nets = Cb - Bb, Cs - Bs
        d["NETb"], d["NETs"], d["Bap_b"] = float(netb), float(nets), float(Bb)
        d["Bap_b_nbkg"] = float(nbkg_b[y0:y1, x0:x1][ap].sum())
        d["good"] = bool(netb >= 5 and netb >= 3 * np.sqrt(max(Cb + Bb, 0)))
        es = exp["soft"][iy, ix]
        d["S_meas"] = float(nets * K_S / (es * 0.9)) if es > 0 else np.nan
        d["Esoft"], d["Ebroad"], d["R90b_arcsec"] = float(es), float(exp["broad"][iy, ix]), float(r90 * PIX)
        rows.append(d)
    for b in ("broad", "soft"):
        if os.path.exists(f"{OUT}/{OBS}_r{run}_{b}.img"):
            os.remove(f"{OUT}/{OBS}_r{run}_{b}.img")
    for b in BANDS:
        for suf in ("_nbkg.fits",):
            if os.path.exists(f"{OUT}/{OBS}_r{run}_{b}{suf}"):
                os.remove(f"{OUT}/{OBS}_r{run}_{b}{suf}")
    print(f"{OBS} run {run}: recovered {sum(r['recovered'] for r in rows if r['run']==run)}/{NPER}", flush=True)
    Table(rows=[list(r.values()) for r in rows], names=list(rows[0].keys())).write(
        f"{OUT}/injections_{OBS}.fits", overwrite=True)
json.dump({"obsid": OBS, "F_SOFT": F_SOFT, "nrun": NRUN, "nper": NPER, "seed": SEED}, open(f"{OUT}/meta.json", "w"))
print("done", OBS)

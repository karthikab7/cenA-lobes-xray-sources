#!/usr/bin/env python3
"""Spurious-detection rate.  Usage: spurious_rate.py OBSID NREAL SEED

Background-only images are Poisson realisations of the normalised background maps
that wavdetect itself produced for the catalogue (cenA/sources/<obsid>/<obsid>_<band>_nbkg.fits;
soft, medium and hard drawn independently, broad = their sum), masked where the
band exposure map is zero, exactly like the *_thresh.img detection images.  The
catalogue's wavdetect run (same parameters, exposure and PSF maps) is repeated on
each realisation; detections are merged across bands with the catalogue's window
max(2", PSF_SIZE/2) and cut at NET_COUNTS >= 5 and SRC_SIGNIFICANCE >= 3.3.  Each
surviving 'source' is spurious by construction; it is also given the aperture
photometry of inject_recover.py to see whether it would enter the good sample.
"""
import os
import subprocess
import sys
import time

import numpy as np
from astropy.io import fits
from astropy.table import Table

OBS, NREAL, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
RE = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA"
SRC = f"{RE}/sources/{OBS}"
OUT = f"/home/hashirama/research/paper1_cenA/followup_tests_2026-10-09/spurious/{OBS}"
PF, TMPD = f"{OUT}/pfiles", f"{OUT}/tmp"
for d in (OUT, PF, TMPD):
    os.makedirs(d, exist_ok=True)
BANDS = ["soft", "medium", "hard", "broad"]
PIX = 0.492
rng = np.random.default_rng(SEED)
hdr = {b: fits.getheader(f"{SRC}/{OBS}_{b}_thresh.img") for b in BANDS}
exp = {b: np.nan_to_num(fits.getdata(f"{SRC}/{OBS}_{b}_thresh.expmap").astype(float)) for b in BANDS}
nbk = {b: np.clip(np.nan_to_num(fits.getdata(f"{SRC}/{OBS}_{b}_nbkg.fits").astype(float)), 0, None) for b in BANDS}
psf = np.nan_to_num(fits.getdata(f"{SRC}/{OBS}_broad_thresh.psfmap").astype(float))
ltv1, ltv2 = hdr["broad"]["LTV1"], hdr["broad"]["LTV2"]


def ciao(cmd):
    full = ("source ~/miniconda3/etc/profile.d/conda.sh && conda activate ciao-4.18 && "
            "source ~/miniconda3/envs/ciao-4.18/bin/ciao.sh >/dev/null 2>&1 && "
            f'export PFILES="{PF};$ASCDS_INSTALL/param" && export ASCDS_WORK_PATH="{TMPD}" && ' + cmd)
    for attempt in range(4):
        r = subprocess.run(["bash", "-c", full], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode == 0:
            return
        time.sleep(20 + 10 * attempt)
    raise RuntimeError(r.stderr.decode()[-500:])


rows = []
for k in range(NREAL):
    im = {b: (rng.poisson(nbk[b]) * (exp[b] > 0)).astype(np.int32) for b in ("soft", "medium", "hard")}
    im["broad"] = ((im["soft"] + im["medium"] + im["hard"]) * (exp["broad"] > 0)).astype(np.int32)
    det = []
    for b in BANDS:
        fi = f"{OUT}/{OBS}_bg{k}_{b}.img"; o = f"{OUT}/{OBS}_bg{k}_{b}"
        fits.writeto(fi, im[b], hdr[b], overwrite=True)
        ciao(f"punlearn wavdetect; wavdetect infile={fi} expfile={SRC}/{OBS}_{b}_thresh.expmap "
             f"psffile={SRC}/{OBS}_{b}_thresh.psfmap outfile={o}_src.fits scellfile={o}_scell.fits "
             f"imagefile={o}_recon.fits defnbkgfile={o}_nbkg.fits regfile={o}.reg "
             f'scales="1.0 2.0 4.0 8.0 16.0" sigthresh=1e-6 clobber=yes')
        t = Table.read(f"{o}_src.fits")
        for r in t:
            det.append((float(r["X"]) + ltv1, float(r["Y"]) + ltv2, float(r["NET_COUNTS"]),
                        float(r["SRC_SIGNIFICANCE"]), float(r["PSF_SIZE"]), b))
        for suf in ("_scell.fits", "_recon.fits", ".reg", "_nbkg.fits", ".img"):
            p = o + suf if suf != ".img" else fi
            if os.path.exists(p):
                os.remove(p)
    n_raw = len(det)
    cut = [d for d in det if d[2] >= 5 and d[3] >= 3.3]
    cut.sort(key=lambda d: -d[2])
    keep = []
    for d in cut:                                            # catalogue merge rule
        if all(np.hypot(d[0] - e[0], d[1] - e[1]) * PIX >= max(2.0, 0.5 * max(d[4], e[4]) * PIX) for e in keep):
            keep.append(d)
    b_img = im["broad"].astype(float); ny, nx = b_img.shape
    for d in keep:
        x, y = d[0], d[1]; ix, iy = int(round(x)) - 1, int(round(y)) - 1
        r90 = max(psf[iy, ix], 1.0) / PIX
        y0, y1 = max(0, iy - int(5 * r90) - 2), min(ny, iy + int(5 * r90) + 3)
        x0, x1 = max(0, ix - int(5 * r90) - 2), min(nx, ix + int(5 * r90) + 3)
        YY, XX = np.mgrid[y0:y1, x0:x1]; rr = np.hypot(XX + 1 - x, YY + 1 - y)
        eb = exp["broad"][y0:y1, x0:x1] > 0
        ap = (rr <= r90) & eb; an = (rr > 2 * r90) & (rr <= 5 * r90) & eb
        C = b_img[y0:y1, x0:x1][ap].sum(); B = b_img[y0:y1, x0:x1][an].mean() * ap.sum() if an.sum() else 0.0
        net = C - B
        good = bool(net >= 5 and net >= 3 * np.sqrt(max(C + B, 0)))
        rows.append((OBS, k, x, y, d[2], d[3], d[5], float(net), good))
    print(f"{OBS} realisation {k}: raw {n_raw}, after cuts+merge {len(keep)}, "
          f"'good' {sum(r[-1] for r in rows if r[1] == k)}", flush=True)
names = ("obsid", "real", "x", "y", "NET_wav", "SIG_wav", "band", "NETb_ap", "good")
(Table(rows=rows, names=names) if rows else Table(names=names, dtype=("i4", "i4", "f8", "f8", "f8", "f8", "U6", "f8", "?"))).write(
    f"{OUT}/spurious_{OBS}.fits", overwrite=True)
print("done", OBS)

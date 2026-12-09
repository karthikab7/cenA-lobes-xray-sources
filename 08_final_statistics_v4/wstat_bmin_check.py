"""W-statistic validation (11-07). XSPEC warns that W-stat can be biased when background bins
contain zero counts (XSPEC manual, 'W statistic'); here 79-92% of background channels in
0.5-7 keV are empty. Refit the adopted power-law baseline of reanalysis fit_spectra_cenA.py
(same NH rule, same ARF override, same energy range, cstat with background = W-stat) after
regrouping each spectrum so every group has >=1 BACKGROUND count (and >=1 source count),
and compare with the adopted fits in reanalysis cenA/xspec/spectral_fits.csv.
Spectra are copies in ../wstat_check/spectra (originals untouched)."""
import os, csv
import numpy as np
from astropy.io import fits
import xspec
SPEC = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-07/wstat_check/spectra"
ADOPT = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/xspec/spectral_fits.csv"
NH_GAL, EMIN, EMAX, CH0, CH1 = 0.0836, 0.5, 7.0, 35, 480
xspec.Xset.allowPrompting = False; xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"; xspec.Fit.query = "yes"; xspec.Xset.abund = "wilm"
os.chdir(SPEC)
adopt = {r["srcid"]: r for r in csv.DictReader(open(ADOPT))}

def regroup(sid):
    s = fits.open(f"src{sid}.pi"); b = fits.open(f"src{sid}_bkg.pi")
    ch = s[1].data["CHANNEL"]; sc = s[1].data["COUNTS"]; bc = b[1].data["COUNTS"]
    grp = np.ones(len(ch), np.int16); accs = accb = 0; start = True
    for i, c in enumerate(ch):
        if c < CH0 or c > CH1: grp[i] = 1; continue
        grp[i] = 1 if start else -1
        accs += sc[i]; accb += bc[i]; start = False
        if accs >= 1 and accb >= 1: accs = accb = 0; start = True
    # merge an incomplete last group into the previous one
    cols = [cc for cc in s[1].columns if cc.name not in ("GROUPING", "QUALITY")]
    cols += [fits.Column(name="GROUPING", format="I", array=grp),
             fits.Column(name="QUALITY", format="I", array=np.zeros(len(ch), np.int16))]
    h = fits.BinTableHDU.from_columns(cols, header=s[1].header)
    fits.HDUList([s[0], h]).writeto(f"src{sid}_bmin1.pi", overwrite=True)
    sel = (ch >= CH0) & (ch <= CH1)
    return int((grp[sel] == 1).sum())

out = []
print(" B  ngrp  Gamma_adopted          Gamma_bmin1            NH_adopt  NH_bmin1   C/dof")
for k in range(1, 10):
    sid = f"{k:02d}"; ng = regroup(sid); a = adopt[sid]
    xspec.AllData.clear(); xspec.AllModels.clear()
    s = xspec.Spectrum(f"src{sid}_bmin1.pi"); s.response.arf = f"src{sid}.corr.arf"
    s.ignore(f"**-{EMIN} {EMAX}-**")
    m = xspec.Model("tbabs*powerlaw"); m.TBabs.nH = NH_GAL; m.TBabs.nH.frozen = True
    m.powerlaw.PhoIndex = 1.8; m.powerlaw.norm = 1e-5
    xspec.Fit.perform()
    nh = np.nan
    if float(a["net_cts"]) >= 200:
        m.TBabs.nH.frozen = False; xspec.Fit.perform(); nh = m.TBabs.nH.values[0]
    xspec.Fit.error("2.706 2"); p = m.powerlaw.PhoIndex
    g, glo, ghi = p.values[0], p.error[0], p.error[1]
    ga, gal, gah = float(a["gamma"]), float(a["gamma_lo"]), float(a["gamma_hi"])
    out.append((k, ng, ga, g, glo, ghi))
    print(f"B{k} {ng:4d}  {ga:5.2f} (+{gah-ga:.2f}/-{ga-gal:.2f})   {g:5.2f} (+{ghi-g:.2f}/-{g-glo:.2f})"
          f"   {float(a['nh_free']):7.3f}  {nh:7.3f}   {xspec.Fit.statistic:.1f}/{xspec.Fit.dof}")
ga = np.array([o[2] for o in out]); gb = np.array([o[3] for o in out])
agn = [3, 4, 5, 6, 7, 8]   # B4-B9
print(f"median Gamma B4-B9: adopted {np.median(ga[agn]):.2f}, bmin1 {np.median(gb[agn]):.2f};"
      f" excluding B5: {np.median(ga[[3,5,6,7,8]]):.2f} vs {np.median(gb[[3,5,6,7,8]]):.2f}")
print(f"max |dGamma| / (90% half-width), B3-B9: "
      f"{max(abs(o[3]-o[2])/(0.5*(o[5]-o[4])) for o in out[2:]):.2f}")

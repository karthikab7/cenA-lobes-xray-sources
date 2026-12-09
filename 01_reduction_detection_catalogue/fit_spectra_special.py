#!/usr/bin/env python3
"""
Refit the three special bright sources with physically-appropriate models,
complementing the uniform tbabs*powerlaw baseline in fit_spectra_cenA.py:

  * src05 (hardest, HR=+0.9): tbabs*powerlaw with N_H FREE -> intrinsic column.
  * src01, src02 (soft, bright Gaia stars): tbabs*apec (thermal) -> kT;
    compare C-stat against the power-law baseline.

Run after: extract_spectra_cenA.sh.  Environment: henv (PyXSPEC).
Prints results; does not overwrite the baseline table.
"""
import os
import numpy as np
import sys
import xspec

# 2026-10-08: IDs from the regenerated bright_sources.txt, e.g. "05" "01,02"
HARD_ID = sys.argv[1]
STAR_IDS = sys.argv[2].split(",")

SPEC = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/spectra")
NH_GAL = 0.0836
EMIN, EMAX = 0.5, 7.0
xspec.Xset.allowPrompting = False
xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"
xspec.Fit.query = "yes"
xspec.Xset.abund = "wilm"
# 2026-10-08: the henv HEASoft build has no AtomDB tables, so apec returned zero
# flux ("no variable parameters"); point XSPEC at the AtomDB 3.0.9 shipped with CIAO.
xspec.Xset.addModelString("APECROOT", os.path.expanduser(
    "~/miniconda3/envs/ciao-4.18/spectral/modelData/apec_v3.0.9"))
os.chdir(SPEC)

def load(sid):
    xspec.AllData.clear(); xspec.AllModels.clear()
    s = xspec.Spectrum(f"src{sid}_grp.pi")
    s.response.arf = f"src{sid}.corr.arf"
    s.ignore(f"**-{EMIN} {EMAX}-**")
    xspec.AllData.ignore("bad")
    return s

print("Special-case refits (C-statistic, abund wilm)\n")

# src05: hard source. Fix Gamma=1.8 (canonical AGN) and let N_H absorb the
# hardness -> the implied intrinsic column (avoids the flat-PL/N_H degeneracy).
load(HARD_ID)
m = xspec.Model("tbabs*powerlaw")
m.TBabs.nH = "0.5,,0.0836,0.0836,100,100"   # free; floor at Galactic, ceiling 100
m.powerlaw.PhoIndex = 1.8; m.powerlaw.PhoIndex.frozen = True
m.powerlaw.norm = 1e-5
xspec.Fit.nIterations = 100
xspec.Fit.perform()
xspec.Fit.error("2.706 1"); nh, nhl, nhh = m.TBabs.nH.values[0], *m.TBabs.nH.error[:2]
print(f"src{HARD_ID} tbabs*po (Gamma=1.8 fixed, NH free): "
      f"NH={nh:.2f} (+{nhh-nh:.2f}/-{nh-nhl:.2f}) e22 cm^-2, "
      f"Cstat/dof={xspec.Fit.statistic:.1f}/{xspec.Fit.dof}")
print("  -> implied intrinsic column for a canonical AGN seen this hard")
print("  (baseline frozen-NH fit gave a flat Gamma=0.44, Cstat/dof=125/112)\n")

# Foreground stars (src01, src02 here; the IDs follow bright_sources.txt):
# absorbed optically thin plasma. N_H bounded to [0, Galactic] (the stars lie
# at ~145 pc, in front of most of the column). Abundance fixed at 0.3 Zsun
# (typical of active coronae), then free; blackbody kept only for comparison.
for sid in STAR_IDS:
    for label, expr, zval in [("apec Z=0.3", "apec", 0.3), ("apec Z free", "apec", None),
                              ("bbodyrad", "bbodyrad", None)]:
        load(sid)
        m = xspec.Model(f"tbabs*{expr}")
        m.TBabs.nH.values = [0.01, 0.001, 0.0, 0.0, NH_GAL, NH_GAL]
        if expr == "apec":
            m.apec.kT.values = [0.5, 0.01, 0.08, 0.08, 10, 10]
            m.apec.Abundanc = 0.3 if zval is not None else 0.3
            m.apec.Abundanc.frozen = zval is not None
            if zval is None:
                m.apec.Abundanc.values = [0.3, 0.01, 0.0, 0.0, 5, 5]
        else:
            m.bbodyrad.kT = 0.2
        xspec.Fit.renorm(); xspec.Fit.nIterations = 500
        xspec.Fit.perform(); xspec.Fit.perform()
        c, d = xspec.Fit.statistic, xspec.Fit.dof
        kpar = 2   # tbabs*apec / tbabs*bbodyrad: 1 nH, 2 kT (apec: 3 Abund, 4 z, 5 norm)
        xspec.Fit.error(f"maximum 50 2.706 {kpar}")
        p = xspec.AllModels(1)(kpar)
        extra = ""
        if expr == "apec" and zval is None:
            xspec.Fit.error("maximum 50 2.706 3")
            z = xspec.AllModels(1)(3)
            extra = f" Z={z.values[0]:.2f} [{z.error[0]:.2f},{z.error[1]:.2f}]"
        xspec.AllModels.calcFlux("0.5 7.0"); fabs = xspec.AllData(1).flux[0]
        extra += f" Fabs(0.5-7)={fabs:.3e}"
        print(f"src{sid} tbabs*{label}: kT={p.values[0]:.3f} [{p.error[0]:.3f},{p.error[1]:.3f}] keV"
              f"{extra} NH={m.TBabs.nH.values[0]:.4f}e22  Cstat/dof={c:.1f}/{d}")

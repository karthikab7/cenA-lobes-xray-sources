#!/usr/bin/env python3
"""Companion to fit_stars_apec.py: C-statistic of tbabs*apec for B1/B2 with the
abundance FIXED at 0.3 and 1.0 Zsun, and of tbabs*bbodyrad, on the same data,
so the zero-abundance preference of the free fit can be judged. henv env."""
import os
import xspec
SPEC = os.path.expanduser("~/research/cenA/spectra")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apec_zcheck.txt")
xspec.Xset.allowPrompting = False; xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"; xspec.Fit.query = "yes"; xspec.Xset.abund = "wilm"
xspec.Fit.nIterations = 500
xspec.Xset.addModelString("APECROOT", os.path.expanduser(
    "~/miniconda3/envs/ciao-4.18/spectral/modelData/apec_v3.0.9"))
os.chdir(SPEC)
NH_GAL = 0.0836
lines = []
for sid, name in [("01", "B1"), ("02", "B2")]:
    for label, expr in [("apec Z=0.3", "apec"), ("apec Z=1.0", "apec"), ("bbodyrad", "bbodyrad")]:
        xspec.AllData.clear(); xspec.AllModels.clear()
        s = xspec.Spectrum(f"src{sid}_grp.pi"); s.response.arf = f"src{sid}.corr.arf"
        s.ignore("**-0.5 7.0-**"); xspec.AllData.ignore("bad")
        m = xspec.Model(f"tbabs*{expr}")
        m.TBabs.nH.values = [0.01, 0.001, 0.0, 0.0, NH_GAL, NH_GAL]
        if expr == "apec":
            m.apec.kT.values = [0.3, 0.01, 0.08, 0.08, 10, 10]
            m.apec.Abundanc = 0.3 if "0.3" in label else 1.0
            m.apec.Abundanc.frozen = True
        else:
            m.bbodyrad.kT = 0.2
        xspec.Fit.renorm(); xspec.Fit.perform(); xspec.Fit.perform()
        kT = m.apec.kT.values[0] if expr == "apec" else m.bbodyrad.kT.values[0]
        lines.append(f"{name} tbabs*{label}: C/dof={xspec.Fit.statistic:.1f}/{xspec.Fit.dof}  kT={kT:.3f}  NH={m.TBabs.nH.values[0]:.4f}e22")
open(OUT, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

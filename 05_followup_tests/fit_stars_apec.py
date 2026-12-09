#!/usr/bin/env python3
"""
Thermal-plasma fits to the two soft foreground stars B1 (src01) and B2 (src02).

The baseline (scripts/fit_spectra_special.py) reported that a single apec "did
not converge"; that run froze the abundance and started apec from the default
norm. Here: tbabs*apec with the abundance free, N_H bounded to [0, Galactic]
(a star at ~145 pc lies in front of nearly all of the Galactic column), and a
two-temperature tbabs*(apec+apec) with tied abundance. Same spectra, ARFs,
energy range, C-statistic and abundance table as the baseline.

Run in the henv (PyXSPEC) environment.  Writes apec_fits.txt next to this file.
"""
import os
import xspec

SPEC = os.path.expanduser("~/research/cenA/spectra")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apec_fits.txt")
NH_GAL = 0.0836
xspec.Xset.allowPrompting = False
xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"
xspec.Fit.query = "yes"
xspec.Xset.abund = "wilm"
xspec.Fit.nIterations = 500
# The HEASoft build in henv lacks the AtomDB files (apec returns zero flux, hence
# the earlier "no variable parameters" failure); use the AtomDB 3.0.9 tables
# shipped with CIAO 4.18.
xspec.Xset.addModelString("APECROOT", os.path.expanduser(
    "~/miniconda3/envs/ciao-4.18/spectral/modelData/apec_v3.0.9"))
os.chdir(SPEC)


def load(sid):
    xspec.AllData.clear(); xspec.AllModels.clear()
    s = xspec.Spectrum(f"src{sid}_grp.pi")
    s.response.arf = f"src{sid}.corr.arf"
    s.ignore("**-0.5 7.0-**")
    xspec.AllData.ignore("bad")
    return s


def err(par):
    xspec.Fit.error(f"maximum 50 2.706 {par}")
    p = xspec.AllModels(1)(par)
    return p.values[0], p.error[0], p.error[1], p.error[2]


lines = []
for sid, name in [("01", "B1"), ("02", "B2")]:
    # --- 1T
    s = load(sid)
    m = xspec.Model("tbabs*apec")
    m.TBabs.nH.values = [0.01, 0.001, 0.0, 0.0, NH_GAL, NH_GAL]
    m.apec.kT.values = [0.5, 0.01, 0.08, 0.08, 10, 10]
    m.apec.Abundanc.values = [0.3, 0.01, 0.0, 0.0, 5, 5]
    m.apec.Abundanc.frozen = False
    xspec.Fit.renorm(); xspec.Fit.perform(); xspec.Fit.perform()
    c1, d1 = xspec.Fit.statistic, xspec.Fit.dof
    kT = err(3); Z = err(4); nh = err(1)
    lines.append(f"{name} 1T tbabs*apec: C/dof={c1:.1f}/{d1}  "
                 f"kT={kT[0]:.3f} [{kT[1]:.3f},{kT[2]:.3f}] keV  "
                 f"Z={Z[0]:.3f} [{Z[1]:.3f},{Z[2]:.3f}] Zsun  "
                 f"NH={nh[0]:.4f} [{nh[1]:.4f},{nh[2]:.4f}]e22  errflags={kT[3]},{Z[3]}")
    # --- 2T, tied abundance
    s = load(sid)
    m = xspec.Model("tbabs*(apec+apec)")
    m.TBabs.nH.values = [0.01, 0.001, 0.0, 0.0, NH_GAL, NH_GAL]
    m.apec.kT.values = [0.3, 0.01, 0.08, 0.08, 10, 10]
    m.apec.Abundanc.values = [0.3, 0.01, 0.0, 0.0, 5, 5]
    m.apec.Abundanc.frozen = False
    m.apec_3.kT.values = [1.0, 0.01, 0.08, 0.08, 10, 10]
    m.apec_3.Abundanc.link = "p4"
    xspec.Fit.renorm(); xspec.Fit.perform(); xspec.Fit.perform()
    c2, d2 = xspec.Fit.statistic, xspec.Fit.dof
    k1 = err(3); k2 = err(7); Z2 = err(4)
    lines.append(f"{name} 2T tbabs*(apec+apec): C/dof={c2:.1f}/{d2}  "
                 f"kT1={k1[0]:.3f} [{k1[1]:.3f},{k1[2]:.3f}]  "
                 f"kT2={k2[0]:.3f} [{k2[1]:.3f},{k2[2]:.3f}] keV  "
                 f"Z={Z2[0]:.3f} [{Z2[1]:.3f},{Z2[2]:.3f}]  errflags={k1[3]},{k2[3]},{Z2[3]}")
    xspec.AllModels.calcFlux("0.5 7.0")
    lines.append(f"   2T absorbed 0.5-7 keV flux = {s.flux[0]:.3e} erg/cm2/s")

with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

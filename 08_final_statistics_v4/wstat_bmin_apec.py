"""Same check as wstat_bmin_check.py for the adopted tbabs*apec fits of B1/B2 (Z = 0.3,
N_H in [0, Galactic]; setup copied from reanalysis fit_spectra_special.py), on the
>=1-background-count grouping written by wstat_bmin_check.py."""
import os
import xspec
SPEC = "/home/hashirama/research/paper1_cenA/review_fixes_2026-11-07/wstat_check/spectra"
NH_GAL = 0.0836
xspec.Xset.allowPrompting = False; xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"; xspec.Fit.query = "yes"; xspec.Xset.abund = "wilm"
xspec.Xset.addModelString("APECROOT", os.path.expanduser(
    "~/miniconda3/envs/ciao-4.18/spectral/modelData/apec_v3.0.9"))
os.chdir(SPEC)
for b, sid in (("B1", "01"), ("B2", "02")):
    for fn in (f"src{sid}_grp.pi", f"src{sid}_bmin1.pi"):
        xspec.AllData.clear(); xspec.AllModels.clear()
        s = xspec.Spectrum(fn); s.response.arf = f"src{sid}.corr.arf"
        s.ignore("**-0.5 7.0-**"); xspec.AllData.ignore("bad")
        m = xspec.Model("tbabs*apec")
        m.TBabs.nH.values = [0.01, 0.001, 0.0, 0.0, NH_GAL, NH_GAL]
        m.apec.kT.values = [0.5, 0.01, 0.08, 0.08, 10, 10]
        m.apec.Abundanc = 0.3; m.apec.Abundanc.frozen = True
        xspec.Fit.renorm(); xspec.Fit.nIterations = 500
        xspec.Fit.perform(); xspec.Fit.perform()
        c, d = xspec.Fit.statistic, xspec.Fit.dof
        xspec.Fit.error("maximum 50 2.706 2"); p = m.apec.kT
        xspec.AllModels.calcFlux("0.5 7.0")
        print(f"{b} {fn:16s} kT={p.values[0]:.3f} [{p.error[0]:.3f},{p.error[1]:.3f}]"
              f"  NH={m.TBabs.nH.values[0]:.4f}  Fobs={s.flux[0]:.3e}  C/dof={c:.1f}/{d}")

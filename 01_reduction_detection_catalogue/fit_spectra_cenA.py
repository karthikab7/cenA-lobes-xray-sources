#!/usr/bin/env python3
"""
Fit the bright Cen A point-source spectra (from extract_spectra_cenA.sh) with an
absorbed power law, tbabs*powerlaw, using C-statistic (counts are moderate).

Per source:
  * NH frozen at the Galactic value (8.36e20 cm^-2); PhoIndex + norm free.
  * For sources with >200 net counts, also refit with NH free.
  * Record Gamma (+/- 90% err), NH (if free), unabsorbed 0.5-7 keV flux,
    C-stat/dof.

Run after: extract_spectra_cenA.sh
Output: cenA/xspec/spectral_fits.csv  (+ per-source .xcm model saves)
Environment: henv (PyXSPEC).
"""
import os
import glob
import numpy as np
import xspec

SPEC = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/spectra")
XOUT = os.path.expanduser("/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/xspec")
os.makedirs(XOUT, exist_ok=True)

NH_GAL = 0.0836          # 1e22 cm^-2, Galactic toward Cen A
EMIN, EMAX = 0.5, 7.0
BRIGHT_NHFREE = 200      # net counts above which NH is also thawed

xspec.Xset.allowPrompting = False
xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"
xspec.Fit.query = "yes"
xspec.Xset.abund = "wilm"

# specextract writes RELATIVE BACKFILE/RESPFILE/ANCRFILE keywords; run from the
# spectra directory so XSPEC resolves them (and our corr.arf override) correctly.
os.chdir(SPEC)

# read net counts per source id from the bright list (for the NH-free decision)
netcts = {}
with open(f"{SPEC}/bright_sources.txt") as fh:
    for line in fh:
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        netcts[p[0]] = float(p[5])

rows = []
src_files = sorted(glob.glob(f"{SPEC}/src??_grp.pi"))
print(f"Fitting {len(src_files)} bright-source spectra (tbabs*powerlaw, C-stat)\n")

for grp in src_files:
    sid = os.path.basename(grp)[3:5]
    xspec.AllData.clear(); xspec.AllModels.clear()
    s = xspec.Spectrum(f"src{sid}_grp.pi")          # bkg/rmf/arf auto-load from header
    s.response.arf = f"src{sid}.corr.arf"            # override: PSF-aperture-corrected ARF
    s.ignore(f"**-{EMIN} {EMAX}-**")
    xspec.AllData.ignore("bad")

    m = xspec.Model("tbabs*powerlaw")
    m.TBabs.nH = NH_GAL; m.TBabs.nH.frozen = True
    m.powerlaw.PhoIndex = 1.8
    m.powerlaw.norm = 1e-5
    xspec.Fit.perform()

    def gamma_err():
        xspec.Fit.error("2.706 2")        # 90% on PhoIndex (par 2)
        p = m.powerlaw.PhoIndex
        return p.values[0], p.error[0], p.error[1]

    g, glo, ghi = gamma_err()
    cstat, dof = xspec.Fit.statistic, xspec.Fit.dof

    nh_free = nh_lo = nh_hi = np.nan
    if netcts.get(sid, 0) >= BRIGHT_NHFREE:
        m.TBabs.nH.frozen = False
        xspec.Fit.perform()
        xspec.Fit.error("2.706 1")        # 90% on nH (par 1)
        nh_free = m.TBabs.nH.values[0]
        nh_lo, nh_hi = m.TBabs.nH.error[0], m.TBabs.nH.error[1]
        g, glo, ghi = gamma_err()
        cstat, dof = xspec.Fit.statistic, xspec.Fit.dof

    # unabsorbed 0.5-7 keV flux from the ADOPTED fit (after any N_H thaw;
    # 2026-10-08 fix: previously taken from the frozen-N_H fit). Zero the
    # absorption, calc flux, restore.
    nh_save = m.TBabs.nH.values[0]; was_frozen = m.TBabs.nH.frozen
    m.TBabs.nH = 0.0
    xspec.AllModels.calcFlux(f"{EMIN} {EMAX}")
    funabs = s.flux[0]
    m.TBabs.nH = nh_save; m.TBabs.nH.frozen = was_frozen

    xcm = f"{XOUT}/src{sid}_fit.xcm"
    if os.path.exists(xcm):
        os.remove(xcm)
    xspec.Xset.save(xcm)
    rows.append((sid, netcts.get(sid, np.nan), g, glo, ghi,
                 nh_free, nh_lo, nh_hi, funabs, cstat, dof))
    print(f"  src{sid}: Gamma={g:.2f} (+{ghi-g:.2f}/-{g-glo:.2f})  "
          f"NH_free={'%.3f'%nh_free if np.isfinite(nh_free) else '----'}  "
          f"Funabs(0.5-7)={funabs:.2e}  Cstat/dof={cstat:.1f}/{dof}")

# write results table
hdr = ("srcid,net_cts,gamma,gamma_lo,gamma_hi,nh_free,nh_lo,nh_hi,"
       "flux_unabs_0.5_7,cstat,dof")
with open(f"{XOUT}/spectral_fits.csv", "w") as fh:
    fh.write(hdr + "\n")
    for r in rows:
        fh.write(",".join(f"{x:.4g}" if isinstance(x, float) else str(x)
                          for x in r) + "\n")

g_all = np.array([r[2] for r in rows])
print(f"\nWritten: {XOUT}/spectral_fits.csv  ({len(rows)} sources)")
print(f"Photon index Gamma: median={np.median(g_all):.2f}, "
      f"range {g_all.min():.2f}-{g_all.max():.2f}")

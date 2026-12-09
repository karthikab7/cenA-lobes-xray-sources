"""HR(N_H, Gamma) folded through the real ACIS-I response, to test whether the
0.3 / 0.8 descriptive HR boundaries sit where the manuscript says they do."""
import numpy as np, glob
from astropy.io import fits

def mm83_sigma(E):
    """Morrison & McCammon (1983) photoelectric cross-section per H atom [cm^2].
    E in keV, valid 0.03-10 keV. Returns sigma(E) = (c0+c1 E+c2 E^2) E^-3 * 1e-24."""
    edges = [0.03,0.100,0.284,0.400,0.532,0.707,0.867,1.303,1.840,2.471,3.210,4.038,7.111,8.331,10.0]
    c0=[17.3,34.6,78.1,71.4,95.5,308.9,120.6,141.3,202.7,342.7,352.2,433.9,629.0,701.2]
    c1=[608.1,267.9,18.8,66.8,145.8,-380.6,169.3,146.8,104.7,18.7,18.7,-2.4,30.9,25.2]
    c2=[-2150.,-476.1,4.3,-51.4,-61.1,294.0,-47.7,-31.5,-17.0,0.0,0.0,0.75,0.0,0.0]
    E=np.atleast_1d(np.asarray(E,float)); s=np.zeros_like(E)
    for i in range(len(c0)):
        m=(E>=edges[i])&(E<edges[i+1])
        s[m]=(c0[i]+c1[i]*E[m]+c2[i]*E[m]**2)*E[m]**-3*1e-24
    s[E>=10.0]=(c0[-1]+c1[-1]*10+c2[-1]*100)*10.**-3*1e-24*(E[E>=10.]/10.)**-3
    return s

def load_rmf(fn):
    with fits.open(fn) as h:
        ext = h['MATRIX'] if 'MATRIX' in h else h['SPECRESP MATRIX']
        d = ext.data; nchan = int(ext.header['DETCHANS'])
        tlmin = int(ext.header.get('TLMIN4', ext.header.get('TLMIN F_CHAN',0)) or 0)
        elo, ehi = d['ENERG_LO'].astype(float), d['ENERG_HI'].astype(float)
        R = np.zeros((len(elo), nchan))
        for i in range(len(elo)):
            fc, nc, mat = np.atleast_1d(d['F_CHAN'][i]), np.atleast_1d(d['N_CHAN'][i]), np.atleast_1d(d['MATRIX'][i])
            k = 0
            for f, n in zip(fc, nc):
                n = int(n)
                if n <= 0: continue
                R[i, int(f)-tlmin:int(f)-tlmin+n] = mat[k:k+n]; k += n
        ebd = h['EBOUNDS'].data
        emin, emax = ebd['E_MIN'].astype(float), ebd['E_MAX'].astype(float)
    return elo, ehi, R, emin, emax

arf_f = sorted(glob.glob('/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08/cenA/photometry/15199/15199__0001.arf'))[0]
rmf_f = arf_f.replace('.arf', '.rmf')
with fits.open(arf_f) as h:
    a = h['SPECRESP'].data
    aelo, aehi, arf = a['ENERG_LO'].astype(float), a['ENERG_HI'].astype(float), a['SPECRESP'].astype(float)
elo, ehi, R, emin, emax = load_rmf(rmf_f)
assert np.allclose(elo, aelo), "ARF/RMF grids differ"
Emid = 0.5*(elo+ehi); dE = ehi-elo
sig = mm83_sigma(Emid)
ch_e = 0.5*(emin+emax)
Sband = (ch_e >= 0.5) & (ch_e < 2.0)
Hband = (ch_e >= 2.0) & (ch_e < 7.0)

def HR(nh22, gamma):
    ph = Emid**(-gamma) * np.exp(-nh22*1e22*sig)      # photons/cm2/s/keV
    cts = (ph*dE*arf) @ R                               # counts per channel (arb. norm)
    S, H = cts[Sband].sum(), cts[Hband].sum()
    return (H-S)/(H+S)

NH_GAL = 0.084
print(f"response: {arf_f.split('/')[-1]}   ARF peak {arf.max():.0f} cm^2")
print("\nHR vs intrinsic N_H (z=0), Galactic 8.4e20 always included, Gamma=1.7:")
print(f"{'N_H,int (cm^-2)':>18} {'HR':>8}")
for nh in [0, 1e20, 3e20, 1e21, 3e21, 1e22, 2e22, 3e22, 5e22, 1e23, 3e23, 1e24]:
    print(f"{nh:18.1e} {HR(NH_GAL + nh/1e22, 1.7):8.3f}")
print("\nHR of an UNABSORBED power law (Galactic only) vs Gamma:")
for g in [1.0, 1.4, 1.7, 2.0, 2.4]:
    print(f"  Gamma={g:.1f}:  HR = {HR(NH_GAL, g):+.3f}")
print("\nWhat N_H does each adopted boundary correspond to (Gamma=1.7)?")
from scipy.optimize import brentq
for target in [0.0, 0.3, 0.8]:
    try:
        nh = brentq(lambda x: HR(NH_GAL + 10**x/1e22, 1.7) - target, 19.0, 24.5)
        print(f"  HR = {target:+.1f}  ->  N_H,int = {10**nh:.2e} cm^-2")
    except ValueError as e:
        print(f"  HR = {target:+.1f}  ->  not reachable in 1e19-3e24 ({e})")
print("\nHR at z=1 (typical background AGN), Gamma=1.7, intrinsic N_H:")
for nh in [0, 1e22, 1e23, 3e23]:
    ph = Emid**(-1.7)*np.exp(-(NH_GAL*1e22)*sig)*np.exp(-nh*mm83_sigma(Emid*2.0))
    cts=(ph*dE*arf)@R; S,H=cts[Sband].sum(),cts[Hband].sum()
    print(f"  N_H,int={nh:.0e}: HR={(H-S)/(H+S):+.3f}")

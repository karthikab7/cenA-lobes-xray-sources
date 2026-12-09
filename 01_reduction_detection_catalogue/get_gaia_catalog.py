#!/usr/bin/env python3
"""
Download Gaia DR3 reference stars for each Cen A ACIS-I pointing.

The 5 fields lie along the giant radio lobes and are spread ~+/-4 deg from the
nucleus (south fields at DEC ~ -45, north fields at DEC ~ -39), so a single cone
around the nucleus does NOT cover them.  We therefore query Gaia separately
around each ObsID's actual pointing (RA_PNT/DEC_PNT read from the evt2 header).

Quality cuts: G < 19, astrometric_excess_noise < 1.0 mas.

Output: cenA/astrometry/gaia_<obsid>.fits  (columns RA, DEC, G_MAG), one per ObsID,
used by astrometry_cenA.sh as the per-ObsID wcs_match reference.
"""
import os
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia

RESEARCH = "/home/hashirama/research/paper1_cenA/reanalysis_2026-10-08"
OUT_DIR  = os.path.join(RESEARCH, "cenA/astrometry")
RED      = os.path.join(RESEARCH, "cenA/reduced")
OBSIDS   = [15199, 15200, 15201, 15202, 15203]
RADIUS   = 0.4 * u.deg   # ACIS-I field is ~0.28 deg across; 0.4 deg gives margin

os.makedirs(OUT_DIR, exist_ok=True)
Gaia.ROW_LIMIT = 50000

for obsid in OBSIDS:
    evt = os.path.join(RED, str(obsid), "repro", f"acisf{obsid}_repro_evt2.fits")
    hdr = fits.getheader(evt, 1)
    ra_pnt, dec_pnt = float(hdr["RA_PNT"]), float(hdr["DEC_PNT"])
    center = SkyCoord(ra=ra_pnt, dec=dec_pnt, unit="deg", frame="icrs")
    print(f"ObsID {obsid}: pointing RA={ra_pnt:.4f} DEC={dec_pnt:.4f}, "
          f"querying Gaia within {RADIUS} ...")

    job = Gaia.cone_search_async(center, radius=RADIUS,
                                 table_name="gaiadr3.gaia_source",
                                 columns=["source_id", "ra", "dec",
                                          "phot_g_mean_mag",
                                          "astrometric_excess_noise"])
    result = job.get_results()
    n_raw = len(result)
    result = result[result["phot_g_mean_mag"] < 19.0]
    result = result[result["astrometric_excess_noise"] < 1.0]

    result.rename_column("ra",  "RA")
    result.rename_column("dec", "DEC")
    result.rename_column("phot_g_mean_mag", "G_MAG")
    out = os.path.join(OUT_DIR, f"gaia_{obsid}.fits")
    result["RA", "DEC", "G_MAG"].write(out, overwrite=True)
    print(f"  {n_raw} raw -> {len(result)} after cuts -> {out}")

print("Done. astrometry_cenA.sh will use gaia_<obsid>.fits per ObsID.")

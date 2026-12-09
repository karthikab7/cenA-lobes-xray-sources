#!/usr/bin/env python3
"""Fetch AllWISE W1/W2 (IRSA TAP, allwise_p3as_psd) for the 93 catalogue sources
with an AllWISE match, nearest object within 3 arcsec, to test the Stern et al.
(2012) W1-W2>=0.8 cut against the magnitude-dependent R90 criterion of
Assef et al. (2018). Writes allwise_w2_for_matches.csv."""
import csv, io, sys, urllib.parse, urllib.request
import numpy as np
from astropy.table import Table
CAT = sys.argv[1]
c = Table.read(CAT)
w = np.array([str(x).strip("b'") for x in c["WISE"]]) == "Y"
out = []
for r in c[w]:
    q = ("SELECT ra,dec,w1mpro,w2mpro,w1sigmpro,w2sigmpro,ph_qual "
         "FROM allwise_p3as_psd WHERE CONTAINS(POINT('ICRS',ra,dec),"
         f"CIRCLE('ICRS',{r['RAdeg']:.6f},{r['DEdeg']:.6f},{3/3600:.8f}))=1")
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"QUERY": q, "FORMAT": "csv"})
    txt = urllib.request.urlopen(url, timeout=60).read().decode()
    rows = list(csv.DictReader(io.StringIO(txt)))
    if rows:
        cosd = np.cos(np.radians(r["DEdeg"]))
        seps = [3600*np.hypot((float(b["ra"])-r["RAdeg"])*cosd, float(b["dec"])-r["DEdeg"]) for b in rows]
        k = int(np.argmin(seps)); b = rows[k]
        out.append((int(r["ID"]), b["w1mpro"], b["w2mpro"], b["w2sigmpro"], b["ph_qual"], f"{seps[k]:.2f}"))
    else:
        out.append((int(r["ID"]), "", "", "", "", ""))
with open("allwise_w2_for_matches.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["ID", "W1", "W2", "e_W2", "ph_qual", "sep_arcsec"]); wr.writerows(out)
print(len(out), "rows written")

# X-ray point sources towards the giant radio lobes of Centaurus A — analysis code

Analysis scripts for

> K. Balasubramaniam, H.-K. Chang, Ł. Stawarz, V. Marchenko,
> *X-ray point sources towards the giant radio lobes of Centaurus A*,
> submitted to Astronomy & Astrophysics (manuscript aa63485-26, in revision).

The scripts cover the whole analysis: reduction of the five *Chandra*/ACIS-I pointings
(ObsIDs 15199–15203), source detection and photometry, the catalogue, cross-matching with Gaia and
AllWISE, Bayesian hardness ratios, X-ray spectra, completeness and logN–logS, the comparison with the
expected background AGN counts, and the comparison with the 1.4 GHz (ATCA+Parkes) and 185 MHz (MWA)
radio images. They are released as they were run, so that every number in the paper can be traced
back to the script that produced it.

## Layout

The folders follow the order in which the analysis was done. Later folders supersede earlier ones
where they overlap. Files are copied unchanged from the working directories, apart from two comments
being shortened and the luminosity column being dropped from the catalogue scripts (December 2026).

| Folder | Content |
|---|---|
| `01_reduction_detection_catalogue/` | CIAO reduction (`reduce_cenA.sh`, `run_phase1_ciao.sh`), detection (`detect_cenA.sh`, `wavdetect`), photometry, merging of the per-band lists, Gaia/AllWISE cross-matching, spectral extraction (`specextract`) and fitting (`fit_spectra_cenA.py`, PyXSPEC), BEHR/PK14 hardness ratios, catalogue construction |
| `02_statistics_and_selection/` | Source selection, sensitivity and flux scale, background-AGN expectation and the lobe-excess test (`omega_and_test.py`, `final_stats*.py`), PK14 hardness-ratio ingredients |
| `03_hardness_ratios_pk14/` | Hardness ratios following Primini & Kashyap (2014), with the validation of their Eq. 16 |
| `04_catalogue_gaia_stats_v3/` | Gaia star removal in the catalogue; statistics (version 3) |
| `05_followup_tests/` | Injection–recovery and spurious-source tests, HI4PI column densities, Gaia matching radius, stellar APEC fits, Suzaku cross-match |
| `06_radio_comparison/` | Radio–X-ray comparison on the ATCA+Parkes 1.4 GHz image (`radio_compare.py`, `run_radio_comparison.sh`) |
| `07_mwa_comparison/` | The same comparison on the MWA 185 MHz image |
| `08_final_statistics_v4/` | Final statistics and catalogue (version 4): selection, excluded area, mixture hardness ratios, W-stat checks, tables, and the final catalogue files (`final_catalogue_products.py`) |
| `09_paper_figures/` | The figures of the paper in their final style (`aa_style.py`) |

### Figures and tables of the paper

| Paper | Script |
|---|---|
| Fig. 1 | `09_paper_figures/fig1_mwa_zooms.py` |
| Fig. 2 | `09_paper_figures/fig2_montage.py` |
| Fig. 3 | `09_paper_figures/fig3_hr.py` |
| Fig. 4 | `09_paper_figures/fig4_completeness.py` |
| Fig. 5, Tables of sample flow, per-field counts, CXB models | `09_paper_figures/stats_v4_fig5.py` (same statistics as `08_final_statistics_v4/stats_v4.py`) |
| Fig. 6 | `09_paper_figures/fig6_radio_hist.py`, numbers from `06_radio_comparison/` and `07_mwa_comparison/` |
| Observation log, HR census | `01_reduction_detection_catalogue/make_tables.py`, `08_final_statistics_v4/hr_numbers_v4.py` |
| Spectral fits | `08_final_statistics_v4/tab_spectra_v4.py` |
| Catalogue | `01_reduction_detection_catalogue/make_published_catalog.py`, `08_final_statistics_v4/update_catalog_hr.py`, `catalog_metadata_v4b.py`, `final_catalogue_products.py` (FITS, MRT and PDF, without the luminosity column), `01_reduction_detection_catalogue/make_catalog_pdf.py` |
| Suzaku comparison (appendix) | `08_final_statistics_v4/tab_suzaku_v4.py` |

## Software

CIAO 4.18 with CALDB, HEASoft with PyXSPEC (APEC v3.0.9), Python 3 with numpy, scipy, astropy,
astroquery, matplotlib and seaborn.

## Data

- *Chandra*: ObsIDs 15199–15203 from the Chandra Data Archive.
- ATCA+Parkes 1.4 GHz image: Feain et al. (2011).
- MWA 185 MHz image: McKinley et al. (2022), obtained from the authors.
- Gaia DR3 and AllWISE through astroquery; HI4PI column densities.

The radio images are not redistributed here. The source catalogue will be available at the CDS
when the paper is published.

## Running the scripts

The scripts use absolute paths to the directories in which the analysis was run (e.g.
`/home/hashirama/research/paper1_cenA/...`) and conda environments named `ciao-4.18` and `henv`.
To rerun them, change these paths to your own layout. The order of the pipeline is
`run_phase1_ciao.sh` → `run_phase1b.sh` → `run_phase2_catalogue.sh` → `run_phase3.sh` →
`run_phase4_spectra.sh` → `run_release_catalogue.sh` (folder 01), then the statistics in folders
02–08 and the figures in folder 09.

## Contact and citation

Karthik Balasubramaniam — https://karthikab7.github.io — ORCID
[0000-0003-0095-9302](https://orcid.org/0000-0003-0095-9302).
Please cite the paper if you use this code. Questions are welcome through the issue tracker.

## Licence

MIT (see `LICENSE`).

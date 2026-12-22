# ASR major revision — R6 independent in-situ validation (Major Comment 1)

Run `ASR_CYGNSS_R6_Independent_TAO_Colab.ipynb` in Google Colab. Set the Colab secrets `HF_TOKEN` (write access to the existing dataset), `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`. No credential is printed or saved. CPU runtime is sufficient.

The notebook defaults to PILOT (January 2025). FULL runs Jan–Dec 2025; SMOKE is January 1–7. Rerunning resumes from immutable daily HF receipts. The reference snapshot is built for all of 2025 regardless of mode. No model training, policy changes, or SMAP download takes place. All model comparisons use the same paired observations. Frozen model SHA-256 and canonical sorted JSON policy SHA-256 are checked against R4/R5 archives.

## Scientific protocol

- NOAA/NDBC public TAO OceanSITES 10-min meteorology. Discover station deployments starting 2022 onward, download eligible MET/SST/BARO records, apply provider QC 1/2 only, prefer delayed-mode files on overlap; station nominal coordinates. Source URLs, hashes, error/coverage inventory retained. Pressure must be atmospheric, never subsurface pressure. For missing barometer use 1013.25 hPa and separately report measured-pressure subset. 
- COARE3.5 via pycoare: measured wind height, air temperature/humidity, SST, and pressure (when present), relative wind approximated by neglecting current. Bulk SST approximates skin temperature (jcool=0); no inferred radiation/cool-skin or current corrections. These are explicitly representativeness/adjustment limitations, not exact U10N truth. Report delayed-mode files separately. Provider advisory must be reviewed before manuscript submission; adjusted QC=5 excluded pending review.
- NASA PO.DAAC CYGNSS L2 v3.2, original QC flags and range gain ≥3 dB, same frozen model feature functions and FDS gating. Direct CYGNSS→buoy matching, independent of SMAP coincidence. 25 km / 60 min primary (paper's matching thresholds), 15 km / 30 min and 50 km / 120 min sensitivity. One match per CYGNSS granule/index/window by minimum normalized squared distance + time; no pseudo-replication correction through sample weights; paired day-block bootstrap accounts for within-day dependency, not all space-time correlation. Station summaries show heterogeneity.
- Primary interval buoy U10N 5–15 m/s [5,15). Report all-wind and sub-bins, N, station/day coverage, RMSE, MAE, bias, correlation, paired ΔRMSE and 95% empirical day-block CI (2,000 draws). Negative ΔRMSE indicates reduction; no significance claim if CI includes zero. Descriptive gate ≥500 pairs, ≥5 sites and ≥30 distinct dates, not a formal power guarantee. PILOT and SMOKE are explicitly not full-period results.
- TAO is first array only; PIRATA/RAMA not included in this release. No real-data outcome is claimed until the notebook completes. If missing files, error inventory must be reviewed before a final interpretation. Source acquisition/COARE integration have not been live-run in this development environment.

## Outputs

HF dataset `wuff-mann/ASR-CYGNSS-HGMM-Reproducibility`, new prefix `diagnostics/R6_independent_TAO_validation_v1`. Immutable buoy snapshot and provenance; daily matched-pair Parquet + atomic JSON completion receipts; aggregate metrics CSV, plots, status JSON, match table. Raw CYGNSS granules not mirrored. Code and notebook are in GitHub; the pipeline also writes the Python script to HF with the buoy snapshot. Never reuse an existing prefix for changed protocol.

## Data and attribution

- https://dods.ndbc.noaa.gov/thredds/catalog/oceansites-tao/catalog.html
- https://tao.ndbc.noaa.gov/data-download/
- https://www.pmel.noaa.gov/gtmba/data-access/disdel
- https://podaac.jpl.nasa.gov/dataset/CYGNSS_L2_V3.2 — DOI 10.5067/CYGNS-L2X32
- https://pycoare.readthedocs.io/en/latest/c35_api.html
- NOAA TAO advisory: https://tao.ndbc.noaa.gov/
- NOAA/NDBC OceanSITES attribution: These data were collected and made freely available by the National Data Buoy Center (NDBC).

## Verification

Local syntax and synthetic core tests (dateline, independent radius/time conditions, joint minimization, frozen controller limits, paired bootstrap) pass. Full downloads, serialization of real NetCDF records, COARE and remote HF execution still require Colab verification.

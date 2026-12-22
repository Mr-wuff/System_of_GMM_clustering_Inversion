# ASR Major Comment 1 — R6 v2 independent PIRATA/RAMA validation

## Why v2

NOAA Data Management notice DM09.26-11 (2026-09-15) reports the 2020–present TAO wind calibration high bias averaging approximately 0.5–0.8 m/s; historical corrections remain under review. A real 2025 TAO deployment file (T0N110W RC024A) has all wind speed flags equal to 3 (questionable), incompatible with the declared QC 1/2 restriction. TAO is excluded, not relaxed. The calibration advisory is at https://www.weather.gov/source/datamgmt/DM092611.txt and https://www.weather.gov/datamgmt/notices.

Replace the earlier TAO notebook with the V2 Colab notebook in this folder. The frozen R4 GMR, controller, dataset version and matching windows are unchanged; no SMAP joins and no model refitting. The independent reference is now NOAA/PMEL PIRATA plus RAMA, based on **hourly** observations. The 15/30 and 50/120 matching sensitivity remains separate from later SMAP-window analysis.

## Ready reference snapshot (actually validated)

The default PREPARED option reconstructs the exact 673,882-byte verified ZIP from six text fragments stored in this GitHub folder. The ZIP, each member and decoder SHA-256 are verified. The same ZIP can also be uploaded manually to Colab and `PACKAGE_PATH` set if GitHub raw access fails.

On 2026-12-22, 26 source NetCDF files (about 1.1 GiB) were actually downloaded and processed. 11 accepted files/sites, 9 with no period coverage, 6 with no joint complete QC-passing meteorological observations; zero decode errors. In the calendar year 2025: 35,398 hourly reference records, 11 sites, 350 dates, of which 28,877 records in [5,15) m/s; 22,888 with measured pressure. 35,416 includes the time-margin buffer. Jan 2025: 2,737 observations, 6 sites, 31 days (2,454 observations in [5,15)). These are buoy reference counts, **not** satellite matches or accuracy improvements.

The ZIP contains the reference Parquet, source inventory (source URLs, raw-file SHA-256, per-variable QC counts, heights, pressure status), and manifest. For reproducibility, you can instead set REFERENCE_MODE=DOWNLOAD to reconstruct anew from NOAA/NDBC catalogs; the source changes are logged. Do not mix versions under the same experiment prefix: the first successful HF reference snapshot becomes immutable for resume.

## Running Colab

Secrets: HF_TOKEN (write), EARTHDATA_USERNAME, EARTHDATA_PASSWORD. Choose MODE=SMOKE (7 days), PILOT (Jan), FULL (Jan–Dec 2025), or BUOYS_ONLY (reference preparation only). Keep REFERENCE_MODE=PREPARED by default. Normal resume loads the existing HF reference/daily receipts.

Hourly mixed-mode OceanSITES files use wind speed, air temp, humidity, and the shallowest measured water temperature at 0–2 m, require valid QC 1/2 for each. COARE 3.5 adjusts measured sensor heights to 10 m neutral wind using measured pressure when available; sea currents and cool skin not corrected (jcool=0). Report measured-pressure subset and actual delayed-mode meteorological observations. Raw pressure is never substituted by subsurface pressure.

A day without accepted reference coverage receives an explicit incomplete/non-observed receipt and is not represented as a successfully observed day. A failed satellite download or reader remains a hard stop. Daily match and source inventories are saved to HF. Paired effects with day-block CI, array and site summaries; no performance outcome until CYGNSS processing completes.

## Sync

GitHub code, notebook, core tests, prepared reference fragments, and local source manifest. HF output new prefix `diagnostics/R6_independent_PIRATA_RAMA_validation_v2`; generated reference and matching results are written by Colab. The old TAO prefix is left untouched.

Data source catalogs:
- https://dods.ndbc.noaa.gov/thredds/catalog/oceansites/long_timeseries/PIRATA/catalog.html
- https://dods.ndbc.noaa.gov/thredds/catalog/oceansites/long_timeseries/RAMA/catalog.html
- https://www.pmel.noaa.gov/gtmba/
- NOAA/PMEL GTMBA and PIRATA/RAMA program partners; distributed by NOAA/NDBC via OceanSITES. NASA PO.DAAC CYGNSS L2 V3.2 DOI 10.5067/CYGNS-L2X32.

Verified locally: actual source downloads and QC/COARE on 26 files; local and remote prepared ZIP/member integrity; synthetic matching, controller, and paired-bootstrap tests. Actual satellite pair processing and HF writes still require Colab Earthdata/HF credentials.
